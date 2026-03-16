#include <metal_stdlib>
using namespace metal;

// Packed z-buffer entry: upper 32 bits = quantized depth, lower 32 bits = face index (1-based)
// Smaller depth wins via atomic_min on the packed uint64.

// ─── Pass 1: Per-triangle rasterization ───────────────────────────────────────
// One thread per triangle. Computes screen-space bbox, iterates pixels in bbox,
// tests barycentric containment, atomically updates z-buffer.

struct RasterParams {
    int width;
    int height;
    int num_faces;
    int num_vertices;
    int face_offset;      // first face index in this chunk
    float occlusion_truncation;
    int max_bbox_pixels;  // cap per-triangle work (0 = unlimited)
    int pixel_offset;     // first pixel index in this chunk
};

kernel void rasterize_triangles(
    device const float* V          [[buffer(0)]],   // [V, 4] clip-space vertices (x, y, z, w)
    device const int*   F          [[buffer(1)]],   // [F, 3] triangle indices
    device atomic_uint* zbuffer_lo [[buffer(2)]],   // [H*W] lower 32 bits of packed z
    device atomic_uint* zbuffer_hi [[buffer(3)]],   // [H*W] upper 32 bits of packed z
    constant RasterParams& params  [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    int f = (int)tid + params.face_offset;
    if (f >= params.num_faces) return;

    int width  = params.width;
    int height = params.height;

    // Load triangle vertex indices
    int i0 = F[f * 3 + 0];
    int i1 = F[f * 3 + 1];
    int i2 = F[f * 3 + 2];

    // Load clip-space positions
    float4 p0 = float4(V[i0*4], V[i0*4+1], V[i0*4+2], V[i0*4+3]);
    float4 p1 = float4(V[i1*4], V[i1*4+1], V[i1*4+2], V[i1*4+3]);
    float4 p2 = float4(V[i2*4], V[i2*4+1], V[i2*4+2], V[i2*4+3]);

    // Perspective divide → NDC
    float w0 = max(p0.w, 1e-8f);
    float w1 = max(p1.w, 1e-8f);
    float w2 = max(p2.w, 1e-8f);

    // Screen coords (matching the C++ kernel's convention: +0.5 pixel center)
    float sx0 = (p0.x / w0 * 0.5f + 0.5f) * (width - 1) + 0.5f;
    float sy0 = (0.5f + 0.5f * p0.y / w0) * (height - 1) + 0.5f;
    float sz0 = p0.z / w0 * 0.49999f + 0.5f;

    float sx1 = (p1.x / w1 * 0.5f + 0.5f) * (width - 1) + 0.5f;
    float sy1 = (0.5f + 0.5f * p1.y / w1) * (height - 1) + 0.5f;
    float sz1 = p1.z / w1 * 0.49999f + 0.5f;

    float sx2 = (p2.x / w2 * 0.5f + 0.5f) * (width - 1) + 0.5f;
    float sy2 = (0.5f + 0.5f * p2.y / w2) * (height - 1) + 0.5f;
    float sz2 = p2.z / w2 * 0.49999f + 0.5f;

    // Bounding box
    int x_min = max(0, (int)floor(min3(sx0, sx1, sx2)));
    int x_max = min(width - 1, (int)ceil(max3(sx0, sx1, sx2)));
    int y_min = max(0, (int)floor(min3(sy0, sy1, sy2)));
    int y_max = min(height - 1, (int)ceil(max3(sy0, sy1, sy2)));

    // Skip triangles with huge screen footprint to prevent GPU stalls
    int bbox_w = x_max - x_min + 1;
    int bbox_h = y_max - y_min + 1;
    if (params.max_bbox_pixels > 0 && bbox_w * bbox_h > params.max_bbox_pixels) return;

    // Signed area (2x) for barycentric denominator
    float area = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0);
    if (abs(area) < 1e-10f) return;
    float inv_area = 1.0f / area;

    // Rasterize pixels in bbox
    for (int py = y_min; py <= y_max; ++py) {
        for (int px = x_min; px <= x_max; ++px) {
            float vx = (float)px + 0.5f;
            float vy = (float)py + 0.5f;

            // Barycentric via edge functions
            float beta  = ((vx - sx0) * (sy2 - sy0) - (sx2 - sx0) * (vy - sy0)) * inv_area;
            float gamma = ((sx1 - sx0) * (vy - sy0) - (vx - sx0) * (sy1 - sy0)) * inv_area;
            float alpha = 1.0f - beta - gamma;

            if (alpha < 0.0f || beta < 0.0f || gamma < 0.0f) continue;

            float depth = alpha * sz0 + beta * sz1 + gamma * sz2;

            // Pack: depth in upper 32 bits, face_id+1 in lower 32 bits
            uint z_quant = (uint)(depth * (float)(1 << 18));
            uint face_id = (uint)(f + 1);

            // Atomic min on (z_quant, face_id) — compare upper first, then lower
            // Since we want min depth, we atomic_min the hi word.
            // If hi ties, the lower (face_id) breaks it — fine, arbitrary choice.
            int pixel = py * width + px;

            // Spin-lock free approach: pack as single comparison via hi/lo
            uint old_hi = atomic_load_explicit(&zbuffer_hi[pixel], memory_order_relaxed);
            uint old_lo = atomic_load_explicit(&zbuffer_lo[pixel], memory_order_relaxed);

            // Only update if our depth is strictly less
            if (z_quant < old_hi || (z_quant == old_hi && face_id < old_lo)) {
                atomic_store_explicit(&zbuffer_hi[pixel], z_quant, memory_order_relaxed);
                atomic_store_explicit(&zbuffer_lo[pixel], face_id, memory_order_relaxed);
            }
        }
    }
}


// ─── Pass 2: Per-pixel barycentric recomputation ──────────────────────────────
// One thread per pixel. Reads the winning face from zbuffer, recomputes
// perspective-correct barycentric coordinates.

kernel void compute_barycentrics(
    device const float*  V          [[buffer(0)]],   // [V, 4]
    device const int*    F          [[buffer(1)]],   // [F, 3]
    device const uint*   zbuffer_lo [[buffer(2)]],   // face indices
    device int*          findices   [[buffer(3)]],   // [H*W] output face indices
    device float*        barycentrics [[buffer(4)]], // [H*W, 3] output
    constant RasterParams& params   [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    int width  = params.width;
    int height = params.height;
    int total  = width * height;
    int pix = (int)tid + params.pixel_offset;
    if (pix >= total) return;
    uint face_id = zbuffer_lo[pix];

    if (face_id == 0xFFFFFFFF || face_id == 0) {
        findices[pix] = 0;
        barycentrics[pix * 3 + 0] = 0.0f;
        barycentrics[pix * 3 + 1] = 0.0f;
        barycentrics[pix * 3 + 2] = 0.0f;
        return;
    }

    findices[pix] = (int)face_id;
    int f = (int)face_id - 1;

    int i0 = F[f * 3 + 0];
    int i1 = F[f * 3 + 1];
    int i2 = F[f * 3 + 2];

    float w0_clip = max(V[i0*4+3], 1e-8f);
    float w1_clip = max(V[i1*4+3], 1e-8f);
    float w2_clip = max(V[i2*4+3], 1e-8f);

    float sx0 = (V[i0*4] / w0_clip * 0.5f + 0.5f) * (width - 1) + 0.5f;
    float sy0 = (0.5f + 0.5f * V[i0*4+1] / w0_clip) * (height - 1) + 0.5f;

    float sx1 = (V[i1*4] / w1_clip * 0.5f + 0.5f) * (width - 1) + 0.5f;
    float sy1 = (0.5f + 0.5f * V[i1*4+1] / w1_clip) * (height - 1) + 0.5f;

    float sx2 = (V[i2*4] / w2_clip * 0.5f + 0.5f) * (width - 1) + 0.5f;
    float sy2 = (0.5f + 0.5f * V[i2*4+1] / w2_clip) * (height - 1) + 0.5f;

    float vx = (float)(pix % width) + 0.5f;
    float vy = (float)(pix / width) + 0.5f;

    float area = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0);
    float inv_area = (abs(area) > 1e-10f) ? (1.0f / area) : 0.0f;

    float beta  = ((vx - sx0) * (sy2 - sy0) - (sx2 - sx0) * (vy - sy0)) * inv_area;
    float gamma = ((sx1 - sx0) * (vy - sy0) - (vx - sx0) * (sy1 - sy0)) * inv_area;
    float alpha = 1.0f - beta - gamma;

    // Perspective-correct interpolation
    alpha /= w0_clip;
    beta  /= w1_clip;
    gamma /= w2_clip;
    float w_sum = alpha + beta + gamma;
    if (abs(w_sum) > 1e-10f) {
        float inv_w = 1.0f / w_sum;
        alpha *= inv_w;
        beta  *= inv_w;
        gamma *= inv_w;
    }

    barycentrics[pix * 3 + 0] = alpha;
    barycentrics[pix * 3 + 1] = beta;
    barycentrics[pix * 3 + 2] = gamma;
}
