/**
 * Native Metal rasterizer host code.
 *
 * Compiled to a shared library (.dylib) and called from Python via ctypes.
 * Two-pass triangle rasterization with chunked GPU dispatch to keep macOS
 * responsive (shared GPU with display compositor on Apple Silicon).
 *
 * Build:
 *   clang -O2 -shared -framework Metal -framework Foundation \
 *         -o librasterizer_metal.dylib rasterizer_metal.m
 */

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <string.h>
#include <stdio.h>

// ─── Tunables ────────────────────────────────────────────────────────────────
#define CHUNK_FACES   4096
#define CHUNK_PIXELS  262144   // 256K
#define MAX_BBOX_PIX  65536   // 256x256 — skip degenerate triangles

// Must match rasterizer.metal struct
typedef struct {
    int width;
    int height;
    int num_faces;
    int num_vertices;
    int face_offset;
    float occlusion_truncation;
    int max_bbox_pixels;
    int pixel_offset;
} RasterParams;

// ─── Singleton state ─────────────────────────────────────────────────────────
static id<MTLDevice>              g_device   = nil;
static id<MTLCommandQueue>        g_queue    = nil;
static id<MTLLibrary>             g_library  = nil;
static id<MTLComputePipelineState> g_pipe_rasterize   = nil;
static id<MTLComputePipelineState> g_pipe_barycentrics = nil;

static int _ensure_init(const char *shader_path) {
    if (g_device != nil) return 0;

    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device) {
        fprintf(stderr, "[metal_native] No Metal device found.\n");
        return -1;
    }

    g_queue = [g_device newCommandQueue];

    // Read and compile shader source
    NSString *path = [NSString stringWithUTF8String:shader_path];
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:path
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (err) {
        fprintf(stderr, "[metal_native] Cannot read shader: %s\n",
                [[err localizedDescription] UTF8String]);
        return -1;
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    g_library = [g_device newLibraryWithSource:src options:opts error:&err];
    if (err) {
        fprintf(stderr, "[metal_native] Shader compile error: %s\n",
                [[err localizedDescription] UTF8String]);
        g_library = nil;
        return -1;
    }

    // Build pipelines
    id<MTLFunction> fn1 = [g_library newFunctionWithName:@"rasterize_triangles"];
    id<MTLFunction> fn2 = [g_library newFunctionWithName:@"compute_barycentrics"];
    if (!fn1 || !fn2) {
        fprintf(stderr, "[metal_native] Missing kernel functions in shader.\n");
        return -1;
    }

    g_pipe_rasterize = [g_device newComputePipelineStateWithFunction:fn1 error:&err];
    if (err) { fprintf(stderr, "[metal_native] Pipeline error: %s\n",
                        [[err localizedDescription] UTF8String]); return -1; }

    g_pipe_barycentrics = [g_device newComputePipelineStateWithFunction:fn2 error:&err];
    if (err) { fprintf(stderr, "[metal_native] Pipeline error: %s\n",
                        [[err localizedDescription] UTF8String]); return -1; }

    return 0;
}

// ─── Public C API ────────────────────────────────────────────────────────────

/**
 * rasterize_metal()
 *
 * @param shader_path   Path to rasterizer.metal source file
 * @param vertices      [V * 4] float array (clip-space x,y,z,w)
 * @param num_verts     Number of vertices
 * @param faces         [F * 3] int32 array (triangle indices)
 * @param num_faces     Number of triangles
 * @param width         Output image width
 * @param height        Output image height
 * @param out_findices  [H * W] int32 output — face indices (1-indexed, 0=bg)
 * @param out_bary      [H * W * 3] float output — barycentric coords
 *
 * @return 0 on success, -1 on error
 */
__attribute__((visibility("default")))
int rasterize_metal(
    const char *shader_path,
    const float *vertices,  int num_verts,
    const int   *faces,     int num_faces,
    int width, int height,
    int   *out_findices,
    float *out_bary)
{
    @autoreleasepool {
        if (_ensure_init(shader_path) != 0) return -1;

        int total_pixels = width * height;

        // ─── Create GPU buffers ──────────────────────────────────────────
        id<MTLBuffer> v_buf = [g_device newBufferWithBytes:vertices
                                                    length:num_verts * 4 * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> f_buf = [g_device newBufferWithBytes:faces
                                                    length:num_faces * 3 * sizeof(int)
                                                   options:MTLResourceStorageModeShared];

        // Z-buffer: init to 0xFFFFFFFF
        id<MTLBuffer> zbuf_hi = [g_device newBufferWithLength:total_pixels * sizeof(uint32_t)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> zbuf_lo = [g_device newBufferWithLength:total_pixels * sizeof(uint32_t)
                                                      options:MTLResourceStorageModeShared];
        memset(zbuf_hi.contents, 0xFF, total_pixels * sizeof(uint32_t));
        memset(zbuf_lo.contents, 0xFF, total_pixels * sizeof(uint32_t));

        // Output buffers
        id<MTLBuffer> findices_buf = [g_device newBufferWithLength:total_pixels * sizeof(int32_t)
                                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> bary_buf = [g_device newBufferWithLength:total_pixels * 3 * sizeof(float)
                                                       options:MTLResourceStorageModeShared];
        memset(findices_buf.contents, 0, total_pixels * sizeof(int32_t));
        memset(bary_buf.contents, 0, total_pixels * 3 * sizeof(float));

        NSUInteger tpg1 = g_pipe_rasterize.maxTotalThreadsPerThreadgroup;
        if (tpg1 > 256) tpg1 = 256;
        NSUInteger tpg2 = g_pipe_barycentrics.maxTotalThreadsPerThreadgroup;
        if (tpg2 > 256) tpg2 = 256;

        // ─── Pass 1: Rasterize triangles (chunked) ──────────────────────
        for (int face_off = 0; face_off < num_faces; face_off += CHUNK_FACES) {
            int chunk = num_faces - face_off;
            if (chunk > CHUNK_FACES) chunk = CHUNK_FACES;

            RasterParams params = {
                .width = width,
                .height = height,
                .num_faces = num_faces,
                .num_vertices = num_verts,
                .face_offset = face_off,
                .occlusion_truncation = 1e-6f,
                .max_bbox_pixels = MAX_BBOX_PIX,
                .pixel_offset = 0
            };
            id<MTLBuffer> params_buf = [g_device newBufferWithBytes:&params
                                                             length:sizeof(params)
                                                            options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_pipe_rasterize];
            [enc setBuffer:v_buf      offset:0 atIndex:0];
            [enc setBuffer:f_buf      offset:0 atIndex:1];
            [enc setBuffer:zbuf_lo    offset:0 atIndex:2];
            [enc setBuffer:zbuf_hi    offset:0 atIndex:3];
            [enc setBuffer:params_buf offset:0 atIndex:4];

            NSUInteger groups = (chunk + tpg1 - 1) / tpg1;
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tpg1, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        // ─── Pass 2: Compute barycentrics (chunked) ─────────────────────
        for (int pix_off = 0; pix_off < total_pixels; pix_off += CHUNK_PIXELS) {
            int chunk = total_pixels - pix_off;
            if (chunk > CHUNK_PIXELS) chunk = CHUNK_PIXELS;

            RasterParams params = {
                .width = width,
                .height = height,
                .num_faces = num_faces,
                .num_vertices = num_verts,
                .face_offset = 0,
                .occlusion_truncation = 1e-6f,
                .max_bbox_pixels = MAX_BBOX_PIX,
                .pixel_offset = pix_off
            };
            id<MTLBuffer> params_buf = [g_device newBufferWithBytes:&params
                                                             length:sizeof(params)
                                                            options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:g_pipe_barycentrics];
            [enc setBuffer:v_buf         offset:0 atIndex:0];
            [enc setBuffer:f_buf         offset:0 atIndex:1];
            [enc setBuffer:zbuf_lo       offset:0 atIndex:2];
            [enc setBuffer:findices_buf  offset:0 atIndex:3];
            [enc setBuffer:bary_buf      offset:0 atIndex:4];
            [enc setBuffer:params_buf    offset:0 atIndex:5];

            NSUInteger groups = (chunk + tpg2 - 1) / tpg2;
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tpg2, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        // ─── Copy results to caller ─────────────────────────────────────
        memcpy(out_findices, findices_buf.contents, total_pixels * sizeof(int32_t));
        memcpy(out_bary, bary_buf.contents, total_pixels * 3 * sizeof(float));

        return 0;
    }
}
