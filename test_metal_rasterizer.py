"""Test the native Metal rasterizer with a simple face geometry."""

import sys
import time
import numpy as np
import torch

sys.path.insert(0, "hy3dgen/texgen/differentiable_renderer")
import metal_rasterizer


def make_simple_face():
    """Create a simple face made of triangles in clip space.

    Returns vertices [V, 4] in clip space and faces [F, 3] as int32.
    A stylized face: oval head, two eyes, nose, mouth.
    """
    verts = []
    faces = []

    def add_circle(cx, cy, r, n_segs, z=0.5):
        """Add a filled circle (triangle fan) centered at (cx, cy)."""
        base = len(verts)
        verts.append([cx, cy, z, 1.0])  # center
        for i in range(n_segs):
            angle = 2.0 * np.pi * i / n_segs
            x = cx + r * np.cos(angle)
            y = cy + r * np.sin(angle)
            verts.append([x, y, z, 1.0])
        for i in range(n_segs):
            i0 = base
            i1 = base + 1 + i
            i2 = base + 1 + (i + 1) % n_segs
            faces.append([i0, i1, i2])

    def add_oval(cx, cy, rx, ry, n_segs, z=0.5):
        """Add a filled oval."""
        base = len(verts)
        verts.append([cx, cy, z, 1.0])
        for i in range(n_segs):
            angle = 2.0 * np.pi * i / n_segs
            x = cx + rx * np.cos(angle)
            y = cy + ry * np.sin(angle)
            verts.append([x, y, z, 1.0])
        for i in range(n_segs):
            faces.append([base, base + 1 + i, base + 1 + (i + 1) % n_segs])

    # Head outline (large oval) — depth 0.6 (further back)
    add_oval(0.0, 0.0, 0.45, 0.6, 64, z=0.6)

    # Left eye (circle) — depth 0.4 (in front of head)
    add_circle(-0.15, 0.15, 0.07, 24, z=0.4)

    # Right eye
    add_circle(0.15, 0.15, 0.07, 24, z=0.4)

    # Nose (small triangle)
    base = len(verts)
    verts.append([0.0, 0.05, 0.35, 1.0])
    verts.append([-0.04, -0.05, 0.35, 1.0])
    verts.append([0.04, -0.05, 0.35, 1.0])
    faces.append([base, base + 1, base + 2])

    # Mouth (wide oval)
    add_oval(0.0, -0.25, 0.15, 0.04, 24, z=0.4)

    # Left pupil (small dark circle)
    add_circle(-0.15, 0.15, 0.03, 16, z=0.3)

    # Right pupil
    add_circle(0.15, 0.15, 0.03, 16, z=0.3)

    V = np.array(verts, dtype=np.float32)
    F = np.array(faces, dtype=np.int32)

    return V, F


def test_rasterize():
    V, F = make_simple_face()
    print(f"Face mesh: {V.shape[0]} vertices, {F.shape[0]} triangles")

    pos = torch.from_numpy(V).unsqueeze(0)  # [1, V, 4]
    tri = torch.from_numpy(F)                # [F, 3]

    resolution = (512, 512)

    # Warmup
    print("Warmup pass...")
    findices, bary = metal_rasterizer.rasterize(pos, tri, resolution)
    print(f"  findices shape: {findices.shape}, bary shape: {bary.shape}")
    print(f"  Non-zero pixels: {(findices > 0).sum().item()} / {resolution[0]*resolution[1]}")

    # Benchmark
    n_runs = 10
    print(f"\nBenchmark ({n_runs} runs at {resolution[0]}x{resolution[1]})...")
    t0 = time.perf_counter()
    for _ in range(n_runs):
        findices, bary = metal_rasterizer.rasterize(pos, tri, resolution)
    elapsed = time.perf_counter() - t0
    print(f"  Total: {elapsed:.3f}s, Per-call: {elapsed/n_runs*1000:.1f}ms")

    # Save a simple visualization
    H, W = resolution
    img = np.zeros((H, W, 3), dtype=np.uint8)

    # Color by face index (different hue per face)
    fi = findices.numpy()
    mask = fi > 0
    np.random.seed(42)
    colors = np.random.randint(60, 255, size=(F.shape[0] + 1, 3), dtype=np.uint8)
    colors[0] = [30, 30, 40]  # background
    img = colors[fi]

    # Skin tone for head (face indices 0..63 are the head oval)
    head_mask = (fi > 0) & (fi <= 64)
    img[head_mask] = [255, 220, 185]

    # White for eyes (faces 65..88 left, 89..112 right)
    eye_mask = (fi > 64) & (fi <= 112)
    img[eye_mask] = [255, 255, 255]

    # Dark for pupils
    pupil_mask = (fi > 138) & (fi <= 170)
    img[pupil_mask] = [40, 30, 20]

    # Red-ish for mouth
    mouth_mask = (fi > 113) & (fi <= 137)
    img[mouth_mask] = [200, 80, 80]

    # Nose
    nose_mask = fi == 113
    img[nose_mask] = [230, 190, 160]

    try:
        from PIL import Image
        Image.fromarray(img).save("/tmp/metal_rasterizer_face.png")
        print(f"\nSaved: /tmp/metal_rasterizer_face.png")
    except ImportError:
        print("\nPIL not available, skipping image save")

    # Verify barycentrics sum to ~1 where there are faces
    bary_np = bary.numpy()
    bary_sum = bary_np.sum(axis=-1)
    valid = mask
    if valid.any():
        mean_sum = bary_sum[valid].mean()
        print(f"  Barycentric sum (should be ~1.0): {mean_sum:.6f}")
        assert abs(mean_sum - 1.0) < 0.01, f"Barycentric sum off: {mean_sum}"

    print("\nAll tests passed!")


if __name__ == "__main__":
    test_rasterize()
