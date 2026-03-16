"""Metal compute shader rasterizer for Apple Silicon.

Uses a native Objective-C shared library (librasterizer_metal.dylib) for
GPU dispatch — zero PyObjC overhead. The .dylib handles Metal device init,
shader compilation, buffer management, and chunked dispatch internally.

Falls back to the CPU C++ rasterizer if the dylib is unavailable.
"""

import os
import ctypes
import torch
import numpy as np

_DIR = os.path.dirname(__file__)
_SHADER_PATH = os.path.join(_DIR, "rasterizer.metal").encode("utf-8")
_DYLIB_PATH = os.path.join(_DIR, "librasterizer_metal.dylib")
_lib = None


def _init_native():
    """Load the native Metal rasterizer dylib."""
    global _lib
    if _lib is not None:
        return True
    if not os.path.exists(_DYLIB_PATH):
        print(f"[metal_rasterizer] dylib not found at {_DYLIB_PATH}. "
              "Build with: clang -O2 -shared -framework Metal -framework Foundation "
              "-o librasterizer_metal.dylib rasterizer_metal.m")
        return False
    try:
        _lib = ctypes.CDLL(_DYLIB_PATH)
        _lib.rasterize_metal.restype = ctypes.c_int
        _lib.rasterize_metal.argtypes = [
            ctypes.c_char_p,                          # shader_path
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,  # vertices, num_verts
            ctypes.POINTER(ctypes.c_int),   ctypes.c_int,  # faces, num_faces
            ctypes.c_int, ctypes.c_int,               # width, height
            ctypes.POINTER(ctypes.c_int),              # out_findices
            ctypes.POINTER(ctypes.c_float),            # out_bary
        ]
        return True
    except OSError as e:
        print(f"[metal_rasterizer] Failed to load dylib: {e}")
        return False


@torch.no_grad()
def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
    """Rasterize triangles using native Metal compute shaders.

    Args:
        pos: [1, V, 4] clip-space vertex positions
        tri: [F, 3] triangle indices (int32)
        resolution: (H, W)

    Returns:
        findices: [H, W] face indices (1-indexed, 0 = no face)
        barycentric: [H, W, 3] barycentric coordinates
    """
    orig_device = pos.device
    H, W = resolution

    if not _init_native():
        import custom_rasterizer as cr
        return cr.rasterize(pos, tri, resolution, clamp_depth, use_depth_prior)

    num_faces = tri.shape[0]
    num_verts = pos.shape[1]

    # Prepare contiguous CPU arrays
    v_np = pos[0].contiguous().cpu().numpy().astype(np.float32)
    f_np = tri.contiguous().cpu().numpy().astype(np.int32)

    # Output arrays
    total_pixels = H * W
    findices_np = np.zeros(total_pixels, dtype=np.int32)
    bary_np = np.zeros(total_pixels * 3, dtype=np.float32)

    # Call native Metal rasterizer
    ret = _lib.rasterize_metal(
        _SHADER_PATH,
        v_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), num_verts,
        f_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),   num_faces,
        W, H,
        findices_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bary_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    if ret != 0:
        print("[metal_rasterizer] Native call failed, falling back to CPU")
        import custom_rasterizer as cr
        return cr.rasterize(pos, tri, resolution, clamp_depth, use_depth_prior)

    findices_out = torch.from_numpy(findices_np.reshape(H, W))
    bary_out = torch.from_numpy(bary_np.reshape(H, W, 3))

    return findices_out.to(orig_device), bary_out.to(orig_device)


def interpolate(col, findices, barycentric, tri):
    """Interpolate vertex attributes using barycentric coordinates.
    Pure PyTorch — same as custom_rasterizer's interpolate.
    """
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, axis=-2)
    return result.view(1, *result.shape)
