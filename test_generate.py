"""
Real end-to-end test: generate a 3D GLB from an image on MPS with memory monitoring.
"""
import gc
import time
import os
import torch
from PIL import Image
from hy3dgen.utils_device import get_device, get_memory_info, empty_cache, configure_mps_env

configure_mps_env()

def log_mem(label):
    info = get_memory_info()
    mps = info.get('mps_allocated_gb', 0)
    rss = info.get('process_rss_gb', 0)
    avail = info.get('system_available_gb', 0)
    print(f"[MEM {label}] MPS={mps:.2f}GB  RSS={rss:.2f}GB  Available={avail:.2f}GB")
    return mps

print("="*60)
print("Hunyuan3D-2mini MPS Generation Test")
print("="*60)

device = get_device()
print(f"Device: {device}")
log_mem("START")

# Load pipeline with lazy mode
print("\n--- Loading pipeline (lazy=True) ---")
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    'tencent/Hunyuan3D-2mini',
    subfolder='hunyuan3d-dit-v2-mini-turbo',
    use_safetensors=True,
    device=device,
    lazy=True,
)
log_mem("AFTER LAZY LOAD")

# Skip FlashVDM — use standard VAE decoder with mc (marching cubes)
# FlashVDM has MPS compatibility issues in hierarchical volume decoding
print("\n--- Using standard VAE decoder (no FlashVDM) ---")

print("\n--- Enabling sequential inference ---")
pipeline.enable_sequential_inference()
log_mem("AFTER SEQ ENABLE")

# Load test image
print("\n--- Loading test image ---")
image = Image.open('assets/demo.png').convert('RGBA')
print(f"Image size: {image.size}")

# Run generation with standard marching cubes
print("\n--- Starting generation ---")
print("  octree_resolution=256, steps=5, mc_algo=mc")
start = time.time()

peak_during = 0.0
def track_mem_callback(step_idx, t, outputs):
    global peak_during
    info = get_memory_info()
    mps = info.get('mps_allocated_gb', 0)
    if mps > peak_during:
        peak_during = mps
    print(f"  Step {step_idx+1}/5 - MPS: {mps:.2f}GB")

mesh = pipeline(
    image=image,
    num_inference_steps=5,
    octree_resolution=256,
    num_chunks=8000,
    mc_algo='mc',
    output_type='trimesh',
    guidance_scale=5.0,
    callback=track_mem_callback,
    callback_steps=1,
)[0]

elapsed = time.time() - start
post_mps = log_mem("AFTER GENERATION")
peak_mps = max(peak_during, post_mps)
print(f"\nGeneration took {elapsed:.1f} seconds")
print(f"Peak MPS during diffusion: {peak_during:.2f}GB")

# Validate mesh
if mesh is None:
    print("FAILED: No mesh generated!")
else:
    verts = len(mesh.vertices)
    faces = len(mesh.faces)
    volume = mesh.bounding_box.volume if hasattr(mesh, 'bounding_box') else 0
    print(f"\nMesh: {verts} vertices, {faces} faces, volume={volume:.6f}")

    # Export GLB
    output_path = 'test_output.glb'
    mesh.export(output_path)
    size_mb = os.path.getsize(output_path) / 1024**2
    print(f"Exported to {output_path} ({size_mb:.1f} MB)")

    if verts > 100 and volume > 1e-10:
        print("\nSUCCESS: Valid mesh generated!")
    else:
        print("\nWARNING: Mesh may be degenerate")

# Cleanup
print("\n--- Cleanup ---")
del pipeline
gc.collect()
empty_cache()
log_mem("AFTER CLEANUP")

print(f"\n{'='*60}")
print(f"RESULT: Peak MPS = {peak_mps:.2f}GB")
if peak_mps < 10:
    print(f"MEMORY OK: {peak_mps:.2f}GB peak is safe for 16GB Mac")
else:
    print(f"MEMORY WARNING: {peak_mps:.2f}GB peak may be too high for 16GB Mac")
print(f"{'='*60}")
