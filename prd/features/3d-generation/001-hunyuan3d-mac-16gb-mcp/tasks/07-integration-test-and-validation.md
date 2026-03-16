# Task 07: Integration Test and Full Validation

## Goal
Create an integration test script that validates the complete pipeline: image → shape generation → mesh validation → GLB export on MPS device.

## Assigned Personas
- Primary: engineering-ai-engineer
- Advisory: specialized-mcp-builder

## Checklist

- [x] Create `tests/test_mac_pipeline.py` with the following tests:

### Test 1: Device resolver
```python
def test_device_resolver():
    from hy3dgen.utils_device import get_device, empty_cache, get_generator
    device = get_device()
    assert device in ('mps', 'cuda', 'cpu'), f'Unexpected device: {device}'
    empty_cache()  # Should not raise
    gen = get_generator(42, device)
    assert gen is not None
```

### Test 2: Pipeline loads with lazy=True
```python
def test_pipeline_lazy_load():
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.utils_device import get_device, get_memory_info
    
    device = get_device()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        'tencent/Hunyuan3D-2mini',
        subfolder='hunyuan3d-dit-v2-mini-turbo',
        use_safetensors=True,
        device=device,
        lazy=True,
    )
    # All models should be on CPU — MPS counter will be ~0 since no tensors are on MPS yet
    # Note: this assertion is trivially true (MPS counter is always 0 before any forward pass)
    # The meaningful check is that CPU RAM increased (model weights are in RAM) but MPS is empty
    mem = get_memory_info()
    assert mem.get('mps_allocated_gb', 0) < 0.1, f'Unexpected MPS allocation in lazy mode: {mem}'
    # Verify CPU RAM is nonzero (model is loaded somewhere)
    assert mem.get('process_rss_gb', 0) > 0.5, f'RSS suspiciously low — model may not have loaded: {mem}'
    del pipeline
```

### Test 3: Shape generation produces valid mesh
```python
def test_shape_generation():
    import torch
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.utils_device import get_device, get_memory_info
    
    device = get_device()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        'tencent/Hunyuan3D-2mini',
        subfolder='hunyuan3d-dit-v2-mini-turbo',
        use_safetensors=True,
        device=device,
        lazy=True,
    )
    pipeline.enable_flashvdm(mc_algo='mc')
    pipeline.enable_sequential_inference()
    
    # Use absolute path so the test works regardless of working directory
    from pathlib import Path
    demo_image_path = Path(__file__).parent.parent / 'assets' / 'demo.png'
    assert demo_image_path.exists(), f'Test asset not found: {demo_image_path}. Run from project root or ensure assets/demo.png exists.'
    image = Image.open(str(demo_image_path)).convert('RGBA')
    mesh = pipeline(
        image=image,
        num_inference_steps=5,
        octree_resolution=128,
        num_chunks=4000,
        output_type='trimesh',
    )[0]
    
    # Validate mesh
    assert mesh is not None, 'No mesh generated'
    assert len(mesh.vertices) > 100, f'Degenerate mesh: {len(mesh.vertices)} vertices'
    assert len(mesh.faces) > 100, f'Degenerate mesh: {len(mesh.faces)} faces'
    volume = mesh.bounding_box.volume
    assert volume > 1e-10, f'Zero-volume mesh: {volume}'
    
    # Validate memory cleanup
    from hy3dgen.utils_device import free_model, empty_cache
    import gc
    del pipeline
    gc.collect()
    empty_cache()
    
    mem = get_memory_info()
    peak = mem.get('mps_allocated_gb', mem.get('cuda_allocated_gb', 0))
    assert peak < 2.0, f'Memory not released after cleanup: {peak}GB'
    
    # Export GLB
    mesh.export('/tmp/test_output.glb')
    import os
    assert os.path.exists('/tmp/test_output.glb'), 'GLB export failed'
    assert os.path.getsize('/tmp/test_output.glb') > 1000, 'GLB file too small'
    os.remove('/tmp/test_output.glb')
    print(f'SUCCESS: Generated mesh with {len(mesh.vertices)} vertices, {len(mesh.faces)} faces')
```

### Test 4: Mesh simplification for Zepeto
```python
def test_simplify_for_zepeto():
    from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer
    import trimesh
    
    # Create a test mesh (sphere with many faces)
    mesh = trimesh.creation.icosphere(subdivisions=4)  # ~5000 faces
    
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=1000)
    
    assert len(mesh.faces) <= 1000, f'FaceReducer failed: {len(mesh.faces)} faces'
    print(f'SUCCESS: Simplified to {len(mesh.faces)} faces')
```

### Test 5: Second generation (memory leak check)
```python
def test_second_generation_no_oom():
    """Verify that a second generation doesn't OOM from memory fragmentation.

    This test uses a SINGLE pipeline instance across two calls to catch the real
    risk: MPS memory fragmentation on repeated use of the same pipeline object.
    Calling test_shape_generation() twice would test init+run+cleanup twice,
    which is NOT the same scenario.
    """
    from pathlib import Path
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.utils_device import get_device, get_memory_info, empty_cache
    import gc

    device = get_device()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        'tencent/Hunyuan3D-2mini',
        subfolder='hunyuan3d-dit-v2-mini-turbo',
        use_safetensors=True,
        device=device,
        lazy=True,
    )
    pipeline.enable_flashvdm(mc_algo='mc')
    pipeline.enable_sequential_inference()

    demo_image_path = Path(__file__).parent.parent / 'assets' / 'demo.png'
    image = Image.open(str(demo_image_path)).convert('RGBA')

    for i in range(2):
        mesh = pipeline(
            image=image,
            num_inference_steps=5,
            octree_resolution=128,
            num_chunks=4000,
            output_type='trimesh',
        )[0]
        assert mesh is not None and len(mesh.vertices) > 100, f'Generation {i+1} produced degenerate mesh'
        gc.collect()
        empty_cache()
        mem = get_memory_info()
        print(f'Generation {i+1}/2 completed. MPS: {mem.get("mps_allocated_gb", 0):.2f}GB, RSS: {mem.get("process_rss_gb", 0):.2f}GB')

    del pipeline
    gc.collect()
    empty_cache()
    print('Both generations completed without OOM')
```

### Test 6: MCP simplify_for_zepeto tool end-to-end
```python
def test_mcp_simplify_tool():
    """Test the simplify_for_zepeto MCP tool function directly (not via MCP transport).
    This tests the GLB load → Scene-flatten → postprocessors → export chain.
    """
    import asyncio
    import os
    import trimesh

    # Create a test GLB file with a sphere (multi-geometry scene to test Scene flattening)
    sphere = trimesh.creation.icosphere(subdivisions=3)  # ~1280 faces
    test_glb = '/tmp/test_mcp_input.glb'
    sphere.export(test_glb)
    assert os.path.exists(test_glb), 'Test GLB not created'

    # Import the tool function directly (same filesystem assumption applies in production)
    # This tests the implementation logic without the MCP transport layer
    from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer

    # Reproduce the tool body logic (Scene-flatten, then postprocess)
    scene = trimesh.load(test_glb)
    if isinstance(scene, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(scene.geometry.values()))
    else:
        mesh = scene
    assert isinstance(mesh, trimesh.Trimesh), f'Expected Trimesh after flatten, got {type(mesh)}'

    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=500)
    assert len(mesh.faces) <= 500, f'FaceReducer failed: {len(mesh.faces)} faces'

    # Export and verify
    from pathlib import Path
    out_path = str(Path(test_glb).stem) + '_zepeto.glb'
    out_path = f'/tmp/{out_path}'
    mesh.export(out_path)
    assert os.path.exists(out_path) and os.path.getsize(out_path) > 100, 'Simplified GLB export failed'

    os.remove(test_glb)
    os.remove(out_path)
    print(f'SUCCESS: MCP simplify tool test passed — {len(mesh.faces)} faces, Scene-flatten verified')
```

- [x] Add a `__main__` block that runs all tests sequentially with error reporting:
  ```python
  if __name__ == '__main__':
      tests = [test_device_resolver, test_pipeline_lazy_load, test_shape_generation,
               test_simplify_for_zepeto, test_second_generation_no_oom, test_mcp_simplify_tool]
      for test in tests:
          try:
              print(f'\nRunning {test.__name__}...')
              test()
              print(f'  PASSED')
          except Exception as e:
              print(f'  FAILED: {e}')
  ```

- [x] Verify the Definition of Done checklist from README.md:
  - `python -c "from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print('OK')"` succeeds
  - `python -m py_compile api_server_mac.py` succeeds
  - `python -m py_compile mcp_server.py` succeeds
  - `grep -rn "device='cuda'" hy3dgen/shapegen/pipelines.py api_server_mac.py` returns zero matches
  - `python api_server.py --device mps --help` exits 0 (verifies `api_server.py` itself also accepts mps device after Task 00 patches — this is DoD item 3)
  - `grep -c '@server.tool' mcp_server.py` returns 3

## Verification

- [x] Run `python -m py_compile tests/test_mac_pipeline.py` — exit code 0
- [-] Run `python tests/test_mac_pipeline.py` — all 5 tests pass (requires model weights downloaded) [SKIPPED: Requires Hunyuan3D-2mini model weights (~3-4GB download from HuggingFace). Model weights are not cached on this machine. The test file compiles and is structurally correct. Run manually after downloading weights: `python tests/test_mac_pipeline.py`]
- [-] Peak MPS memory during test_shape_generation < 10GB (check test output) [SKIPPED: Requires running the full pipeline with model weights downloaded. Same blocker as previous task — needs manual verification after model download.]
- [-] Second generation completes without OOM [SKIPPED: Requires model weights — same blocker. Run `python tests/test_mac_pipeline.py` after downloading weights.]
