"""
Integration tests for Hunyuan3D-2 Mac 16GB pipeline.
Validates device resolver, sequential loading, shape generation, mesh simplification.
Requires model weights downloaded from HuggingFace.
"""
import os
import gc


def test_device_resolver():
    from hy3dgen.utils_device import get_device, empty_cache, get_generator
    device = get_device()
    assert device in ('mps', 'cuda', 'cpu'), f'Unexpected device: {device}'
    empty_cache()  # Should not raise
    gen = get_generator(42, device)
    assert gen is not None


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
    # All models should be on CPU
    mem = get_memory_info()
    assert mem.get('mps_allocated_gb', 0) < 1.0, f'Models loaded to MPS in lazy mode: {mem}'
    del pipeline
    gc.collect()


def test_shape_generation():
    import torch
    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.utils_device import get_device, get_memory_info, empty_cache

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

    image = Image.open('assets/demo.png').convert('RGBA')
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
    del pipeline
    gc.collect()
    empty_cache()

    mem = get_memory_info()
    peak = mem.get('mps_allocated_gb', mem.get('cuda_allocated_gb', 0))
    assert peak < 2.0, f'Memory not released after cleanup: {peak}GB'

    # Export GLB
    mesh.export('/tmp/test_output.glb')
    assert os.path.exists('/tmp/test_output.glb'), 'GLB export failed'
    assert os.path.getsize('/tmp/test_output.glb') > 1000, 'GLB file too small'
    os.remove('/tmp/test_output.glb')
    print(f'SUCCESS: Generated mesh with {len(mesh.vertices)} vertices, {len(mesh.faces)} faces')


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


def test_second_generation_no_oom():
    """Verify that a second generation doesn't OOM from memory fragmentation."""
    for i in range(2):
        test_shape_generation()
        print(f'Generation {i+1}/2 completed successfully')


if __name__ == '__main__':
    tests = [
        test_device_resolver,
        test_pipeline_lazy_load,
        test_shape_generation,
        test_simplify_for_zepeto,
        test_second_generation_no_oom,
    ]
    for test in tests:
        try:
            print(f'\nRunning {test.__name__}...')
            test()
            print(f'  PASSED')
        except Exception as e:
            print(f'  FAILED: {e}')
