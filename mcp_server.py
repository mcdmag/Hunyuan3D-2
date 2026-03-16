"""
MCP Server for Hunyuan3D-2 — thin wrapper over the HTTP inference server.
Exposes 3 tools for Claude Code to orchestrate text/image → 3D mesh workflows.
"""

from mcp.server.fastmcp import FastMCP
import httpx

mcp = FastMCP('hunyuan3d-mcp')
API_BASE = 'http://localhost:8081'


@mcp.tool()
async def generate_from_image(
    image_path: str,
    octree_resolution: int = 128,
    num_inference_steps: int = 5,
    guidance_scale: float = 5.0,
    seed: int = 1234,
) -> dict:
    """
    Generate a 3D mesh from a reference image file on disk.
    Use this when the user wants to convert a 2D image into a 3D GLB mesh.
    The image should be a clear front-facing view of the object on a white or transparent background.
    Returns a job_id immediately (async generation). Call get_mesh_status(job_id) repeatedly
    until status == 'completed' to get the glb_path. Then optionally call simplify_for_zepeto.
    POSTs to /send (async endpoint) — NOT /generate (sync blocking endpoint).
    """
    import base64
    import os
    if not os.path.exists(image_path):
        raise ValueError(f'Image file not found: {image_path}. Provide an absolute path to an existing image.')
    with open(image_path, 'rb') as f:
        image_base64 = base64.b64encode(f.read()).decode()
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.0)) as client:
            resp = await client.post(f'{API_BASE}/send', json={
                'image': image_base64,
                'octree_resolution': octree_resolution,
                'num_inference_steps': num_inference_steps,
                'guidance_scale': guidance_scale,
                'seed': seed,
            })
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        raise RuntimeError(
            f'Cannot connect to inference server at {API_BASE}. '
            'Start it first: python api_server_mac.py --port 8081'
        )
    except httpx.TimeoutException:
        raise RuntimeError(f'Inference server at {API_BASE} did not respond within 10 seconds.')
    return {'job_id': data['uid'], 'estimated_seconds': num_inference_steps * 30}


@mcp.tool()
async def get_mesh_status(job_id: str) -> dict:
    """
    Check the status of a 3D mesh generation job started by generate_from_image.
    Poll this repeatedly (every 5-15 seconds) until status == 'completed'.
    When completed, glb_path contains the filesystem path to the GLB file.
    Pass glb_path to simplify_for_zepeto, or tell the user the path for manual Blender import.
    Returns: {status: 'pending'|'processing'|'completed'|'error', phase: str, progress_pct: int, glb_path: str|None}
    """
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f'{API_BASE}/status/{job_id}')
            resp.raise_for_status()
            return resp.json()
    except httpx.ConnectError:
        raise RuntimeError(
            f'Cannot connect to inference server at {API_BASE}. '
            'It may have crashed during generation. Start it again: python api_server_mac.py --port 8081'
        )
    except httpx.TimeoutException:
        raise RuntimeError(f'Status check timed out. Server may be overloaded.')


@mcp.tool()
async def simplify_for_zepeto(
    glb_path: str,
    max_faces: int = 8000,
) -> dict:
    """
    Simplify a generated GLB mesh for use as a Zepeto avatar accessory or prop.
    Use glb_path from get_mesh_status (status == 'completed'). Both this MCP server
    and the HTTP inference server must share the same filesystem (both run on localhost).
    Runs FloaterRemover -> DegenerateFaceRemover -> FaceReducer(max_faces).
    The output file is saved next to the input with '_zepeto' suffix.
    Returns: {simplified_glb_path: str, face_count: int, vertex_count: int}
    Default max_faces=8000 matches Zepeto's recommended poly budget for accessories.
    """
    import os
    import trimesh
    from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer

    if not os.path.exists(glb_path):
        raise ValueError(f'GLB file not found: {glb_path}')
    if not (100 <= max_faces <= 100_000):
        raise ValueError(f'max_faces must be between 100 and 100000, got {max_faces}')

    # Load GLB — trimesh.load returns Scene for GLB files, flatten to single Trimesh
    scene = trimesh.load(glb_path)
    if isinstance(scene, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(scene.geometry.values()))
    else:
        mesh = scene

    # Run postprocessing pipeline
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=max_faces)

    # Export simplified mesh
    stem = os.path.splitext(glb_path)[0]
    simplified_path = f'{stem}_zepeto.glb'
    mesh.export(simplified_path)

    face_count = len(mesh.faces) if hasattr(mesh, 'faces') else 0
    vertex_count = len(mesh.vertices) if hasattr(mesh, 'vertices') else 0

    return {
        'simplified_glb_path': simplified_path,
        'face_count': face_count,
        'vertex_count': vertex_count,
    }


if __name__ == '__main__':
    mcp.run()
