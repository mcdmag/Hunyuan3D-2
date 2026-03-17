"""
MCP Server for Hunyuan3D-2 — uses HuggingFace Space API for inference (zero local GPU).
Exposes tools for Claude Code to orchestrate image → 3D mesh workflows.
"""

import os
import shutil

from mcp.server.fastmcp import FastMCP

mcp = FastMCP('hunyuan3d-mcp')

# Output directory for generated meshes
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'generated_meshes')
os.makedirs(OUTPUT_DIR, exist_ok=True)


@mcp.tool()
def generate_from_image(
    image_path: str,
    octree_resolution: int = 256,
    num_inference_steps: int = 5,
    guidance_scale: float = 5.0,
    seed: int = 1234,
) -> dict:
    """
    Generate a 3D GLB mesh from a reference image using Hunyuan3D-2 via HuggingFace Space.
    No local GPU needed — inference runs on HF's servers.
    The image should be a clear front-facing view of the object on a white or transparent background.
    Returns the local path to the downloaded GLB file, mesh stats, and generation time.
    """
    from gradio_client import Client, handle_file

    if not os.path.exists(image_path):
        raise ValueError(f'Image file not found: {image_path}. Provide an absolute path to an existing image.')

    client = Client('tencent/Hunyuan3D-2')

    result = client.predict(
        caption=None,
        image=handle_file(image_path),
        mv_image_front=None,
        mv_image_back=None,
        mv_image_left=None,
        mv_image_right=None,
        steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
        octree_resolution=octree_resolution,
        check_box_rembg=True,
        num_chunks=8000,
        randomize_seed=False,
        api_name='/shape_generation'
    )

    # Extract GLB path from result
    glb_result = result[0]
    mesh_stats = result[2]
    if isinstance(glb_result, dict):
        glb_path = glb_result.get('value', str(glb_result))
    else:
        glb_path = str(glb_result)

    # Copy to persistent output directory
    import time
    filename = f'hunyuan3d_{int(time.time())}_{seed}.glb'
    local_path = os.path.join(OUTPUT_DIR, filename)
    shutil.copy(glb_path, local_path)

    return {
        'glb_path': local_path,
        'faces': mesh_stats.get('number_of_faces', 0),
        'vertices': mesh_stats.get('number_of_vertices', 0),
        'generation_time_seconds': mesh_stats.get('time', {}).get('total', 0),
        'params': mesh_stats.get('params', {}),
    }


@mcp.tool()
def generate_from_text(
    prompt: str,
    octree_resolution: int = 256,
    num_inference_steps: int = 5,
    guidance_scale: float = 5.0,
    seed: int = 1234,
) -> dict:
    """
    Generate a 3D GLB mesh from a text description using Hunyuan3D-2 via HuggingFace Space.
    No local GPU needed. The text prompt describes the 3D object to generate.
    Returns the local path to the downloaded GLB file and mesh stats.
    """
    from gradio_client import Client

    client = Client('tencent/Hunyuan3D-2')

    result = client.predict(
        caption=prompt,
        image=None,
        mv_image_front=None,
        mv_image_back=None,
        mv_image_left=None,
        mv_image_right=None,
        steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
        octree_resolution=octree_resolution,
        check_box_rembg=True,
        num_chunks=8000,
        randomize_seed=False,
        api_name='/shape_generation'
    )

    glb_result = result[0]
    mesh_stats = result[2]
    if isinstance(glb_result, dict):
        glb_path = glb_result.get('value', str(glb_result))
    else:
        glb_path = str(glb_result)

    import time
    filename = f'hunyuan3d_{int(time.time())}_{seed}.glb'
    local_path = os.path.join(OUTPUT_DIR, filename)
    shutil.copy(glb_path, local_path)

    return {
        'glb_path': local_path,
        'faces': mesh_stats.get('number_of_faces', 0),
        'vertices': mesh_stats.get('number_of_vertices', 0),
        'generation_time_seconds': mesh_stats.get('time', {}).get('total', 0),
    }


@mcp.tool()
def simplify_for_zepeto(
    glb_path: str,
    max_faces: int = 8000,
) -> dict:
    """
    Simplify a generated GLB mesh for use as a Zepeto avatar accessory or prop.
    Runs FloaterRemover -> DegenerateFaceRemover -> FaceReducer(max_faces).
    The output file is saved next to the input with '_zepeto' suffix.
    Default max_faces=8000 matches Zepeto's recommended poly budget for accessories.
    """
    import trimesh
    from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer

    if not os.path.exists(glb_path):
        raise ValueError(f'GLB file not found: {glb_path}')
    if not (100 <= max_faces <= 100_000):
        raise ValueError(f'max_faces must be between 100 and 100000, got {max_faces}')

    scene = trimesh.load(glb_path)
    if isinstance(scene, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(scene.geometry.values()))
    else:
        mesh = scene

    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=max_faces)

    stem = os.path.splitext(glb_path)[0]
    simplified_path = f'{stem}_zepeto.glb'
    mesh.export(simplified_path)

    return {
        'simplified_glb_path': simplified_path,
        'face_count': len(mesh.faces) if hasattr(mesh, 'faces') else 0,
        'vertex_count': len(mesh.vertices) if hasattr(mesh, 'vertices') else 0,
    }


@mcp.tool()
def import_to_blender(
    glb_path: str,
    blender_mcp_port: int = 9876,
) -> dict:
    """
    Import a GLB mesh file into Blender via BlenderMCP socket connection.
    BlenderMCP addon must be running in Blender on the specified port.
    Deletes the default cube, imports the GLB, and frames it in the viewport.
    """
    import socket
    import json

    if not os.path.exists(glb_path):
        raise ValueError(f'GLB file not found: {glb_path}')

    abs_path = os.path.abspath(glb_path)

    code = (
        'import bpy\n'
        '# Remove default cube\n'
        'for obj in list(bpy.data.objects):\n'
        '    if obj.name == "Cube":\n'
        '        bpy.data.objects.remove(obj, do_unlink=True)\n'
        'bpy.ops.object.select_all(action="DESELECT")\n'
        f'bpy.ops.import_scene.gltf(filepath="{abs_path}")\n'
        'imported = bpy.context.selected_objects\n'
        'for area in bpy.context.screen.areas:\n'
        '    if area.type == "VIEW_3D":\n'
        '        for space in area.spaces:\n'
        '            if space.type == "VIEW_3D":\n'
        '                space.shading.type = "SOLID"\n'
        '                space.shading.light = "MATCAP"\n'
        '        override = {"area": area, "region": area.regions[-1]}\n'
        '        with bpy.context.temp_override(**override):\n'
        '            bpy.ops.view3d.view_selected()\n'
        '        break\n'
        'print(f"Imported {len(imported)} objects")\n'
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect(('localhost', blender_mcp_port))
        sock.settimeout(30)
        command = {'type': 'execute_code', 'params': {'code': code}}
        sock.sendall(json.dumps(command).encode('utf-8'))

        response = b''
        while True:
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                response += chunk
                try:
                    json.loads(response.decode('utf-8'))
                    break
                except json.JSONDecodeError:
                    continue
            except socket.timeout:
                break
    finally:
        sock.close()

    if response:
        result = json.loads(response.decode('utf-8'))
        return {'status': result.get('status', 'unknown'), 'message': str(result.get('result', result.get('message', '')))}
    return {'status': 'error', 'message': 'No response from Blender'}


if __name__ == '__main__':
    mcp.run()
