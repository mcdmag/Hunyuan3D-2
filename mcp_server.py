"""
MCP Server for Hunyuan3D — uses fal.ai API for inference (zero local GPU).
Supports text-to-3D and image-to-3D via Hunyuan3D v3.1 Pro with full texture + PBR.
"""

import os
import time
import urllib.request

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP('hunyuan3d-mcp')

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'generated_meshes')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _download(url: str, local_path: str) -> float:
    """Download a file from URL, return size in MB."""
    urllib.request.urlretrieve(url, local_path)
    return os.path.getsize(local_path) / 1024**2


@mcp.tool()
def generate_from_text(
    prompt: str,
) -> dict:
    """
    Generate a fully textured 3D GLB model from a text description.
    Uses Hunyuan3D v3.1 Pro via fal.ai — best quality, full texture + PBR materials.
    No local GPU needed. Takes ~1-2 minutes.
    Returns paths to GLB file, thumbnail, and texture map.
    """
    import fal_client

    start = time.time()

    result = fal_client.subscribe(
        'fal-ai/hunyuan-3d/v3.1/pro/text-to-3d',
        arguments={'prompt': prompt},
        with_logs=True,
    )

    elapsed = time.time() - start
    ts = int(time.time())
    slug = prompt[:30].replace(' ', '_').replace('/', '-')
    outputs = {}

    # Download GLB
    if result.get('model_glb'):
        path = os.path.join(OUTPUT_DIR, f'{slug}_{ts}.glb')
        size = _download(result['model_glb']['url'], path)
        outputs['glb_path'] = path
        outputs['glb_size_mb'] = round(size, 1)

    # Download thumbnail
    if result.get('thumbnail'):
        path = os.path.join(OUTPUT_DIR, f'{slug}_{ts}_thumb.png')
        _download(result['thumbnail']['url'], path)
        outputs['thumbnail_path'] = path

    # Download texture map
    urls = result.get('model_urls', {})
    if urls.get('texture'):
        path = os.path.join(OUTPUT_DIR, f'{slug}_{ts}_texture.png')
        _download(urls['texture']['url'], path)
        outputs['texture_path'] = path

    outputs['generation_seconds'] = round(elapsed, 1)
    return outputs


@mcp.tool()
def generate_from_image(
    image_path: str,
) -> dict:
    """
    Generate a fully textured 3D GLB model from a reference image.
    Uses Hunyuan3D v3.1 Pro via fal.ai — best quality, full texture + PBR materials.
    The image should be a clear view of the object, ideally on a white/transparent background.
    No local GPU needed. Takes ~1-2 minutes.
    """
    import fal_client

    if not os.path.exists(image_path):
        raise ValueError(f'Image not found: {image_path}')

    image_url = fal_client.upload_file(image_path)

    start = time.time()

    result = fal_client.subscribe(
        'fal-ai/hunyuan-3d/v3.1/pro/image-to-3d',
        arguments={'input_image_url': image_url},
        with_logs=True,
    )

    elapsed = time.time() - start
    ts = int(time.time())
    name = os.path.splitext(os.path.basename(image_path))[0]
    outputs = {}

    if result.get('model_glb'):
        path = os.path.join(OUTPUT_DIR, f'{name}_{ts}.glb')
        size = _download(result['model_glb']['url'], path)
        outputs['glb_path'] = path
        outputs['glb_size_mb'] = round(size, 1)

    if result.get('thumbnail'):
        path = os.path.join(OUTPUT_DIR, f'{name}_{ts}_thumb.png')
        _download(result['thumbnail']['url'], path)
        outputs['thumbnail_path'] = path

    urls = result.get('model_urls', {})
    if urls.get('texture'):
        path = os.path.join(OUTPUT_DIR, f'{name}_{ts}_texture.png')
        _download(urls['texture']['url'], path)
        outputs['texture_path'] = path

    outputs['generation_seconds'] = round(elapsed, 1)
    return outputs


@mcp.tool()
def simplify_for_zepeto(
    glb_path: str,
    max_faces: int = 8000,
) -> dict:
    """
    Simplify a generated GLB mesh for Zepeto avatar accessories/props.
    Runs FloaterRemover -> DegenerateFaceRemover -> FaceReducer.
    Default 8000 faces matches Zepeto's poly budget for accessories.
    """
    import trimesh
    from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer

    if not os.path.exists(glb_path):
        raise ValueError(f'GLB not found: {glb_path}')
    if not (100 <= max_faces <= 100_000):
        raise ValueError(f'max_faces must be 100-100000, got {max_faces}')

    scene = trimesh.load(glb_path)
    if isinstance(scene, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(scene.geometry.values()))
    else:
        mesh = scene

    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=max_faces)

    stem = os.path.splitext(glb_path)[0]
    out_path = f'{stem}_zepeto.glb'
    mesh.export(out_path)

    return {
        'simplified_glb_path': out_path,
        'face_count': len(mesh.faces),
        'vertex_count': len(mesh.vertices),
    }


@mcp.tool()
def import_to_blender(
    glb_path: str,
    blender_mcp_port: int = 9876,
) -> dict:
    """
    Import a GLB file into Blender via BlenderMCP socket.
    Clears the scene, imports the model, sets material preview, and frames it.
    BlenderMCP addon must be running in Blender.
    """
    import socket
    import json

    if not os.path.exists(glb_path):
        raise ValueError(f'GLB not found: {glb_path}')

    abs_path = os.path.abspath(glb_path)

    code = (
        'import bpy\n'
        'bpy.ops.object.select_all(action="SELECT")\n'
        'bpy.ops.object.delete(use_global=False)\n'
        f'bpy.ops.import_scene.gltf(filepath="{abs_path}")\n'
        'imported = bpy.context.selected_objects\n'
        'for area in bpy.context.screen.areas:\n'
        '    if area.type == "VIEW_3D":\n'
        '        for space in area.spaces:\n'
        '            if space.type == "VIEW_3D":\n'
        '                space.shading.type = "MATERIAL"\n'
        '        override = {"area": area, "region": area.regions[-1]}\n'
        '        with bpy.context.temp_override(**override):\n'
        '            bpy.ops.view3d.view_selected()\n'
        '        break\n'
        'total_v = sum(len(o.data.vertices) for o in bpy.data.objects if o.type=="MESH")\n'
        'total_f = sum(len(o.data.polygons) for o in bpy.data.objects if o.type=="MESH")\n'
        'print(f"Imported {len(imported)} objects, {total_v} verts, {total_f} faces")\n'
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect(('localhost', blender_mcp_port))
        sock.settimeout(30)
        sock.sendall(json.dumps({'type': 'execute_code', 'params': {'code': code}}).encode('utf-8'))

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
        r = json.loads(response.decode('utf-8'))
        return {'status': r.get('status', 'unknown'), 'message': str(r.get('result', r.get('message', '')))}
    return {'status': 'error', 'message': 'No response from Blender'}


if __name__ == '__main__':
    mcp.run()
