# Task 04: MCP Server with 3 Tools for Claude Code Integration

## Goal
Create an MCP server that exposes 3 tools for Claude Code to orchestrate the Hunyuan3D inference pipeline. The MCP server is a thin wrapper that delegates to the HTTP inference server.

## Assigned Personas
- Primary: specialized-mcp-builder
- Advisory: engineering-ai-engineer

## Checklist

- [x] Create `mcp_server.py` in the project root with the following MCP tools using the `mcp` Python SDK:

### Tool 1: `generate_from_image`
```python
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
```

### Tool 2: `get_mesh_status`
```python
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
```

### Tool 3: `simplify_for_zepeto`
```python
@mcp.tool()
async def simplify_for_zepeto(
    glb_path: str,
    max_faces: int = 8000,
) -> dict:
    """
    Simplify a generated GLB mesh for use as a Zepeto avatar accessory or prop.
    Use glb_path from get_mesh_status (status == 'completed'). Both this MCP server
    and the HTTP inference server must share the same filesystem (both run on localhost).
    Runs FloaterRemover → DegenerateFaceRemover → FaceReducer(max_faces).
    The output file is saved next to the input with '_zepeto' suffix.
    Returns: {simplified_glb_path: str, face_count: int, vertex_count: int}
    Default max_faces=8000 matches Zepeto's recommended poly budget for accessories.
    """
    # Load GLB with trimesh
    # Run FloaterRemover → DegenerateFaceRemover → FaceReducer(max_facenum=max_faces)
    # Export to {original_stem}_zepeto.glb
    # Return {simplified_glb_path: str, face_count: int, vertex_count: int}
```

- [x] Use the `mcp` Python SDK (install via `pip install mcp`). Use **`FastMCP`** — NOT the low-level `Server` class. The `.tool()` decorator is only available on `FastMCP`. Server setup:
  ```python
  from mcp.server.fastmcp import FastMCP
  import httpx

  mcp = FastMCP('hunyuan3d-mcp')
  API_BASE = 'http://localhost:8081'
  ```
  **Do NOT use `from mcp.server import Server`** — that is the low-level class (`mcp.server.lowlevel.server.Server`) which has no `.tool()` method. It would crash with `AttributeError: 'Server' object has no attribute 'tool'`.

- [x] Error handling: catch `httpx.ConnectError` and `httpx.TimeoutException` in each tool that calls the HTTP server. Raise `RuntimeError` with a message that includes the server address and the command to start it. (See concrete patterns in Tool 1 and Tool 2 above.)

- [x] Add a `main()` entry point using the **FastMCP** run pattern. Do NOT manually wire `stdio_server` — that is the low-level pattern:
  ```python
  if __name__ == '__main__':
      mcp.run()
  ```
  `FastMCP.run()` is synchronous and handles the stdio transport internally via `anyio.run(self.run_stdio_async)`. Alternatively: `import asyncio; asyncio.run(mcp.run_stdio_async())` — both are equivalent.

- [x] For `simplify_for_zepeto`, import the postprocessors directly (no HTTP call needed). Also validate `max_faces` range before processing:
  ```python
  from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer
  import trimesh

  # In the tool body:
  if not (100 <= max_faces <= 100_000):
      raise ValueError(f'max_faces must be between 100 and 100000, got {max_faces}')

  # Load GLB and flatten Scene to Trimesh before processing
  # trimesh.load on a GLB returns a trimesh.Scene, not a trimesh.Trimesh
  scene = trimesh.load(glb_path)
  if isinstance(scene, trimesh.Scene):
      mesh = trimesh.util.concatenate(list(scene.geometry.values()))
  else:
      mesh = scene
  ```

- [x] Add `requirements_mcp.txt` with: `mcp>=1.0.0`, `httpx>=0.25.0`, `trimesh>=3.0`. Note: `pymeshlab` is also required transitively (used by `FloaterRemover`, `DegenerateFaceRemover`, `FaceReducer`). Add a comment in the requirements file: `# pymeshlab must be installed separately — see main requirements.txt`

## Verification

- [x] Run `python -m py_compile mcp_server.py` — exit code 0
- [x] Run `python -c "from mcp.server.fastmcp import FastMCP; print('FastMCP SDK available')"` — prints message (after installing mcp)
- [ ] Run `grep -c '@mcp.tool' mcp_server.py` — returns 3 (three tools defined; the variable is `mcp = FastMCP(...)`, so the decorator is `@mcp.tool()`)
