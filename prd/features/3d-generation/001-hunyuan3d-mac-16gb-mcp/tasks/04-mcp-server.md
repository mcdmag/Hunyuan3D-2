# Task 04: MCP Server with 3 Tools for Claude Code Integration

## Goal
Create an MCP server that exposes 3 tools for Claude Code to orchestrate the Hunyuan3D inference pipeline. The MCP server is a thin wrapper that delegates to the HTTP inference server.

## Assigned Personas
- Primary: specialized-mcp-builder
- Advisory: engineering-ai-engineer

## Checklist

- [ ] Create `mcp_server.py` in the project root with the following MCP tools using the `mcp` Python SDK:

### Tool 1: `generate_from_image`
```python
@server.tool()
async def generate_from_image(
    image_path: str,
    octree_resolution: int = 128,
    num_inference_steps: int = 5,
    guidance_scale: float = 5.0,
    seed: int = 1234,
) -> dict:
    """
    Generate a 3D mesh from a reference image.
    Returns a job_id for tracking progress.
    The image should be a clear front-facing view of the object on a white/transparent background.
    """
    # Read image, base64 encode, POST to http://localhost:8081/send
    # Return {job_id: str, estimated_seconds: int}
```

### Tool 2: `get_mesh_status`
```python
@server.tool()
async def get_mesh_status(job_id: str) -> dict:
    """
    Check the status of a mesh generation job.
    Returns status (pending/processing/completed/error), progress percentage, and GLB file path when done.
    """
    # GET http://localhost:8081/status/{job_id}
    # Return {status: str, phase: str, progress_pct: int, glb_path: str|None}
```

### Tool 3: `simplify_for_zepeto`
```python
@server.tool()
async def simplify_for_zepeto(
    glb_path: str,
    max_faces: int = 8000,
) -> dict:
    """
    Simplify a generated mesh for Zepeto avatar accessories.
    Runs FloaterRemover, DegenerateFaceRemover, and FaceReducer.
    Returns the path to the simplified GLB file.
    """
    # Load GLB with trimesh
    # Run FloaterRemover → DegenerateFaceRemover → FaceReducer(max_facenum=max_faces)
    # Export to {original_stem}_zepeto.glb
    # Return {simplified_glb_path: str, face_count: int, vertex_count: int}
```

- [ ] Use the `mcp` Python SDK (install via `pip install mcp`). Server setup:
  ```python
  from mcp.server import Server
  from mcp.server.stdio import stdio_server
  import httpx
  
  server = Server('hunyuan3d-mcp')
  API_BASE = 'http://localhost:8081'
  ```

- [ ] Add error handling: if the HTTP server is not running, return a clear error message suggesting to start `api_server_mac.py`

- [ ] Add a `main()` entry point that runs the MCP server via stdio transport:
  ```python
  async def main():
      async with stdio_server() as (read, write):
          await server.run(read, write, server.create_initialization_options())
  
  if __name__ == '__main__':
      import asyncio
      asyncio.run(main())
  ```

- [ ] For `simplify_for_zepeto`, import the postprocessors directly (no HTTP call needed):
  ```python
  from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer
  ```

- [ ] Add `requirements_mcp.txt` with: `mcp>=1.0.0`, `httpx>=0.25.0`

## Verification

- [ ] Run `python -m py_compile mcp_server.py` — exit code 0
- [ ] Run `python -c "from mcp.server import Server; print('MCP SDK available')"` — prints message (after installing mcp)
- [ ] Run `grep -c '@server.tool' mcp_server.py` — returns 3 (three tools defined)
