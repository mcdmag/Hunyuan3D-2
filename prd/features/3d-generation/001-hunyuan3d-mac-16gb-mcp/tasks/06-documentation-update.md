# Task 06: Documentation Update

## Prerequisites
**Depends on Task 03** (creates `api_server_mac.py`) and **Task 04** (creates `mcp_server.py`). The verification step `python -m py_compile api_server_mac.py` will fail if Task 03 has not been completed.

## Goal
Update project documentation to cover Mac 16GB setup, MCP server usage, and Zepeto workflow.

## Assigned Personas
- Primary: specialized-mcp-builder

## Checklist

- [x] Update the project root `README.md` to add a **Mac 16GB Setup** section after the existing installation section:
  ```markdown
  ## Mac 16GB Setup (Apple Silicon)
  
  For Macs with 16GB unified memory, use the optimized server:
  
  ### Quick Start
  ```bash
  # Set MPS memory management
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
  
  # Start the inference server (auto-detects MPS)
  python api_server_mac.py --port 8081
  
  # In another terminal, start the MCP server
  python mcp_server.py
  ```
  
  ### Memory Budget
  | Component | Memory |
  |-----------|--------|
  | macOS + system | ~3.5GB |
  | Hunyuan3D-2mini (peak) | ~5GB |
  | Blender | ~1-2GB |
  | **Total** | **~10GB** |
  
  ### Default Settings (optimized for 16GB)
  - Model: `tencent/Hunyuan3D-2mini` (0.6B params)
  - Octree resolution: 128 (use 256 for higher quality)
  - Inference steps: 5 (turbo mode)
  - Output: White mesh GLB (no texture)
  ```

- [x] Add an **MCP Server** section documenting the 3 available tools:
  - `generate_from_image` — image path + params → job_id
  - `get_mesh_status` — job_id → status + progress + glb_path
  - `simplify_for_zepeto` — glb_path + max_faces → simplified glb_path

  Include a **Usage Pattern** subsection showing the required call sequence. The polling step is non-obvious and must be documented explicitly:
  ```
  ### Usage Pattern
  Generation is asynchronous — you must poll for completion:
  1. job = generate_from_image('/path/to/image.png')  # returns immediately with job_id
  2. Loop: status = get_mesh_status(job.job_id)       # repeat every 5-15 seconds
  3. When status.status == 'completed': glb_path is available
  4. simplified = simplify_for_zepeto(status.glb_path)  # optional, for Zepeto poly budget
  5. Import simplified.simplified_glb_path into Blender
  ```

- [x] Add a **Zepeto Workflow** section explaining:
  1. Generate mesh from reference image (automated)
  2. Simplify for Zepeto poly budget (automated, 8000 faces default)
  3. Import to Blender for retopology (manual)
  4. Export FBX/GLB for Zepeto Studio (manual)

- [x] Add a **Troubleshooting** section covering:
  - OOM on second generation → restart server, or set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`
  - Degenerate mesh output → try float32 with `--dtype float32`, reduce octree_resolution
  - Server not responding → check if port 8081 is in use

## Verification

- [x] Run `python -m py_compile api_server_mac.py` — exit code 0 (sanity check that referenced file exists)
- [ ] Verify README.md contains 'Mac 16GB Setup' section: `grep 'Mac 16GB Setup' README.md`
- [ ] Verify README.md contains 'MCP Server' section: `grep 'MCP Server' README.md`
