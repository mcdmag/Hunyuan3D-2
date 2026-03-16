# Feature Summary: Hunyuan3D-2 Mac 16GB MCP Server

## Overview

This feature enables running Hunyuan3D-2 3D shape generation on a 16GB Apple Silicon Mac using Metal/MPS acceleration, solving the previous 24GB+ memory crash. It uses the mini model (0.6B params) with sequential model loading to keep peak GPU memory at ~5-7GB. An MCP server allows Claude Code to orchestrate the full image-to-3D-mesh workflow, while an HTTP backend serves the existing Blender addon.

## What Was Built

### New Files
- **`hy3dgen/utils_device.py`** — Device resolver (`get_device()`, `empty_cache()`, `free_model()`, `get_generator()`, `configure_mps_env()`, `get_memory_info()`, `check_memory_budget()`) — centralized MPS/CUDA/CPU compatibility layer
- **`api_server_mac.py`** — Mac-optimized HTTP inference server with sequential loading, memory-safe defaults (octree_res=128, steps=5), progress tracking, mesh validation, and MPS memory diagnostics
- **`mcp_server.py`** — FastMCP server with 3 tools: `generate_from_image`, `get_mesh_status`, `simplify_for_zepeto`
- **`requirements_mcp.txt`** — MCP server dependencies (mcp, httpx, trimesh)
- **`.env.example`** — Documented environment variables for Mac setup
- **`tests/test_mac_pipeline.py`** — 5 integration tests covering device resolver, lazy loading, shape generation, mesh simplification, and OOM regression

### Modified Files
- **`hy3dgen/shapegen/pipelines.py`** — Added `lazy` loading, `enable_sequential_inference()`, `_patch_layernorms_for_mps()`, 3-stage sequential `__call__`, fixed `enable_flashvdm` double-VAE-load, replaced all `device='cuda'` defaults
- **`api_server.py`** — Replaced cuda hardcoding with device resolver (backwards-compatible)
- **`hy3dgen/text2image.py`** — Replaced cuda default with device resolver
- **`requirements.txt`** — Added `psutil`
- **`README.md`** — Added Mac 16GB Setup, MCP Server, Zepeto Workflow, and Troubleshooting sections

## Architecture

```mermaid
flowchart TD
    subgraph "Claude Code"
        CC[Claude Code Agent]
    end

    subgraph "MCP Server (mcp_server.py)"
        T1[generate_from_image]
        T2[get_mesh_status]
        T3[simplify_for_zepeto]
    end

    subgraph "HTTP Server (api_server_mac.py :8081)"
        SEND[POST /send]
        STATUS[GET /status/uid]
        MW[ModelWorker]
    end

    subgraph "Sequential Pipeline"
        S1[Stage 1: Conditioner to MPS → encode → free]
        S2[Stage 2: DiT to MPS → denoise → free]
        S3[Stage 3: VAE to MPS → decode → free]
        S4[Marching Cubes on CPU]
        S5[Mesh Validation]
    end

    subgraph "Blender"
        BA[Blender Addon]
        VP[3D Viewport]
    end

    CC -->|MCP stdio| T1 & T2 & T3
    T1 -->|HTTP POST| SEND
    T2 -->|HTTP GET| STATUS
    T3 -->|local import| POST[FloaterRemover → FaceReducer]

    SEND --> MW
    MW --> S1 --> S2 --> S3 --> S4 --> S5
    S5 -->|GLB on disk| STATUS
    STATUS -->|glb_path| T2

    BA -->|HTTP| SEND & STATUS
    STATUS -->|GLB file| BA
    BA --> VP
```

## Key Decisions

| Decision | Rationale |
|----------|-----------|
| **Hunyuan3D-2mini** (0.6B) over full model (2.6B) | Full model needs 12-15GB fp16, leaving no headroom. Mini needs ~5GB. |
| **Sequential loading** (conditioner→free→DiT→free→VAE→free) | All 3 components loaded simultaneously = 24GB+ crash. Sequential peaks at ~5GB. |
| **fp16 weights + float32 LayerNorms** | Pure fp16 risks NaN accumulation on MPS. Pure float32 doubles memory. Mixed adds only ~200MB. |
| **Skip TexGen** (white mesh output) | TexGen is broken on MPS (delight module produces black output). Zepeto has its own shaders. |
| **MCP as thin HTTP wrapper** | MCP can't transport 5-20MB GLB binary efficiently. Tools pass file paths instead. |
| **FastMCP** (not low-level Server class) | Server class has no `.tool()` decorator. FastMCP provides the ergonomic API. |
| **Patch enable_flashvdm** (del old VAE before loading turbo) | Old code briefly held 2 VAEs in memory simultaneously — the #1 crash point on 16GB. |
| **octree_resolution=128** default | Zepeto accessories need ≤8K-15K triangles. Resolution 128 is adequate and memory-safe. |

## How to Use

### Start the servers
```bash
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
python api_server_mac.py --port 8081    # Terminal 1: inference server
python mcp_server.py                     # Terminal 2: MCP server (for Claude Code)
```

### From Claude Code (via MCP)
1. `generate_from_image(image_path="/path/to/ref.png")` → returns `job_id`
2. Poll `get_mesh_status(job_id)` until `status == "completed"` → returns `glb_path`
3. `simplify_for_zepeto(glb_path, max_faces=8000)` → returns simplified GLB path

### From Blender addon
1. Set API URL to `http://localhost:8081`
2. Select reference image → click Generate
3. Mesh appears in viewport

## Testing

```bash
# Run all tests (requires model weights from HuggingFace)
python tests/test_mac_pipeline.py

# Tests included:
# 1. test_device_resolver — validates get_device/empty_cache/get_generator
# 2. test_pipeline_lazy_load — verifies models stay on CPU in lazy mode
# 3. test_shape_generation — end-to-end image→mesh with validation
# 4. test_simplify_for_zepeto — FaceReducer to target poly count
# 5. test_second_generation_no_oom — memory leak regression check
```

**Note:** Tests 2, 3, and 5 require `tencent/Hunyuan3D-2mini` model weights (~3-4GB). Download first:
```python
from huggingface_hub import snapshot_download
snapshot_download("tencent/Hunyuan3D-2mini")
```
