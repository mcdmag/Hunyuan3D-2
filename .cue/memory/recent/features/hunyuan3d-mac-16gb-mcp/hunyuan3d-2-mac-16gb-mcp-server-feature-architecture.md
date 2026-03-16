---
date: 2026-03-16T19:45:16.256Z
title: "Hunyuan3D-2 Mac 16GB MCP Server feature architecture"
topic: "recent/features/hunyuan3d-mac-16gb-mcp"
triggered_by: "User requested brainstorm + research + PRD for running Hunyuan3D on 16GB Mac"
task: "PRD creation for Hunyuan3D Mac 16GB MCP"
context: ""
---
# Hunyuan3D-2 Mac 16GB MCP Server

## Key Architecture Decisions
- Hunyuan3D-2mini (0.6B, ~5GB) not full model (2.6B, 12-15GB)
- Sequential loading: conditioner→free→DiT→free→VAE→free (peak ~5-7GB)
- Skip TexGen (broken on MPS, Zepeto has own shaders) and local T2I
- MCP as thin HTTP wrapper using FastMCP class (NOT Server class)
- fp16 weights + float32 LayerNorms for MPS numerical stability
- octree_resolution=128, PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
- 3 MCP tools: generate_from_image, get_mesh_status, simplify_for_zepeto

## Critical Bugs to Fix
- enable_flashvdm double-VAE-load in pipelines.py (del old VAE before loading turbo)
- All device='cuda' hardcoding across codebase → device resolver
- torch.cuda.empty_cache() → device-aware cache clearing
- torch.Generator('mps') limited support → use CPU generator

## Key Files
- hy3dgen/shapegen/pipelines.py — main pipeline
- api_server.py → api_server_mac.py (new)
- mcp_server.py (new)
- hy3dgen/utils_device.py (new)
- hy3dgen/shapegen/postprocessors.py — FloaterRemover, FaceReducer

## PRD: prd/features/3d-generation/001-hunyuan3d-mac-16gb-mcp/ (8 tasks, reviewed 2x)