# Hunyuan3D-2 Mac 16GB MCP Server

Run Hunyuan3D-2mini shape generation on a 16GB Apple Silicon Mac using Metal/MPS acceleration. Expose the pipeline as an MCP server that Claude Code can orchestrate, with an HTTP backend that the existing Blender addon connects to. Output untextured GLB meshes suitable as starting points for Zepeto avatar accessories and props.

Previous attempts crashed exceeding 24GB memory because all pipeline stages (Text2Image + ShapeGen + TexGen) were loaded into GPU memory simultaneously. This feature solves that by: (1) using the mini model (0.6B params, ~5GB VRAM), (2) sequential model loading with explicit memory management, (3) skipping TexGen entirely, (4) taking image input directly instead of running local Text2Image.

## Advantages

| Advantage | Description |
|-----------|-------------|
| Fits in 16GB | Mini model + sequential loading peaks at ~5-7GB MPS, leaving headroom for OS + Blender |
| MCP orchestration | Claude Code can orchestrate text→image→3D→Blender workflows via MCP tools |
| Existing infra | 80% of infrastructure exists: HTTP server, Blender addon, MPS detection in gradio_app, custom rasterizer compiled for arm64 |
| Zepeto-ready | Post-processing pipeline (FloaterRemover + DegenerateFaceRemover + FaceReducer) already exists |
| Offline capable | No cloud dependency for core shape generation |

## Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| MPS numerical instability at fp16 | Degenerate meshes with holes/inverted normals | Mixed precision: fp16 weights + float32 LayerNorms; fall back to full float32 if needed |
| MPS memory fragmentation on repeated generations | OOM on 2nd+ generation despite free memory | Aggressive gc.collect() + torch.mps.empty_cache(); subprocess isolation as fallback |
| enable_flashvdm double-VAE-load | Brief 2x VAE memory spike → crash | Patch to del old VAE before loading turbo VAE |
| Mini model quality insufficient for complex shapes | Low-detail meshes | Allow octree_resolution=256 as quality tier; consider quanto int8 on full model as future option |
| FlashVDM top-k attention on MPS | Silent fallback to CPU (slow) or crash | Start with standard VAE, validate FlashVDM separately |

## Definition of Done

- [ ] `python -c "from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print('OK')"` succeeds on Mac
- [ ] Shape generation produces valid GLB from image input on MPS device with peak memory < 10GB
- [ ] `python api_server.py --device mps` starts without error and serves `/generate` endpoint
- [ ] MCP server starts and exposes `generate_from_image`, `get_mesh_status`, `simplify_for_zepeto` tools
- [ ] Blender addon connects to HTTP server and imports generated GLB into viewport
- [ ] Second consecutive generation completes without OOM (memory cleanup validated)
- [ ] Generated mesh has vertex_count > 100 and nonzero bounding box volume (mesh validation)
- [ ] All modified files pass `python -m py_compile <file>` syntax check

## Out of Scope

- Texture generation (TexGen) — Zepeto has its own material system; TexGen requires 21GB+
- Local Text2Image model — use image input or external API; HunyuanDiT is 6GB and Chinese-optimized
- Full Hunyuan3D-2 model (2.6B params) — requires 12-15GB, no headroom on 16GB
- Hunyuan3D-2.1 support — 3.3B params, even larger; mini variant not confirmed
- CoreML/MLX conversion — weeks of work, wrong abstraction for dynamic shapes
- Zepeto avatar body replacement — Zepeto only accepts predefined body slots; this generates accessories/props
- torch.compile optimization — experimental/broken on MPS

## Dependencies

- PyTorch >= 2.2 with MPS backend
- Hunyuan3D-2mini model weights from HuggingFace (`tencent/Hunyuan3D-2mini`)
- Existing Blender addon (`blender_addon.py`) — used as-is for HTTP client
- BlenderMCP pattern for MCP server architecture
