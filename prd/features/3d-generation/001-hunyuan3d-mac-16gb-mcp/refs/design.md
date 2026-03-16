# Design Exploration Summary

This document summarizes the multi-persona brainstorm session that informed this PRD.

Full brainstorm artifacts: `.cue/brainstorming/run-hunyuan3d-2-on-mac-with-only-16gb-ram-using-metal-accele/`

## Key Design Decisions from Brainstorm

1. **Use Hunyuan3D-2mini (0.6B params)** — All 3 participants agreed. Full model (2.6B) doesn't fit.
2. **Sequential model loading** — Mandatory. Load conditioner→free→DiT→free→VAE→free.
3. **Skip TexGen** — Zepeto has own shaders; TexGen broken on MPS; saves 4-6GB.
4. **Skip local T2I** — Take image input directly. HunyuanDiT is 6GB and Chinese-optimized.
5. **MCP as thin HTTP wrapper** — MCP for Claude Code orchestration, HTTP for Blender transport.
6. **fp16 + float32 LayerNorms** — Mixed precision: minimal overhead, prevents NaN.
7. **Patch enable_flashvdm** — Del old VAE before loading turbo VAE.
8. **octree_resolution=128** — Adequate for Zepeto, memory-safe.

## Research Validation

- Hunyuan3D-2-Mac fork confirms shape gen works on MPS
- Hunyuan3D-2GP proves 4-6GB VRAM operation viable
- quanto int8 confirmed working on MPS (deferred — mini fits without it)
- BlenderMCP provides established MCP integration pattern
- PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 is standard for MPS ML workloads

Full research: `.cue/brainstorming/run-hunyuan3d-2-on-mac-with-only-16gb-ram-using-metal-accele/resources/research-findings.md`