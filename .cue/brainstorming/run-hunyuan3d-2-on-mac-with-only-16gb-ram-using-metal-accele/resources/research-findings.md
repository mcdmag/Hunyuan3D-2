---
title: "Exhaustive Research: Hunyuan3D-2 on Mac 16GB with Metal"
fetched_at: "2026-03-17"
source_type: "synthesis"
---

# Research Findings: Running Hunyuan3D-2 on Mac 16GB with Metal/MPS

## 1. Executive Summary

Research confirms that running Hunyuan3D-2 shape generation on a 16GB Mac is **feasible using Hunyuan3D-2mini (0.6B params, ~5GB VRAM)** with sequential model loading and MPS backend. A community Mac fork exists (Hunyuan3D-2-Mac) and a GPU-poor version (Hunyuan3D-2GP) demonstrates 4-6GB VRAM operation via MMGP offloading. Full texture generation is NOT feasible on 16GB. An established BlenderMCP project provides the MCP integration pattern. Quanto int8 quantization is confirmed working on MPS for Apple Silicon.

## 2. Landscape Overview

### Existing Implementations

| Project | Approach | Min VRAM | Mac Support | Status |
|---------|----------|----------|-------------|--------|
| [Hunyuan3D-2-Mac](https://github.com/Maxim-Lanskoy/Hunyuan3D-2-Mac) | MPS backend port | 11.5GB (full) | Yes | Partial — shape works, texture limited |
| [Hunyuan3D-2GP](https://github.com/deepbeepmeep/Hunyuan3D-2GP) | MMGP offloading | 4-6GB | No (CUDA only) | Active, Windows/Linux |
| [Hunyuan3D-2-WinPortable](https://github.com/YanWenKun/Hunyuan3D-2-WinPortable) | Profile-based mem mgmt | 4-6GB | No | Active, Windows |
| [ComfyUI-Hunyuan3DWrapper](https://github.com/kijai/ComfyUI-Hunyuan3DWrapper) | ComfyUI nodes | Variable | Partial | Active, community |
| Official Hunyuan3D-2.1 | Standard pipeline | 10GB shape / 29GB full | No MPS | Latest version |
| [BlenderMCP](https://github.com/ahujasid/blender-mcp) | TCP socket MCP server | N/A | Yes | Active, established |

### Model Variants

| Model | Params | VRAM (fp16) | Notes |
|-------|--------|-------------|-------|
| Hunyuan3D-DiT-v2-0 | 2.6B | ~12-15GB | Full model, too large for 16GB |
| Hunyuan3D-DiT-v2-0-Fast | 2.6B | ~12-15GB | Distilled, still too large |
| **Hunyuan3D-DiT-v2-mini** | **0.6B** | **~5GB** | Target model for 16GB Mac |
| Hunyuan3D-DiT-v2-mini-turbo | 0.6B | ~5GB | Turbo variant (fewer steps) |
| Hunyuan3D-VAE-v2-mini-turbo | — | ~1-2GB | FlashVDM turbo VAE |
| Hunyuan3D-2.1 DiT | 3.3B | ~10GB | Latest, even larger |

## 3. Detailed Analysis

### A. MPS/Metal Backend Support

**What Works:**
- Shape generation on MPS backend (confirmed by Hunyuan3D-2-Mac fork and HF discussion)
- Custom rasterizer compiled for macOS arm64 (already in codebase)
- Marching cubes surface extraction (CPU-based via scikit-image, no GPU needed)
- `torch.float16` on MPS (since PyTorch 2.0)
- `scaled_dot_product_attention` on MPS
- `gradio_app.py` already detects MPS and forces `mc_algo='mc'`
- Scheduler already has MPS float64→float32 fallback

**What Doesn't Work:**
- Texture generation delight module produces black output on MPS ([HF discussion](https://huggingface.co/tencent/Hunyuan3D-2/discussions/22))
- TexGen limited to ≤4 sampling steps on MPS, higher steps produce washed-out results
- `torch.compile` experimental/broken on MPS
- `bfloat16` NOT supported on Apple Silicon (only fp16 and fp32)
- `bitsandbytes`, `GPTQ`, `AWQ` — all require CUDA, dead end on Mac
- `accelerate.cpu_offload_with_hook` — CUDA-only
- `torch.Generator('mps')` has limited seed support in older PyTorch

**Key Environment Variable:**
```
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0  # Disable MPS memory allocation limit
```
Source: [PyTorch MPS docs](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)

**Confidence: High** — Multiple independent sources confirm shape gen works on MPS. Texture gen is broken.

### B. Memory Optimization Techniques

**MMGP (Memory Management for Generative Pipelines):**
Used by Hunyuan3D-2GP, achieves 4-6GB VRAM via:
- Tensor offloading: inactive tensors moved from VRAM to system RAM
- Profile-based configuration (5 tiers from 4GB to 24GB+)
- Sequential processing of pipeline stages
- Dynamic memory reallocation

However, MMGP is CUDA-only. The offloading principles apply to MPS but the library itself won't work.

**Manual Sequential Loading Pattern (MPS-compatible):**
```python
# Load one model at a time, free before next
conditioner.to('mps') → encode → conditioner.to('cpu') → del → gc.collect() → torch.mps.empty_cache()
model.to('mps') → denoise → model.to('cpu') → del → gc.collect() → torch.mps.empty_cache()
vae.to('mps') → decode → vae.to('cpu') → del → gc.collect() → torch.mps.empty_cache()
```

**Confidence: High** — MMGP proves the memory budget works; manual implementation is straightforward.

### C. Quanto Quantization on Apple Silicon

**Status: Works on MPS for int8 weights**

From [HuggingFace blog](https://huggingface.co/blog/quanto-introduction):
- Quanto is device agnostic — works on CPU/GPU/MPS
- Supports int8, int4, int2 weight quantization
- float8 NOT supported on MPS (raises error)
- int8 provides ~50% memory reduction with minimal quality loss for diffusion models

**Expected memory with quanto int8 on mini DiT:**
- Mini DiT fp16: ~4.5GB → int8: ~2.2GB
- Full DiT fp16: ~8.5GB → int8: ~4.2GB (would make full model viable on 16GB)

**Confidence: Medium** — Quanto confirmed working on MPS, but not tested specifically with Hunyuan3D's DiT architecture.

### D. Flux.1 Schnell for Text-to-Image on Mac

From [GitHub issues](https://github.com/black-forest-labs/flux/issues/80) and [community guides](https://www.secondstate.io/articles/flux1/):
- Flux.1-schnell is a 4-step model, fastest Flux variant
- fp16 on MPS: ~12GB, tight on 16GB
- GGUF quantized: under 14.7GB with some swap
- Generation time: 30-50 seconds on Mac
- Requires `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`
- **NOT recommended for 16GB alongside Hunyuan3D** — must be fully unloaded first

Better alternatives for 16GB:
- Use external API (fal.ai Flux endpoint ~$0.003/image)
- Skip T2I entirely, use image input directly

**Confidence: Medium** — Works on Mac but tight at 16GB. Sequential loading mandatory.

### E. BlenderMCP Architecture

From [ahujasid/blender-mcp](https://github.com/ahujasid/blender-mcp):
- TCP socket connection (localhost:9876), JSON-based protocol
- Two-part: Blender addon (socket server) + MCP server (translates Claude requests)
- Tools: object creation, material control, scene inspection, Python code execution
- Supports Hyper3D Rodin for 3D generation
- Python 3.10+, Blender 3.0+, uv package manager

**Key insight:** BlenderMCP already has an established pattern for Claude↔Blender integration. Our MCP server follows the same architecture — thin MCP tools that orchestrate between Claude and the inference HTTP server.

**Confidence: High** — Established project, well-documented, active community.

### F. Zepeto Technical Requirements

From [Zepeto Studio Guide](https://docs.zepeto.me/studio-guide/):
- File formats: .obj or .fbx
- Strict polygon count limits per item category (exact numbers behind auth/dynamic docs)
- UV unwrapping required for texture mapping
- Bone rigging required for character movement
- Transform: 90° X rotation, 0.01 scale (Blender→Maya orientation conversion)
- Software: Maya, 3DS Max, Blender supported

**Zepeto marketplace items**: hats, bags, shoes, held props — accessories are the primary economy. Raw Hunyuan3D meshes need retopology before submission.

**Confidence: Low** — Exact polygon limits not found in accessible docs. Community sources suggest 8K-15K triangles per item.

## 4. Comparison Matrix

| Approach | Memory Peak | Quality | Speed | Complexity | Mac MPS |
|----------|------------|---------|-------|------------|---------|
| Full model + all stages | 24GB+ | Best | Fast | Low | No |
| Full model + sequential | 12-15GB | Best | Slow (loading) | Medium | Risky |
| **Mini model + sequential** | **5-7GB** | **Good** | **Medium** | **Medium** | **Yes** |
| Mini + quanto int8 | 3-4GB | Good- | Medium | High | Yes |
| Mini + subprocess isolation | 5-7GB | Good | Slowest (startup) | High | Yes |
| Cloud offload (Replicate) | 0GB local | Best | Variable | Low | N/A |

## 5. Recommendation

**Primary approach: Hunyuan3D-2mini with sequential loading on MPS**

Confidence: **Medium-High** (3 concordant sources: Hunyuan3D-2-Mac fork, Hunyuan3D-2GP memory profiles, official mini model VRAM specs)

Evidence basis:
1. Mini model confirmed at 5GB VRAM (official HuggingFace model card)
2. MMGP proves 4-6GB VRAM operation viable (Hunyuan3D-2GP, active project)
3. MPS shape generation confirmed working (HF discussion, community fork)
4. Custom rasterizer already built for macOS arm64 (in codebase)

**Implementation priority:**
1. Patch device handling (cuda→mps)
2. Fix enable_flashvdm double-VAE-load
3. Implement sequential loading
4. Add MCP tool layer (following BlenderMCP pattern)
5. Set memory-safe defaults (octree_res=128, steps=5, dual_guidance=False)

## 6. Resources

- [Hunyuan3D-2-Mac Fork](https://github.com/Maxim-Lanskoy/Hunyuan3D-2-Mac) — Community MPS port
- [Hunyuan3D-2GP](https://github.com/deepbeepmeep/Hunyuan3D-2GP) — GPU Poor version with MMGP
- [BlenderMCP](https://github.com/ahujasid/blender-mcp) — Established Blender MCP integration
- [PyTorch MPS Docs](https://docs.pytorch.org/docs/stable/notes/mps.html) — Official MPS backend docs
- [PyTorch MPS Env Vars](https://docs.pytorch.org/docs/stable/mps_environment_variables.html) — Memory management variables
- [Quanto Introduction](https://huggingface.co/blog/quanto-introduction) — Quantization for Apple Silicon
- [HF Discussion: Apple Metal Support](https://huggingface.co/tencent/Hunyuan3D-2/discussions/22)
- [Zepeto Studio Guide](https://docs.zepeto.me/studio-guide/)

## 7. Research Gaps

1. **Exact Zepeto polygon limits** — behind authenticated/dynamic documentation, community estimates suggest 8K-15K triangles
2. **Mini model mesh quality at octree_resolution=128** — no benchmarks found, needs empirical testing
3. **MPS memory fragmentation on repeated generations** — theoretical risk confirmed by PyTorch issues, no Hunyuan3D-specific data
4. **Quanto int8 quality impact on 3D latents** — works for 2D diffusion models, untested on 3D shape latents
5. **Hunyuan3D-2.1 compatibility** — newer 3.3B model exists but even larger; mini variant for 2.1 not confirmed
6. **FlashVDM turbo VAE behavior on MPS** — top-k attention patterns may trigger MPS fallbacks
