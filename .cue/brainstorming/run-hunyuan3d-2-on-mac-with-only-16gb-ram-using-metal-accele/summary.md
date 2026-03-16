# Brainstorm Summary: Hunyuan3D-2 on Mac 16GB with Metal

## User Ask
Run Hunyuan3D-2 on a 16GB Mac (Apple Silicon) using Metal/MPS acceleration with the rasterizer pipeline. Create an MCP server that Blender can call to generate GLB 3D models from text prompts, for use in Zepeto avatar/accessory creation. Previous attempts crashed exceeding 24GB memory.

## Verdict
**Feasible for shape-only generation using Hunyuan3D-2mini with sequential model loading.** Peak MPS memory usage ~4.5-7GB, well within 16GB unified memory. Skip local Text2Image (use image input or Flux.1-schnell), skip TexGen (white mesh is the correct output for Zepeto). MCP server wraps existing HTTP API as thin tool layer.

---

## Key Decisions

### Decision: Use Hunyuan3D-2mini, not the full model
**Why:** Full model DiT is ~8-9GB fp16, leaving almost no headroom after OS+Python overhead. Mini DiT is ~4.5GB fp16, giving 7GB headroom. Mini already has a turbo VAE variant for faster inference.
| Pros | Cons |
|------|------|
| Fits comfortably in 16GB | Lower quality than full model |
| Faster inference (fewer params) | May need to revisit if mesh quality is insufficient |
| Turbo VAE available | — |
| Already default in api_server.py | — |

### Decision: Sequential model loading with explicit memory management
**Why:** The crash is caused by all pipeline components (conditioner + DiT + VAE) loading to GPU simultaneously. Sequential loading (load one → run → free → load next) keeps peak at ~4.5GB instead of 12-15GB.
| Pros | Cons |
|------|------|
| Eliminates the 24GB crash | Adds 10-20s model loading overhead |
| Simple to implement (no quantization needed) | Requires patching pipeline __init__ |
| No quality loss | Risk of MPS memory fragmentation between loads |

### Decision: fp16 weights with float32 LayerNorms (mixed precision)
**Why:** Full fp16 on MPS risks numerical instability in softmax/layernorm over 20+ denoising steps → degenerate meshes. Full float32 doubles memory. Mixed precision adds only ~200-300MB overhead while eliminating the primary NaN source.
| Pros | Cons |
|------|------|
| Minimal memory overhead vs full fp16 | Slightly more complex initialization |
| Eliminates NaN risk in norms/softmax | Not battle-tested for this specific model |
| SDPA on MPS already uses fp32 accumulation | May need to fall back to full fp32 if issues persist |

### Decision: Skip Text2Image locally, use image input as default
**Why:** HunyuanDiT is ~6GB fp16, designed for Chinese prompts, and the primary use case (Zepeto accessories) almost always has a reference image. Saves 6GB and removes the largest unnecessary component.
| Pros | Cons |
|------|------|
| Saves ~6GB memory | No fully offline text-to-3D |
| Eliminates pipeline stage | Users without images need alternative |
| Image input gives better 3D results | — |
| Flux.1-schnell available as opt-in T2I (~4GB) | Flux adds complexity if enabled |

### Decision: Skip TexGen entirely (white mesh output)
**Why:** Zepeto has its own material/shader system — external UV textures are not directly compatible. TexGen adds ~4-6GB. White mesh is the correct deliverable for Zepeto accessory workflow.
| Pros | Cons |
|------|------|
| Saves 4-6GB memory | No colored mesh output |
| Correct output for Zepeto pipeline | Users may expect textured results |
| Simpler architecture | — |

### Decision: MCP as thin HTTP wrapper, keep existing HTTP transport
**Why:** MCP responses are JSON text, unsuitable for 5-20MB GLB binary transport. Existing Blender addon already uses HTTP correctly. MCP serves as Claude Code orchestration layer only.
| Pros | Cons |
|------|------|
| Leverages existing HTTP infrastructure | Two protocols to maintain |
| No binary-in-JSON overhead | MCP layer is an addition, not replacement |
| Claude Code can orchestrate workflows | — |
| Blender addon unchanged | — |

### Decision: Patch enable_flashvdm double-VAE-load
**Why:** The enable_flashvdm method loads a new turbo VAE while the old VAE is still in MPS memory. Briefly holds both (~3-5GB combined), which is the single most likely crash point on 16GB. Fix is 4 lines: del old VAE before loading turbo.
| Pros | Cons |
|------|------|
| Eliminates most likely crash point | Small code change in upstream lib |
| Enables turbo VAE (faster inference) | — |
| 4 lines of code | — |

### Decision: octree_resolution=128 default, 256 optional
**Why:** Zepeto accessories need 8,000-15,000 triangles max. Resolution 128 produces ~17K triangles (post-decimation to 8K), adequate quality. Resolution 256 produces 130K+ (overkill). Resolution 384 risks OOM from 57M voxel grid.
| Pros | Cons |
|------|------|
| Memory-safe (~4GB peak during decode) | Lower detail than 256/384 |
| Adequate for Zepeto poly budget | May need 256 for complex shapes |
| Fast decode (~20-40s vs 120s) | — |

---

## Key Insights (ranked by consensus)

1. **Infrastructure is ~80% ready** — gradio_app.py already detects MPS, scheduler handles MPS float64→float32, api_server.py defaults to mini+FlashVDM, blender addon already handles async HTTP. Main gaps: cuda hardcoding, simultaneous model loading, VAE double-load. (All 3 participants agree)

2. **The crash root cause is simultaneous model residency** — not individual model size. Mini model alone fits easily; the crash happens because all stages are loaded into GPU at init time. (All 3 participants agree)

3. **Zepeto scope should be accessories/props, not avatar body replacement** — Zepeto Avatar Studio only accepts predefined body slots. Raw marching cubes meshes aren't riggable without retopology. The real value is generating reference meshes for Zepeto marketplace items. (Creative Specialist, confirmed by all)

4. **enable_flashvdm is the highest-risk code path** — Double-loading VAE can briefly use 3-5GB extra, pushing 16GB over the edge. (Systems Architect found, AI Engineer confirmed fix)

5. **MPS memory fragmentation is the hidden risk** — Unlike CUDA's caching allocator, MPS can fragment after model load/unload cycles. May cause OOM on the *second* generation despite having nominally free memory. (AI Engineer flagged, Systems Architect confirmed)

## Recommendations (Actionable)

1. **Fix enable_flashvdm first** — 4 lines, highest risk/reward ratio
2. **Replace all device='cuda' with device-agnostic resolver** — audit entire codebase
3. **Implement sequential loading in api_server.py** — conditioner→free→DiT→free→VAE→free
4. **Add 4 MCP tools** — generate_from_image, get_mesh_status, simplify_for_zepeto, import_to_blender
5. **Add progress callbacks** — wire pipeline callback to /status endpoint with phase+step+percentage
6. **Set defaults** — octree_resolution=128, num_inference_steps=5 (turbo), dual_guidance=False
7. **Add mesh validation** — check vertex_count > 100 and bounding_box has nonzero volume before returning GLB
8. **Add memory assertions** — log torch.mps.current_allocated_memory() after each stage free, assert below threshold

## Dissenting Views

- **Systems Architect**: Estimates 3-4 developer days (not 1-2) including debugging and MPS numerical issues. Recommends budgeting for MPS-specific debugging time.
- **AI Engineer**: quanto int8 quantization could enable running the FULL (non-mini) model on 16GB if mesh quality from mini proves insufficient. Deferred to "revisit later."
- **Systems Architect**: Subprocess-per-request architecture (Option D) may be needed if MPS fragmentation proves unmanageable. Start with single-process, add subprocess fallback.

## Confidence Assessment

**Medium-High confidence** that shape-only generation with mini model works on 16GB.
- Strong: Memory math works with sequential loading (~4.5GB peak for DiT stage)
- Strong: Most infrastructure already exists (HTTP server, Blender addon, MPS detection)
- Moderate risk: MPS numerical stability for fp16 diffusion (mitigated by float32 norms)
- Moderate risk: MPS memory fragmentation on repeated generations
- Low risk: Custom rasterizer already compiled for macOS arm64
- Unknown: Actual mesh quality from mini model at octree_resolution=128 — needs empirical testing
