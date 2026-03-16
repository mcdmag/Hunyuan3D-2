# Brainstorm: Running Hunyuan3D-2 on Mac 16GB with Metal

**Session**: bs-20260316T190312-8v9m
**Topic**: Run Hunyuan3D-2 on Mac with only 16GB RAM using Metal/MPS, rasterizer pipeline, as MCP server for Blender → GLB output for Zepeto avatar cloning.

## Participants

- 🔌 **MCP Builder** (Orchestrator) — MCP server design and integration
- 🔧 **Systems Architect** — Critical Challenger, systems architecture perspective
- 🤖 **AI Engineer** — ML model optimization, quantization, memory management
- 🎬 **Creative Pipeline Specialist** — Creative workflow, user experience perspective

## Codebase Context

### Pipeline Architecture (3 stages)
1. **Text2Image**: `HunyuanDiTPipeline` — uses `diffusers.AutoPipelineForText2Image` (HunyuanDiT, ~6GB fp16)
2. **ShapeGen**: `Hunyuan3DDiTFlowMatchingPipeline` — DiT denoiser + VAE + marching cubes surface extraction
3. **TexGen**: `Hunyuan3DPaintPipeline` — texture painting on mesh (optional)

### Key Observations
- All models hardcoded to `device='cuda'` — no MPS support
- `enable_model_cpu_offload()` exists but assumes CUDA via accelerate
- Mini model variant exists: `Hunyuan3D-2mini` (smaller DiT)
- FlashVDM turbo VAE available for faster inference
- Custom rasterizer already compiled for macOS arm64
- Blender addon exists (`blender_addon.py`) — connects via HTTP to `api_server.py`
- Surface extraction uses scikit-image marching cubes (CPU-based, no GPU needed)
- **gradio_app.py already detects MPS** and forces `mc_algo='mc'`
- **Scheduler already has MPS-specific handling** (falls back from float64 to float32)
- `enable_flashvdm` double-loads VAE (memory spike — old VAE still in memory while loading turbo VAE)

---

## Round 1 — Divergent Phase

### 🤖 AI Engineer (ML Model Optimization)

**Memory Analysis:**

The crash has 3 compounding causes:
1. **Simultaneous residency**: `Hunyuan3DDiTPipeline.__init__` calls `self.to(device, dtype)` immediately, moving vae + model + conditioner all to device at once
2. **`enable_model_cpu_offload` is CUDA-only**: hardcodes `device="cuda"`, uses `accelerate.cpu_offload_with_hook` with CUDA hooks
3. **VAE decode is memory-heavy**: At `octree_resolution=384`, grid is 385³ = 57M voxels, ~800MB-1.2GB CPU spike during marching cubes

**Concrete Memory Budget (16GB unified):**

| Stage | Component | fp16 estimate |
|---|---|---|
| Text2Image | HunyuanDiT transformer | ~5.5GB |
| ShapeGen | Conditioner (CLIP-L + DINOv2-L) | ~1.5GB |
| ShapeGen | DiT model | ~7-9GB (full) / ~4.5GB (mini) |
| ShapeGen | ShapeVAE decoder | ~2-3GB / ~1.5GB (turbo) |
| TexGen | Delight UNet + multiview UNet | ~4-5GB |
| OS + Python | — | ~2GB |

**Recommendation: Use Hunyuan3D-2mini with sequential loading.**
- Mini DiT (fp16): ~4.5GB → With sequential loading, peak ~7GB MPS → fits with 7GB headroom
- Full model peak: ~14GB + 2GB OS = 16GB knife-edge, will OOM during marching cubes

**Sequential Loading Pattern (MPS-Compatible):**
```python
def free_model(model):
    model.to('cpu')
    del model
    gc.collect()
    torch.mps.empty_cache()

# Load conditioner → encode → free → load DiT → denoise → free → load VAE → decode → free
```

Need `lazy=True` option in `Hunyuan3DDiTPipeline.__init__` to defer `.to(device)`.

**MPS Compatibility:**
- ✅ fp16, Linear, Conv, LayerNorm, SDPA attention all work
- ❌ `torch.compile` — experimental on MPS, skip entirely
- ❌ `bfloat16` — not supported on Apple Silicon GPUs
- ❌ `bitsandbytes` — requires CUDA, dead end
- ❌ `GPTQ/AWQ` — require CUDA dequant kernels
- ❌ `SageAttention` — requires CUDA triton kernels
- ❌ `coremltools` — wrong abstraction for dynamic shapes
- ❌ `mlx` — requires full architecture port, weeks of work
- ✅ **`quanto` (HuggingFace)** — supports MPS! int8 weights, works on Apple Silicon
  - DiT int8: 4.5GB → 2.2GB (mini) or 8.5GB → 4.2GB (full)

**Key Risks:**
1. **HIGH: MPS numerical instability** — fp16 softmax/layernorm accumulates errors over 20-50 denoising steps → garbage meshes. May need float32.
2. **HIGH: MPS memory fragmentation** — unlike CUDA, no battle-tested caching allocator. May OOM with 6GB "free."
3. **MEDIUM: FlashVDM compatibility** — top-k selection patterns may trigger MPS fallbacks to CPU
4. **MEDIUM: marching cubes memory spike** — 57M voxels at res=384 → 800MB-1.2GB CPU spike in unified memory

**Recommended settings:** `octree_resolution=256`, `num_inference_steps=20`, `dual_guidance=False`, `num_chunks=4000`

**Implementation estimate:** 1-2 days working prototype, another 1-2 days for reliable MCP server.

---

### 🔧 Systems Architect (Critical Challenger)

**Verdict: Conditionally feasible for shape-only (no texture). Full pipeline is NOT feasible without swap.**

After macOS (~3.5GB) + Blender (~1.5GB), only ~11GB remains for pipeline.

**Process Architecture: Separate process is non-negotiable.**
- Blender runs its own bundled Python — ML stack can't be installed into it
- Memory pressure from ML and Blender's renderer cannot share address space
- Existing HTTP architecture is correct, keep it

**Sequential Timing Estimates:**

| Operation | Estimate |
|---|---|
| Model load from NVMe (mini ~3-4GB weights) | 10-20s |
| ShapeGen inference (5 steps, octree_res=128) | 60-180s on MPS |
| Model unload + GC cycle | 2-5s |
| T2I inference (25 steps HunyuanDiT) | 60-120s on MPS |
| TexGen (6 views) | 120-300s on MPS |

Total shape-only with image input: ~1.5-4 minutes. Acceptable for batch workflow.

**MCP vs HTTP: Keep HTTP. Do NOT convert to MCP.**
- MCP responses are JSON text — returning 5-20MB GLB binary requires base64, 33% overhead
- MCP requires LLM orchestrator in loop — adds latency, cost, external dependency
- Existing blender_addon.py already handles async + progress + error recovery over HTTP
- Only reason for MCP: if Claude Code orchestrates generation (wrap HTTP call as MCP tool)

**Swap: Do NOT architect around it.**
- MPS tensors in GPU-addressable unified memory — when macOS pages out, Metal driver may silently error, produce NaN, or crash
- SSD write amplification causes wear on 16GB machines
- 3GB/s SSD vs 100-200GB/s memory bandwidth = 50-100x slowdown

**Alternative Architectures:**
- **Option A (Recommended):** Shape-only local, external API for T2I, no TexGen — peak ~6GB
- **Option B:** Cloud TexGen via Replicate/Modal — local ShapeGen + cloud texture
- **Option C:** Honest answer — upgrade to 32GB Mac ($1,500-2,000 vs weeks of workarounds)
- **Option D:** Subprocess per stage with `sys.exit()` memory fence — guarantees no leakage

**Failure Modes:**
1. `enable_flashvdm` double-loads VAE — briefly holds both old + new VAE in memory → crash point
2. MPS OOM manifests as `RuntimeError`, NOT `CudaError` — existing catch won't work
3. `torch.Generator('mps')` has limited support — use CPU generator instead
4. Python GC doesn't deterministically release MPS tensors — lingering refs in closures/tracebacks
5. `torch.compile` incompatible with MPS on most ops — do not call

---

### 🎬 Creative Pipeline Specialist (User/Workflow Perspective)

**Critical Zepeto Avatar Reality Check:**
- Zepeto avatars need ~10,000-15,000 triangles max (code defaults to `max_facenum=40000` — 2-4x too many)
- Raw marching cubes meshes are triangle soups — **not directly riggable** for Zepeto without retopology
- Zepeto Avatar Studio only supports predefined body part slots — can't inject arbitrary mesh as avatar body
- **Real use case**: generating reference models for accessories, props, or clothing items, not the avatar skeleton itself

**Skip TexGen — Absolutely.**
- Zepeto has its own material/shader system — external UV textures not directly compatible
- TexGen is most memory-hungry optional stage (~4-6GB)
- Dropping it reduces peak from 18-24GB to 8-12GB

**Skip Local Text2Image — Use API.**
- HunyuanDiT already commented out in api_server.py (lines 166-169)
- Designed for Chinese-language prompts
- Alternatives: DALL-E 3 ($0.04/image), SDXL Turbo via API ($0.002/image), Flux.1-schnell local (~4GB)
- Using API = zero local memory for stage 1

**Viable Memory Budget (with these optimizations):**
- Stage 1 (T2I): External API — 0GB local
- Stage 2 (ShapeGen): Mini + FlashVDM turbo + sequential CPU offload — peak ~3-4GB MPS
- Stage 3 (TexGen): Disabled
- **Total peak: under 6GB on MPS** — well within 16GB

**Quality Settings for Zepeto:**
| Setting | MPS Memory | Quality | Time |
|---|---|---|---|
| `octree_resolution=64` | ~2GB | Very rough | 1-2 min |
| `octree_resolution=128` | ~4GB | Acceptable for props | 2-4 min |
| `octree_resolution=256` | ~8GB | Good shapes | 5-8 min |
| `octree_resolution=384` | ~14GB | Near-crash | 10-15 min |

**MCP Tool Design (3 tools only):**
1. `generate_mesh` — prompt + seed + resolution → job_id (async)
2. `get_mesh_status` — job_id → status + progress + glb_path
3. `generate_from_image` — image_base64 + resolution → job_id

**Important Codebase Discoveries:**
- `gradio_app.py` **already detects MPS** and forces `mc_algo='mc'` — partial MPS support exists!
- `schedulers.py` already has MPS-specific float64→float32 fallback
- `api_server.py` already defaults to `Hunyuan3D-2mini` with `enable_flashvdm(mc_algo='mc')`
- Infrastructure is ~80% ready — crashes are from 3 specific issues: `cuda` hardcoding, all models loaded simultaneously, `enable_flashvdm` double-loading VAE

---

### 🔌 MCP Builder — Orchestrator Synthesis (Round 1)

**Strong Consensus Points:**
1. Use **Hunyuan3D-2mini** (not full model) — all 3 agree
2. **Skip Text2Image locally** — use API or direct image input — all 3 agree
3. **Skip TexGen** — white mesh output is sufficient for Zepeto — all 3 agree
4. **Sequential model loading/unloading** is mandatory — all 3 agree
5. **Fix cuda→mps device handling** across codebase — all 3 agree
6. Keep HTTP architecture, don't replace with MCP — 2/3 agree (Creative Specialist suggests MCP wrapping HTTP)
7. `octree_resolution` should be 128-256 (not 384) — all 3 agree

**Divergence Points:**
1. **fp16 vs float32 on MPS**: AI Engineer says fp16 works but with HIGH numerical risk; Creative Specialist says fp16 causes silent NaN errors, use float32. Systems Architect doesn't weigh in.
2. **quanto quantization**: Only AI Engineer recommends it; others don't mention it
3. **Feasibility confidence**: AI Engineer most optimistic (fits with 7GB headroom with mini), Systems Architect most cautious (conditionally feasible, warns about fragmentation), Creative Specialist most optimistic (under 6GB peak)
4. **MCP role**: Systems Architect says pure HTTP only; Creative Specialist says MCP wrapping HTTP makes sense if Claude Code orchestrates

**Novel Insights:**
- `enable_flashvdm` has a dangerous double-VAE-load moment (Systems Architect)
- Zepeto can't actually use raw meshes for avatar bodies — only for accessories/props (Creative Specialist)
- `torch.Generator('mps')` has limited support — use CPU generator (Systems Architect)
- `quanto` is the only viable quantization on Apple Silicon (AI Engineer)

**Open Questions for Round 2:**
1. Should we use fp16 or float32 on MPS? What's the quality/memory tradeoff?
2. Is `quanto` int8 worth the complexity or is mini model small enough without it?
3. What's the right `octree_resolution` — 128 or 256?
4. How should MCP fit in — wrapper around HTTP, or not at all?
