# Vision: Hunyuan3D-2 Mac 16GB MCP Architecture

## Architecture Overview

The system has three layers connected by two protocols:

1. **Claude Code** ↔ **MCP Server** (Model Context Protocol over stdio)
2. **MCP Server** ↔ **Inference HTTP Server** (HTTP REST, localhost)
3. **Blender Addon** ↔ **Inference HTTP Server** (HTTP REST, localhost — existing)

The MCP server is a thin orchestration layer that never handles binary data. It passes file paths and job IDs. The HTTP server does all heavy ML inference. Blender reads GLB files from disk.

```mermaid
sequenceDiagram
    participant CC as Claude Code
    participant MCP as MCP Server
    participant HTTP as HTTP Inference Server
    participant B as Blender

    CC->>MCP: generate_from_image(image_path, resolution)
    MCP->>HTTP: POST /generate {image_base64, octree_resolution}
    HTTP->>HTTP: Sequential Pipeline:<br/>1. Load conditioner → encode → free<br/>2. Load DiT → denoise → free<br/>3. Load VAE → decode → free<br/>4. Marching cubes (CPU)<br/>5. Post-process mesh
    HTTP-->>MCP: {job_id, status}
    
    loop Poll progress
        CC->>MCP: get_mesh_status(job_id)
        MCP->>HTTP: GET /status/{job_id}
        HTTP-->>MCP: {status, phase, progress_pct}
        MCP-->>CC: progress update
    end
    
    HTTP-->>MCP: {status: completed, glb_path}
    MCP-->>CC: glb_path
    
    CC->>MCP: simplify_for_zepeto(glb_path, max_faces=8000)
    MCP->>MCP: FloaterRemover → DegenerateFaceRemover → FaceReducer(8000)
    MCP-->>CC: simplified_glb_path
    
    Note over B: User imports GLB via Blender addon or Claude instructs import
```

## Key Technical Decisions

### 1. Hunyuan3D-2mini (0.6B params) — not full model
**Rationale:** Full model DiT is 2.6B params (~12-15GB fp16). Mini is 0.6B (~5GB fp16). With OS overhead of ~3.5GB, mini is the only model that fits in 16GB with sequential loading. Confirmed by official HF model card stating 5GB VRAM requirement.

### 2. Sequential model loading with explicit memory management
**Rationale:** The existing pipeline loads conditioner + DiT + VAE simultaneously into GPU memory. On 16GB Mac, this exceeds available unified memory. Sequential loading (one component at a time, freed before next) keeps peak at ~5GB instead of 12GB+. The `enable_model_cpu_offload()` method exists but is CUDA-only via accelerate hooks. Manual offloading with `model.to('cpu')` + `del` + `gc.collect()` + `torch.mps.empty_cache()` is the MPS-compatible approach.

### 3. fp16 weights with float32 LayerNorms (mixed precision)
**Rationale:** Pure fp16 on MPS risks numerical instability in softmax/layernorm that accumulates over denoising steps → degenerate meshes. Pure float32 doubles memory (~9GB for mini DiT). Mixed precision adds only ~200-300MB overhead while eliminating the primary NaN source. PyTorch's SDPA on MPS already uses float32 accumulation for attention.

### 4. MCP as thin HTTP wrapper — not binary transport
**Rationale:** MCP responses are JSON text. GLB files are 5-20MB binary. Base64-encoding GLBs into MCP JSON adds 33% overhead and requires decoding. Instead, MCP tools return file paths as strings. Blender reads from disk. The existing HTTP server handles binary transport via `FileResponse`.

### 5. Skip TexGen, output white mesh
**Rationale:** (1) TexGen requires 21GB+ VRAM. (2) The delight module produces black output on MPS (confirmed by HF community discussion). (3) Zepeto has its own shader system — external UV textures aren't compatible. (4) Raw marching cubes meshes need retopology anyway before Zepeto submission. White mesh is the correct output format for this workflow.

### 6. Patch enable_flashvdm double-VAE-load
**Rationale:** The `enable_flashvdm` method loads a turbo VAE via `ShapeVAE.from_pretrained(device=self.device)` while `self.vae` still holds the old VAE in MPS memory. This briefly doubles VAE memory (~3-5GB). On 16GB this is the single most likely crash point. Fix: `del self.vae` + `gc.collect()` + `torch.mps.empty_cache()` before loading turbo VAE.

### 7. PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
**Rationale:** Disables the MPS memory allocation limit, allowing PyTorch to use all available unified memory. Without this, MPS may refuse allocations when "free" memory exists but exceeds the watermark ratio. Confirmed as standard practice for MPS ML workloads.

## Security Considerations

- The HTTP server listens on localhost only (127.0.0.1) — no external network exposure
- Image inputs are validated (file existence, format) before processing
- No user-supplied code execution — all parameters are validated numeric/string values
- Temp files are cleaned up after generation
- The MCP server runs as a local process, not exposed to the network

## Assigned Personas

### Review Panel
- Pass 1: engineering-ai-engineer — architectural coherence, memory optimization validation
- Pass 2: specialized-mcp-builder — MCP tool design, protocol correctness
