# In `hy3dgen/shapegen/pipelines.py`, modify `Hunyuan3DDiTPipeline.__init__` to accept a `lazy` parameter. Note: change `device='cuda'` to `device=None` with resolver — consistent with Task 00's no-hardcoded-cuda rule:

Sequential loading splits the pipeline into 3 memory-isolated stages.

```mermaid
flowchart TD
    A[Stage 1: Conditioning] -->|conditioner.to device| B[encode_cond]
    B -->|conditioner.to cpu + gc| C[Stage 2: Diffusion]
    C -->|model.to device| D[denoise loop]
    D -->|model.to cpu + gc| E[Stage 3: VAE]
    E -->|vae.to device| F[_export mesh]
    F -->|vae.to cpu + gc| G[Return mesh]
```
