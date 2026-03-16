# In `hy3dgen/shapegen/pipelines.py`, modify the `enable_flashvdm` method. Before the `ShapeVAE.from_pretrained` call inside the `if replace_vae and model_name in turbo_vae_mapping:` block (around line 274-280), add:

enable_flashvdm now safely swaps VAEs without double memory usage.

```mermaid
flowchart TD
    A[enable_flashvdm called] --> B{enabled?}
    B -->|True| C[free_model old VAE]
    C --> D[Load turbo VAE to CPU]
    D --> E[Move to device]
    E --> F[enable_flashvdm_decoder]
    B -->|False| G[free_model turbo VAE]
    G --> H[Load standard VAE to CPU]
    H --> I[Move to device]
    I --> J[disable_flashvdm_decoder]
```
