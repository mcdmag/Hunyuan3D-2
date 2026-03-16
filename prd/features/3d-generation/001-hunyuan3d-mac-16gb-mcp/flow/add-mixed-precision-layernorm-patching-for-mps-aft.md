# Add mixed-precision LayerNorm patching for MPS. After loading each component to device, if device is MPS, upcast LayerNorm layers to float32:

LayerNorm patching for MPS.

```mermaid
flowchart LR
    A[model.to mps] --> B[_patch_layernorms_for_mps] --> C[LayerNorm to float32]
```
