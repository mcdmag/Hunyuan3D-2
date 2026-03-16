# Change the `ShapeVAE.from_pretrained` call to load to CPU first, then move to device:

VAE loading uses CPU-first pattern.

```mermaid
flowchart LR
    A[from_pretrained device=cpu] --> B[.to device]
```
