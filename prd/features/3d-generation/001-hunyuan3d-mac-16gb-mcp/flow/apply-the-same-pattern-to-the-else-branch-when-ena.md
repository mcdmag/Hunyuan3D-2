# Apply the same pattern to the `else` branch (when `enabled=False`, line ~289-297) — free turbo VAE before loading standard VAE. The `else` branch (lines ~287-298 in the unpatched file) currently calls `ShapeVAE.from_pretrained(model_path, subfolder=subfolder)` with NO `device`, `use_safetensors`, or `dtype` arguments — it will default to `device='cuda'`, breaking on MPS. Patch it to:

Else branch patched.

```mermaid
flowchart LR
    A[else branch] --> B[free_model] --> C[from_pretrained cpu] --> D[.to device]
```
