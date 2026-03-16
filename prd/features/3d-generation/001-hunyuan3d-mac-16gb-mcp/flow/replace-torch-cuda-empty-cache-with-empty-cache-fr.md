# Replace `torch.cuda.empty_cache()` with `empty_cache()` from utils_device

Cache clearing.

```mermaid
flowchart LR
    A[empty_cache] --> B[device-aware]
```
