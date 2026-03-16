# Create `hy3dgen/utils_device.py` with the following functions:

The device resolver provides centralized device detection. All pipeline components route through get_device() instead of hardcoding 'cuda'. Memory management uses empty_cache() which dispatches to the correct backend.

```mermaid
flowchart TD
    A[get_device] -->|torch.cuda.is_available| B[cuda]
    A -->|torch.backends.mps.is_available| C[mps]
    A -->|fallback| D[cpu]
    E[pipelines.py] -->|device=None| A
    F[api_server.py] -->|device=None| A
    G[text2image.py] -->|device=None| A
```
