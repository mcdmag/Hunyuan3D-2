# In `hy3dgen/shapegen/pipelines.py`:

Pipelines.py device defaults changed from 'cuda' to None with get_device() resolution.

```mermaid
flowchart LR
    A[from_single_file] -->|device=None| B[get_device]
    C[from_pretrained] -->|device=None| B
    D[__init__] -->|device=None| B
    E[enable_model_cpu_offload] -->|device=None| B
```
