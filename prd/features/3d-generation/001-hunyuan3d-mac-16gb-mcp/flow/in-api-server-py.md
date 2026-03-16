# In `api_server.py`:

api_server.py fully patched for MPS compatibility.

```mermaid
flowchart LR
    A[api_server.py] -->|empty_cache| B[utils_device]
    A -->|get_generator| B
    A -->|get_device| B
    A -->|RuntimeError catch| C[MPS compatible]
```
