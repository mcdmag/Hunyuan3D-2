# Add post-generation memory cleanup assertion in `api_server_mac.py`:

Post-gen check.

```mermaid
flowchart LR
    A[get_memory_info] --> B{MPS > 2GB?} --> C[warn]
```
