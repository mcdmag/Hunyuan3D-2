# Create `api_server_mac.py` by copying `api_server.py` and making these changes:

Mac API server with sequential loading and progress tracking.

```mermaid
flowchart TD
    A[POST /send] --> B[ModelWorker.generate]
    B --> C{image provided?}
    C -->|Yes| D[rembg + pipeline]
    D --> E[Sequential: conditioner→DiT→VAE]
    E --> F[validate_mesh]
    F --> G[export GLB]
    G --> H[empty_cache + log memory]
    
    I[GET /status/uid] --> J{GLB exists?}
    J -->|No| K[processing + progress_pct]
    J -->|Yes| L[completed + glb_path]
```
