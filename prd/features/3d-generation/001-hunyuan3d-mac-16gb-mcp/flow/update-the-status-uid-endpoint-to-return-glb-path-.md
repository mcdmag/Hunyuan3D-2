# Update the `/status/{uid}` endpoint to return `glb_path` (a server-side filesystem path) instead of `model_base64`. The existing `api_server.py` returns `model_base64` (base64-encoded binary) but the MCP server needs a file path, not binary data. Change the completed response to:

Status endpoint.

```mermaid
flowchart LR
    A[/status/uid] --> B{done?}
    B -->|No| C[processing + progress_pct]
    B -->|Yes| D[completed + glb_path]
```
