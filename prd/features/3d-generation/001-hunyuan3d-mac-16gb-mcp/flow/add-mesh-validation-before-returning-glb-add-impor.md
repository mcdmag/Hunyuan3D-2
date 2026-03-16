# Add mesh validation before returning GLB. Add `import numpy as np` at the top of `api_server_mac.py` if not already present (it is not in the original `api_server.py` imports). Then add:

Mesh validation.

```mermaid
flowchart LR
    A[validate_mesh] --> B{vertices > 100?} --> C{volume > 0?} --> D[OK]
```
