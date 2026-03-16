# Add a pre-flight memory check in `api_server_mac.py` `generate()` method before running inference. Note: `check_memory_budget` is advisory only — it warns but does not block generation. This is intentional; the user may have reclaimed memory that psutil doesn't reflect immediately:

Pre-flight check.

```mermaid
flowchart LR
    A[check_memory_budget] --> B[warn if low]
```
