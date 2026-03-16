# Add a `configure_mps_env()` function to `hy3dgen/utils_device.py` (do NOT set env vars at module import time — that is a side effect that surprises callers and pollutes test environments):

configure_mps_env() sets MPS memory watermark at server startup.

```mermaid
flowchart LR
    A[api_server_mac.py main] -->|startup| B[configure_mps_env]
    B -->|sets| C[PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0]
```
