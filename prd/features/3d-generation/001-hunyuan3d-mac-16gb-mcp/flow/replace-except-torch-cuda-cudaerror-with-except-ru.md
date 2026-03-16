# Replace `except torch.cuda.CudaError` with `except RuntimeError`

Error handling.

```mermaid
flowchart LR
    A[except RuntimeError] --> B[MPS compatible]
```
