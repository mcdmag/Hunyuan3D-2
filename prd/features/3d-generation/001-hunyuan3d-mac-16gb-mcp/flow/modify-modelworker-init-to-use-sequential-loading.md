# Modify `ModelWorker.__init__` to use sequential loading:

ModelWorker init.

```mermaid
flowchart LR
    A[ModelWorker] --> B[lazy=True] --> C[enable_flashvdm] --> D[enable_sequential_inference]
```
