# For `simplify_for_zepeto`, import the postprocessors directly (no HTTP call needed). Also validate `max_faces` range before processing:

simplify_for_zepeto.

```mermaid
flowchart LR
    A[load GLB] --> B[flatten Scene] --> C[FloaterRemover] --> D[DegenerateFaceRemover] --> E[FaceReducer 8K]
```
