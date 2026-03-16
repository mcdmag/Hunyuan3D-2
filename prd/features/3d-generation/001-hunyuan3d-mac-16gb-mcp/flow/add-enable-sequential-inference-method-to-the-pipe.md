# Add `enable_sequential_inference` method to the pipeline class:

enable_sequential_inference moves all models to CPU and sets _sequential flag.

```mermaid
flowchart LR
    A[enable_sequential_inference] --> B[models to CPU] --> C[empty_cache] --> D[_sequential=True]
```
