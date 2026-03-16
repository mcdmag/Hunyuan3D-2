# Modify the `__call__` method (and `Hunyuan3DDiTFlowMatchingPipeline.__call__`) to support sequential mode. When `self._sequential` or `self._lazy` is True:

Sequential __call__ flow.

```mermaid
flowchart TD
    A[__call__] --> B{_sequential?}
    B -->|Yes| C[conditioner to device]
    C --> D[encode_cond]
    D --> E[conditioner to cpu + gc]
    E --> F[model to device]
    F --> G[diffusion loop]
    G --> H[model to cpu + gc]
    H --> I[vae to device]
    I --> J[_export]
    J --> K[vae to cpu + gc]
    B -->|No| L[normal flow]
```
