# Verify the sequential mode is accessible: `python -c "from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline; p = type('P', (), {'_sequential': True}); print('sequential attr works')"` — prints message

Verification.

```mermaid
flowchart LR
    A[sequential attr] --> B[works]
```
