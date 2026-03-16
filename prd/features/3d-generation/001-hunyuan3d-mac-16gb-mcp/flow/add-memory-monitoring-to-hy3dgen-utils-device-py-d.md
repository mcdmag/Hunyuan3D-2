# Add memory monitoring to `hy3dgen/utils_device.py`. **Do NOT add `import psutil` at the module top level** — this would break `import hy3dgen` on systems without psutil installed. Use a lazy import inside the function body instead:

Memory safety guards protect against OOM on 16GB machines.

```mermaid
flowchart TD
    A[Pre-flight check] -->|check_memory_budget 5GB| B{enough?}
    B -->|Yes| C[Run inference]
    B -->|No| D[Log warning + proceed]
    D --> C
    C --> E[Post-gen diagnostics]
    E -->|MPS > 2GB| F[Log warning: memory not released]
    E -->|MPS < 2GB| G[OK]
```
