# Replace `torch.Generator(self.device)` with `get_generator(seed, self.device)` from utils_device

Generator fix.

```mermaid
flowchart LR
    A[get_generator] --> B[CPU gen for MPS]
```
