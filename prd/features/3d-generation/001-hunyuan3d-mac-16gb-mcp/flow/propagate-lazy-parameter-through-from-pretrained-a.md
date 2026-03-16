# Propagate `lazy` parameter through `from_pretrained` and `from_single_file` class methods

lazy propagates through kwargs chain.

```mermaid
flowchart LR
    A[from_pretrained lazy=True] -->|**kwargs| B[from_single_file] -->|model_kwargs.update| C[__init__ lazy=True]
```
