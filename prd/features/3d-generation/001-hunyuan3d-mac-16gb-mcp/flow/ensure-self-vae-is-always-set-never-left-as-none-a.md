# Ensure `self.vae` is always set (never left as None) after the method completes — add a safety check

Safety: self.vae always set.

```mermaid
flowchart LR
    A[self.vae = None] --> B[self.vae = from_pretrained] --> C[self.vae.enable_flashvdm_decoder]
```
