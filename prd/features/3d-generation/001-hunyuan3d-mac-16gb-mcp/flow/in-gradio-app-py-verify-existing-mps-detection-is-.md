# In `gradio_app.py`: verify existing MPS detection is consistent with new resolver. Run: `grep -n "mps\|PYTORCH_MPS" gradio_app.py`. If it uses `torch.backends.mps.is_available()` directly (without routing through `get_device()`), that is acceptable — no change needed. If it manually sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO`, remove that line since `configure_mps_env()` handles it. This is a read-mostly step.

gradio_app.py MPS detection verified as compatible — uses args.device comparison.

```mermaid
flowchart LR
    A[gradio_app.py] -->|args.device == mps| B[mc_algo = mc]
```
