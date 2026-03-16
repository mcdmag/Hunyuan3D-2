# Task 00: Device Resolver and MPS Compatibility Layer

## Goal
Create a device resolver utility and patch all hardcoded `device='cuda'` references to support MPS on Apple Silicon.

## Assigned Personas
- Primary: engineering-ai-engineer
- Advisory: specialized-mcp-builder

## Checklist

- [ ] Create `hy3dgen/utils_device.py` with the following functions:
  ```python
  import gc
  import torch
  
  def get_device() -> str:
      if torch.cuda.is_available():
          return 'cuda'
      if torch.backends.mps.is_available():
          return 'mps'
      return 'cpu'
  
  def empty_cache():
      if torch.cuda.is_available():
          torch.cuda.empty_cache()
      elif torch.backends.mps.is_available():
          torch.mps.empty_cache()
  
  def free_model(model):
      """Move model to CPU, delete, and clear GPU cache."""
      if model is not None:
          model.to('cpu')
          del model
      gc.collect()
      empty_cache()
  
  def get_generator(seed: int, device: str = None) -> torch.Generator:
      """Create a seeded generator. Use CPU generator for MPS compatibility."""
      if device and 'mps' in str(device):
          gen = torch.Generator('cpu')
      elif device and 'cuda' in str(device):
          gen = torch.Generator(device)
      else:
          gen = torch.Generator('cpu')
      return gen.manual_seed(seed)
  ```

- [ ] In `hy3dgen/shapegen/pipelines.py`:
  - Change `from_single_file` default `device='cuda'` to `device=None` and resolve with `get_device()` if None
  - Change `from_pretrained` default `device='cuda'` to `device=None` and resolve with `get_device()` if None
  - Change `__init__` default `device='cuda'` to `device=None` and resolve with `get_device()` if None
  - Change `enable_model_cpu_offload` default `device="cuda"` to `device=None` and resolve with `get_device()` if None
  - Replace `torch.cuda.empty_cache()` with `empty_cache()` from utils_device (if any exist)

- [ ] In `hy3dgen/text2image.py`:
  - Change `HunyuanDiTPipeline.__init__` default `device='cuda'` to `device=None` and resolve with `get_device()` if None

- [ ] In `api_server.py`:
  - Change `--device` default from `"cuda"` to `None` and resolve with `get_device()` if None
  - Replace `torch.cuda.empty_cache()` (line 228) with `empty_cache()` from utils_device
  - Replace `torch.cuda.CudaError` catch (line 260) with `RuntimeError` catch
  - Replace `torch.Generator(self.device)` (line 205) with `get_generator(seed, self.device)`

- [ ] In `gradio_app.py`: verify existing MPS detection is consistent with new resolver (read-only check, minimal changes)

- [ ] Set environment variable in device resolver module init:
  ```python
  import os
  if not os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO'):
      os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
  ```

## Verification

- [ ] Run `python -m py_compile hy3dgen/utils_device.py` — exit code 0
- [ ] Run `python -m py_compile hy3dgen/shapegen/pipelines.py` — exit code 0
- [ ] Run `python -m py_compile api_server.py` — exit code 0
- [ ] Run `python -c "from hy3dgen.utils_device import get_device; print(get_device())"` — prints 'mps' on Mac
- [ ] Run `grep -rn "device='cuda'" hy3dgen/shapegen/pipelines.py api_server.py hy3dgen/text2image.py` — returns zero matches
