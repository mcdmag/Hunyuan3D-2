# Task 01: Fix FlashVDM Double-VAE-Load Memory Spike

## Goal
Patch `enable_flashvdm` in `Hunyuan3DDiTPipeline` to explicitly free the old VAE before loading the turbo VAE, preventing a brief 2x VAE memory spike that crashes 16GB machines.

## Assigned Personas
- Primary: engineering-ai-engineer

## Checklist

- [x] In `hy3dgen/shapegen/pipelines.py`, modify the `enable_flashvdm` method. Before the `ShapeVAE.from_pretrained` call inside the `if replace_vae and model_name in turbo_vae_mapping:` block (around line 274-280), add:
  ```python
  # Free old VAE before loading turbo replacement
  from hy3dgen.utils_device import free_model
  free_model(self.vae)
  self.vae = None
  ```

- [x] Change the `ShapeVAE.from_pretrained` call to load to CPU first, then move to device:
  ```python
  self.vae = ShapeVAE.from_pretrained(
      model_path, subfolder=subfolder,
      use_safetensors=self.kwargs['from_pretrained_kwargs']['use_safetensors'],
      device='cpu',  # Load to CPU first, not directly to MPS/CUDA
  )
  self.vae.to(self.device)
  ```

- [ ] Apply the same pattern to the `else` branch (when `enabled=False`, line ~289-297) — free turbo VAE before loading standard VAE. The `else` branch (lines ~287-298 in the unpatched file) currently calls `ShapeVAE.from_pretrained(model_path, subfolder=subfolder)` with NO `device`, `use_safetensors`, or `dtype` arguments — it will default to `device='cuda'`, breaking on MPS. Patch it to:
  ```python
  # Free turbo VAE before loading standard VAE
  from hy3dgen.utils_device import free_model
  free_model(self.vae)
  self.vae = None
  self.vae = ShapeVAE.from_pretrained(
      model_path, subfolder=subfolder,
      use_safetensors=self.kwargs['from_pretrained_kwargs']['use_safetensors'],
      device='cpu',
  )
  self.vae.to(self.device)
  ```

- [ ] Ensure `self.vae` is always set (never left as None) after the method completes — add a safety check

## Verification

- [ ] Run `python -m py_compile hy3dgen/shapegen/pipelines.py` — exit code 0
- [ ] Run `python -c "from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline; print('OK')"` — prints OK
- [ ] Run `python -c "import inspect; from hy3dgen.shapegen.pipelines import Hunyuan3DDiTPipeline; src = inspect.getsource(Hunyuan3DDiTPipeline.enable_flashvdm); assert 'free_model' in src, 'free_model not found in enable_flashvdm'; assert src.count(\"device='cpu'\") >= 2, 'Both VAE loads must use device=cpu'; print('enable_flashvdm patch verified')"` — prints verified message
- [ ] Run `grep -n "device='cuda'" hy3dgen/shapegen/pipelines.py` — returns zero matches inside `enable_flashvdm` method body
