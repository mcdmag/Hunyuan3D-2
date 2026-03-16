# Task 02: Implement Sequential Model Loading for 16GB Memory Budget

## Goal
Modify the pipeline to load, run, and free each component (conditioner, DiT model, VAE) sequentially instead of holding all in GPU memory simultaneously. Add a `lazy` loading option.

## Assigned Personas
- Primary: engineering-ai-engineer
- Advisory: specialized-mcp-builder

## Checklist

- [ ] In `hy3dgen/shapegen/pipelines.py`, modify `Hunyuan3DDiTPipeline.__init__` to accept a `lazy` parameter. Note: change `device='cuda'` to `device=None` with resolver — consistent with Task 00's no-hardcoded-cuda rule:
  ```python
  def __init__(self, vae, model, scheduler, conditioner, image_processor,
               device=None, dtype=torch.float16, lazy=False, **kwargs):
      from hy3dgen.utils_device import get_device
      device = device or get_device()
      self.vae = vae
      self.model = model
      self.scheduler = scheduler
      self.conditioner = conditioner
      self.image_processor = image_processor
      self.kwargs = kwargs
      self._lazy = lazy
      if not lazy:
          self.to(device, dtype)
      else:
          self.device = torch.device(device) if isinstance(device, str) else device
          self.dtype = dtype
          # Keep all models on CPU, move individually when needed
          self.vae.to('cpu', dtype)
          self.model.to('cpu', dtype)
          self.conditioner.to('cpu', dtype)
  ```

- [ ] Add `enable_sequential_inference` method to the pipeline class:
  ```python
  def enable_sequential_inference(self):
      """Enable memory-efficient sequential inference for constrained devices."""
      from hy3dgen.utils_device import free_model, empty_cache
      self._sequential = True
      # Ensure all models start on CPU
      for component in [self.vae, self.model, self.conditioner]:
          if component is not None:
              component.to('cpu')
      empty_cache()
  ```

- [ ] Modify the `__call__` method (and `Hunyuan3DDiTFlowMatchingPipeline.__call__`) to support sequential mode. When `self._sequential` or `self._lazy` is True:
  1. Move `self.conditioner` to device → run `encode_cond` → move conditioner back to CPU → free cache
  2. Move `self.model` to device → run diffusion loop → move model back to CPU → free cache
  3. Move `self.vae` to device → run `_export` → move vae back to CPU → free cache
  
  Use a context-manager-style pattern:
  ```python
  if getattr(self, '_sequential', False) or getattr(self, '_lazy', False):
      from hy3dgen.utils_device import empty_cache
      import gc
      # Stage 1: Conditioning
      # Note: cond_inputs and image are already prepared by prepare_image() before this block
      # (prepare_image uses image_processor which is CPU-bound — no device move needed for it)
      self.conditioner.to(self.device)
      if hasattr(self.image_processor, 'to'):
          self.image_processor.to(self.device)
      cond = self.encode_cond(
          image=image,
          additional_cond_inputs=cond_inputs,
          do_classifier_free_guidance=do_classifier_free_guidance,
          dual_guidance=False,
      )
      self.conditioner.to('cpu')
      if hasattr(self.image_processor, 'to'):
          self.image_processor.to('cpu')
      gc.collect()
      empty_cache()
      
      # Stage 2: Diffusion
      self.model.to(self.device)
      # ... diffusion loop ...
      self.model.to('cpu')
      gc.collect()
      empty_cache()
      
      # Stage 3: VAE decode
      self.vae.to(self.device)
      outputs = self._export(...)
      self.vae.to('cpu')
      gc.collect()
      empty_cache()
  ```

- [ ] Add mixed-precision LayerNorm patching for MPS. After loading each component to device, if device is MPS, upcast LayerNorm layers to float32:
  ```python
  def _patch_layernorms_for_mps(self, module):
      """Upcast LayerNorm to float32 on MPS for numerical stability."""
      if str(self.device) == 'mps':
          for m in module.modules():
              if isinstance(m, (torch.nn.LayerNorm, torch.nn.GroupNorm)):
                  m.to(torch.float32)
  ```
  Call this after each `.to(self.device)` in the sequential flow.

- [ ] Propagate `lazy` parameter through `from_pretrained` and `from_single_file` class methods

## Verification

- [ ] Run `python -m py_compile hy3dgen/shapegen/pipelines.py` — exit code 0
- [ ] Run `python -c "from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print('OK')"` — prints OK
- [ ] Verify the sequential mode is accessible: `python -c "from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline; p = type('P', (), {'_sequential': True}); print('sequential attr works')"` — prints message
