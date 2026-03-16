# Task 03: Mac-Optimized API Server with Sequential Loading

## Goal
Create a Mac-optimized version of `api_server.py` that uses sequential loading, MPS device, and memory-safe defaults for 16GB machines.

## Assigned Personas
- Primary: engineering-ai-engineer
- Advisory: specialized-mcp-builder

## Checklist

- [x] Create `api_server_mac.py` by copying `api_server.py` and making these changes:

- [x] Modify `ModelWorker.__init__` to use sequential loading:
  ```python
  def __init__(self, model_path='tencent/Hunyuan3D-2mini',
               subfolder='hunyuan3d-dit-v2-mini-turbo',
               device=None, enable_tex=False):
      from hy3dgen.utils_device import get_device
      self.device = device or get_device()
      
      self.rembg = BackgroundRemover()
      self.pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
          model_path,
          subfolder=subfolder,
          use_safetensors=True,
          device=self.device,
          lazy=True,  # Don't load all to GPU at once
      )
      self.pipeline.enable_flashvdm(mc_algo='mc')
      self.pipeline.enable_sequential_inference()
  ```

- [x] Modify `ModelWorker.generate` to use memory-safe defaults:
  ```python
  params['octree_resolution'] = params.get('octree_resolution', 128)  # Was 256
  params['num_inference_steps'] = params.get('num_inference_steps', 5)
  params['guidance_scale'] = params.get('guidance_scale', 5.0)
  params['mc_algo'] = 'mc'  # CPU-based marching cubes
  ```

- [x] Replace `torch.Generator(self.device)` with `get_generator(seed, self.device)` from utils_device

- [x] Replace `torch.cuda.empty_cache()` with `empty_cache()` from utils_device

- [x] Replace `except torch.cuda.CudaError` with `except RuntimeError`

- [x] Add memory logging after generation:
  ```python
  if torch.backends.mps.is_available():
      allocated = torch.mps.current_allocated_memory() / 1024**3
      logger.info(f'MPS memory after generation: {allocated:.2f} GB')
  ```

- [x] Add progress tracking to the generate method using the pipeline callback:
  ```python
  job_progress = {}
  
  def progress_callback(step_idx, t, outputs):
      job_progress[str(uid)] = {
          'step': step_idx,
          'total': params.get('num_inference_steps', 5),
          'phase': 'denoising'
      }
  
  params['callback'] = progress_callback
  params['callback_steps'] = 1
  ```

- [x] Update the `/status/{uid}` endpoint to return `glb_path` (a server-side filesystem path) instead of `model_base64`. The existing `api_server.py` returns `model_base64` (base64-encoded binary) but the MCP server needs a file path, not binary data. Change the completed response to:
  ```python
  response = {'status': 'completed', 'glb_path': save_file_path}
  ```
  Also add progress info when available:
  ```python
  if uid_str in job_progress:
      progress = job_progress[uid_str]
      response['phase'] = progress.get('phase', 'unknown')
      response['progress_pct'] = int((progress['step'] / max(progress['total'], 1)) * 100)
  ```
  Note: this changes the API contract from the original `api_server.py`. The Blender addon connects to `/send` + `/status` — verify `blender_addon.py` to confirm it does not depend on `model_base64` in the status response before making this change.

- [x] Update argparse defaults:
  - `--device` default: `None` (auto-detect via `get_device()`)
  - `--model_path` default: `'tencent/Hunyuan3D-2mini'`
  - Add `--octree_resolution` argument with default `128`
  - Do NOT add a `--sequential` flag — sequential inference is always enabled in `api_server_mac.py` (it is the defining characteristic of this server). Wiring it as an optional flag creates dead code since `enable_sequential_inference()` is called unconditionally in `ModelWorker.__init__`.

- [x] Add mesh validation before returning GLB. Add `import numpy as np` at the top of `api_server_mac.py` if not already present (it is not in the original `api_server.py` imports). Then add:
  ```python
  import numpy as np  # ensure this is in top-level imports

  def validate_mesh(mesh):
      if mesh is None:
          raise ValueError('Generation produced no mesh')
      if hasattr(mesh, 'vertices') and len(mesh.vertices) < 100:
          raise ValueError(f'Degenerate mesh: only {len(mesh.vertices)} vertices')
      bounds = mesh.bounds if hasattr(mesh, 'bounds') else None
      if bounds is not None:
          volume = np.prod(bounds[1] - bounds[0])
          if volume < 1e-10:
              raise ValueError('Degenerate mesh: zero-volume bounding box')
      return mesh
  ```

## Verification

- [ ] Run `python -m py_compile api_server_mac.py` — exit code 0
- [ ] Run `grep -n "device='cuda'" api_server_mac.py` — returns zero matches
- [ ] Run `grep -n "torch.cuda" api_server_mac.py` — returns zero matches (except comments)
