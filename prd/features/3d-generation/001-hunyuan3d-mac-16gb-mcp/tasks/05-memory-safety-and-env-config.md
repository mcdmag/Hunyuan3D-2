# Task 05: Memory Safety Guards and Environment Configuration

## Goal
Add memory monitoring, safety guards, and environment configuration to prevent OOM crashes and provide diagnostic info on 16GB machines.

## Assigned Personas
- Primary: engineering-ai-engineer

## Checklist

- [x] Add memory monitoring to `hy3dgen/utils_device.py`. **Do NOT add `import psutil` at the module top level** — this would break `import hy3dgen` on systems without psutil installed. Use a lazy import inside the function body instead:
  ```python
  def get_memory_info() -> dict:
      """Get current memory usage info for diagnostics."""
      import psutil  # lazy import — psutil is optional; avoids breaking `import hy3dgen` if not installed
      process = psutil.Process()
      rss = process.memory_info().rss / 1024**3  # GB
      system = psutil.virtual_memory()
      info = {
          'process_rss_gb': round(rss, 2),
          'system_total_gb': round(system.total / 1024**3, 2),
          'system_available_gb': round(system.available / 1024**3, 2),
          'system_percent_used': system.percent,
      }
      if torch.backends.mps.is_available():
          try:
              info['mps_allocated_gb'] = round(torch.mps.current_allocated_memory() / 1024**3, 2)
          except Exception:
              pass
      elif torch.cuda.is_available():
          info['cuda_allocated_gb'] = round(torch.cuda.memory_allocated() / 1024**3, 2)
      return info
  
  def check_memory_budget(required_gb: float = 5.0) -> bool:
      """Check if enough memory is available for generation. Warn if tight."""
      info = get_memory_info()
      available = info.get('system_available_gb', 0)
      if available < required_gb:
          import logging
          logging.warning(
              f'Low memory: {available:.1f}GB available, {required_gb:.1f}GB recommended. '
              f'Close other applications to prevent OOM.'
          )
          return False
      return True
  ```

- [x] Add a pre-flight memory check in `api_server_mac.py` `generate()` method before running inference. Note: `check_memory_budget` is advisory only — it warns but does not block generation. This is intentional; the user may have reclaimed memory that psutil doesn't reflect immediately:
  ```python
  from hy3dgen.utils_device import check_memory_budget, get_memory_info
  if not check_memory_budget(required_gb=5.0):
      logger.warning('Low memory — proceeding anyway. Close other apps if generation fails with OOM.')
  ```

- [x] Add post-generation memory cleanup assertion in `api_server_mac.py`:
  ```python
  # After generation completes
  mem_info = get_memory_info()
  logger.info(f'Post-generation memory: {mem_info}')
  if mem_info.get('mps_allocated_gb', 0) > 2.0:
      logger.warning(f'MPS memory not fully released: {mem_info["mps_allocated_gb"]}GB still allocated')
  ```

- [x] Create `.env.example` with documented environment variables:
  ```
  # MPS Memory Management
  PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
  
  # Server Configuration
  HUNYUAN3D_DEVICE=mps          # auto, mps, cuda, cpu
  HUNYUAN3D_MODEL=tencent/Hunyuan3D-2mini
  HUNYUAN3D_OCTREE_RES=128      # 64, 128, 256
  HUNYUAN3D_STEPS=5             # inference steps (turbo: 5, standard: 20-50)
  HUNYUAN3D_PORT=8081
  ```

- [x] Add `psutil` to `requirements.txt` if not already present

## Verification

- [x] Run `python -m py_compile hy3dgen/utils_device.py` — exit code 0
- [x] Run `python -c "from hy3dgen.utils_device import get_memory_info; print(get_memory_info())"` — prints memory dict
- [ ] Run `python -c "from hy3dgen.utils_device import check_memory_budget; print(check_memory_budget(1.0))"` — prints True
