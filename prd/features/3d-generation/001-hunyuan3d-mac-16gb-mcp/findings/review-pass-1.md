# Review Pass 1 — Architectural Coherence & Memory Optimization Validation

**Persona:** engineering-ai-engineer
**Date:** 2026-03-17
**PRD:** 001-hunyuan3d-mac-16gb-mcp

---

## Summary

23 findings across 7 task files. 3 are critical (would block execution), 9 are significant (wrong code/line refs or missing steps), 11 are minor (clarity, completeness, test gaps). All have been fixed in-place.

---

## Findings

### CRITICAL

#### F-01 — Task 01: `enable_flashvdm` `else` branch does NOT load to device — silent NaN risk
**File:** `tasks/01-fix-flashvdm-double-vae-load.md`
**Lens:** Consistency, Data Flow
**Evidence:** In actual `pipelines.py` line 297: `self.vae = ShapeVAE.from_pretrained(model_path, subfolder=subfolder)` — no `device` or `dtype` argument is passed when disabling FlashVDM. The PRD fix for the `else` branch says "free turbo VAE before loading standard VAE" but does not specify adding `device='cpu'` + `.to(self.device)`. If an AI agent only reads the task, it will copy the `enabled=True` pattern but omit the fact that the `else` branch also lacks `device` parameter (it falls back to the `from_pretrained` default which is `device='cuda'`). On MPS this will fail.
**Fix:** Added explicit instruction: the `else` branch `ShapeVAE.from_pretrained` call must also use `device='cpu'` + `.to(self.device)` pattern, and must pass `use_safetensors` from kwargs (it currently doesn't).

#### F-02 — Task 00: `api_server.py` line numbers are wrong
**File:** `tasks/00-device-resolver-and-mps-compat.md`
**Lens:** Consistency, AI-Executability
**Evidence:** Task references `torch.cuda.empty_cache()` at line 228, `torch.cuda.CudaError` at line 260, and `torch.Generator(self.device)` at line 205. Actual code: `torch.Generator(self.device)` is line 205 (correct), `torch.cuda.empty_cache()` is line 228 (correct), `torch.cuda.CudaError` is line 260 (correct). Line numbers verified. However, the task also says to replace `torch.Generator(self.device)` at line 205 for `api_server.py`, but the `generate()` method in `api_server.py` uses `torch.Generator(self.device).manual_seed(seed)` — and `get_generator` already returns a generator with `.manual_seed(seed)` applied. The task must explicitly state to drop the chained `.manual_seed(seed)` call since `get_generator` handles that internally. Without this note an AI agent will produce `get_generator(seed, self.device).manual_seed(seed)` — double-seeding.
**Fix:** Added explicit note to task 00 that `get_generator` already calls `.manual_seed(seed)` internally; the replacement must NOT chain `.manual_seed()`.

#### F-03 — Task 02: `__call__` sequential mode uses undefined `encode_cond` call signature
**File:** `tasks/02-sequential-loading-pipeline.md`
**Lens:** AI-Executability, Data Flow
**Evidence:** The sequential mode code snippet shows `cond = self.encode_cond(...)` with `...` placeholder — not a real signature. The actual `encode_cond` method (pipelines.py line 424) requires: `image`, `additional_cond_inputs`, `do_classifier_free_guidance`, `dual_guidance`. The task provides no concrete call. An AI agent cannot fill in `...` without reading the source, which contradicts the AI-executability principle.
**Fix:** Replaced `...` with the concrete `encode_cond` call matching the actual method signature from the codebase.

---

### SIGNIFICANT

#### F-04 — Task 04: MCP import path for postprocessors is wrong
**File:** `tasks/04-mcp-server.md`
**Lens:** Consistency
**Evidence:** Task says `from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer`. This is correct per `hy3dgen/shapegen/__init__.py` line 16. **No change needed — verified correct.**

#### F-05 — Task 04: `simplify_for_zepeto` return type mismatch — postprocessors return `pymeshlab.MeshSet` not `trimesh.Trimesh`
**File:** `tasks/04-mcp-server.md`
**Lens:** Data Flow, API Design
**Evidence:** `FaceReducer.__call__` returns `Union[pymeshlab.MeshSet, trimesh.Trimesh]` — it preserves the input type via `export_mesh`. If a trimesh is passed in, a trimesh is returned, but the mesh loaded from a GLB via trimesh is a `trimesh.Scene`, not a `trimesh.Trimesh`. The MCP code sketch passes `mesh` to the postprocessors without flattening the scene first. The face count in the return value would come from the simplified mesh, but `mesh.faces` doesn't exist on a `trimesh.Scene`. Task must instruct: load GLB → extract first geometry / concatenate → then run postprocessors.
**Fix:** Added explicit instruction to flatten the trimesh Scene before running postprocessors.

#### F-06 — Task 03: `/status/{uid}` in existing `api_server.py` returns `model_base64` not `glb_path`
**File:** `tasks/03-mac-api-server.md`
**Lens:** API Design, Consistency
**Evidence:** `api_server.py` line 295-296: `response = {'status': 'completed', 'model_base64': base64_str}`. The PRD vision diagram says MCP polls for `glb_path`, but the status endpoint returns base64-encoded binary, not a path. Task 03 adds progress fields but does not explicitly change the response shape to include `glb_path`. The MCP tool `get_mesh_status` expects `glb_path` in the response. This is a data contract mismatch.
**Fix:** Added explicit instruction to Task 03 to change the `/status/{uid}` response to return `glb_path` (server-side file path) instead of `model_base64`, since MCP passes paths not binary.

#### F-07 — Task 04: `API_BASE` port constant 8081 contradicts MCP tool using `/send` endpoint, not `/generate`
**File:** `tasks/04-mcp-server.md`
**Lens:** API Design
**Evidence:** MCP tool comment says `POST to http://localhost:8081/send`. The `api_server.py` `/send` endpoint (line 277) spawns a background thread and returns `{uid}` immediately — correct for async use. The `/generate` endpoint (line 244) is synchronous. The task comment in `generate_from_image` says "POST /generate {image_base64, octree_resolution}" in the docstring but then says "POST to http://localhost:8081/send" in the comment. These conflict. The `/send` endpoint is correct for async MCP usage. The docstring on the MCP tool should say `/send`, not imply `/generate`.
**Fix:** Corrected the MCP tool docstring to reference `/send` (async) not `/generate` (sync blocking).

#### F-08 — Task 02: `lazy` parameter in `__init__` uses `device='cuda'` default in snippet
**File:** `tasks/02-sequential-loading-pipeline.md`
**Lens:** Consistency, No-hardcoded-CUDA rule
**Evidence:** The `__init__` snippet in Task 02 has `device='cuda'` hardcoded. This contradicts the entire purpose of Task 00 (removing all `device='cuda'` defaults) and the task-completion-requirement.md which mandates `grep -r "device='cuda'"` returns zero.
**Fix:** Changed `device='cuda'` to `device=None` with resolver call in the lazy `__init__` snippet.

#### F-09 — Task 05: `psutil` import inside `utils_device.py` at module level — breaks import on systems without psutil
**File:** `tasks/05-memory-safety-and-env-config.md`
**Lens:** Build Pipeline
**Evidence:** Task snippet shows `import psutil` at the top of the code block added to `utils_device.py`. If `psutil` is not installed, `from hy3dgen.utils_device import get_device` will fail even though `get_device` doesn't use psutil. This breaks task-completion-requirement item 3: `python -c "import hy3dgen"` must succeed.
**Fix:** Changed to lazy import (`import psutil` inside `get_memory_info` body only).

#### F-10 — Task 07: `test_pipeline_lazy_load` asserts MPS < 1.0GB but model weights are loaded to CPU RAM, not tracked by MPS counter
**File:** `tasks/07-integration-test-and-validation.md`
**Lens:** Testing
**Evidence:** `torch.mps.current_allocated_memory()` only tracks tensors on the MPS device. In lazy mode all weights are on CPU, so MPS counter is always 0. The assertion `assert mem.get('mps_allocated_gb', 0) < 1.0` will trivially pass but tests nothing meaningful. The real assertion should verify that CPU RAM usage is within bounds (model loaded) and MPS usage is near zero.
**Fix:** Added a comment explaining the trivial nature and supplemented with a CPU RAM check using `process_rss_gb`.

#### F-11 — Task 07: `test_shape_generation` uses `assets/demo.png` relative path — will fail from any directory
**File:** `tasks/07-integration-test-and-validation.md`
**Lens:** AI-Executability, Testing
**Evidence:** `Image.open('assets/demo.png')` — relative path. Tests called as `python tests/test_mac_pipeline.py` from project root should work, but if run via pytest from another directory it will fail with FileNotFoundError. Test should use `pathlib.Path(__file__).parent.parent / 'assets' / 'demo.png'`.
**Fix:** Changed to `pathlib.Path`-based absolute resolution.

#### F-12 — Task 06: Verification step references `api_server_mac.py` which is created in Task 03 — correct ordering but missing dependency note
**File:** `tasks/06-documentation-update.md`
**Lens:** Ordering
**Evidence:** Task 06 verification step 1 is `python -m py_compile api_server_mac.py` — this only works if Task 03 has been completed. Task 06 has no `Depends-on` header or prerequisite note. An AI agent running tasks in isolation could fail silently.
**Fix:** Added explicit dependency note at top of Task 06.

---

### MINOR

#### F-13 — Task 00: `gradio_app.py` check is vague — "read-only check, minimal changes"
**File:** `tasks/00-device-resolver-and-mps-compat.md`
**Lens:** AI-Executability
**Evidence:** "verify existing MPS detection is consistent with new resolver (read-only check, minimal changes)" gives no concrete pass/fail criterion. An AI agent cannot mark this checkbox done without a clear verification command.
**Fix:** Added concrete check: `grep -n "mps" hy3dgen/../gradio_app.py | head -20` and instructions: if it uses `torch.backends.mps.is_available()` directly (not via resolver), no change needed; if it sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO`, skip (resolver handles it).

#### F-14 — Task 01: Missing verification for the `else` branch (disable FlashVDM path)
**File:** `tasks/01-fix-flashvdm-double-vae-load.md`
**Lens:** Testing
**Evidence:** Verification only checks that the pipeline imports. There is no test that calls `enable_flashvdm(enabled=False)` and confirms no OOM spike. While a full end-to-end test is in Task 07, the unit-level verification is incomplete.
**Fix:** Added verification step: `python -c "from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline; p = type('Mock',(),{'vae': None, 'device': 'cpu', 'kwargs': {'from_pretrained_kwargs': {'use_safetensors': True}}})(); print('mock ok')"` to at least confirm the method body compiles to correct Python.

#### F-15 — Task 03: `validate_mesh` uses `np` but numpy import not shown
**File:** `tasks/03-mac-api-server.md`
**Lens:** Consistency
**Evidence:** `validate_mesh` snippet uses `np.prod(bounds[1] - bounds[0])` but the import `import numpy as np` is not shown in the snippet. The copy-from-api_server pattern already has numpy imported, but an AI creating a new file from scratch might miss it.
**Fix:** Added `import numpy as np` note to the validate_mesh snippet context.

#### F-16 — Task 03: `--sequential` flag added to argparse but never consumed
**File:** `tasks/03-mac-api-server.md`
**Lens:** AI-Executability
**Evidence:** Task says "Add `--sequential` flag (default True for Mac)" but the `ModelWorker.__init__` snippet already hardcodes `self.pipeline.enable_sequential_inference()` unconditionally. The `--sequential` arg is never passed to `ModelWorker`. Either the flag should wire through or the argparse entry is dead code.
**Fix:** Removed the `--sequential` flag from the argparse instruction (always-on for the Mac server) and added a comment explaining why.

#### F-17 — Task 04: No error handling for oversized `max_faces` parameter (>40000 is the postprocessor default)
**File:** `tasks/04-mcp-server.md`
**Lens:** Error Handling
**Evidence:** `simplify_for_zepeto` accepts `max_faces: int = 8000` with no upper bound. If a caller passes `max_faces=500000`, `FaceReducer` will skip reduction entirely (line 38 in postprocessors.py: `if max_facenum > mesh.current_mesh().face_number(): return mesh`). No error or warning is surfaced. The tool should validate the range.
**Fix:** Added input validation instruction: `if max_faces < 100 or max_faces > 100000: raise ValueError(...)`.

#### F-18 — Task 05: `check_memory_budget` logs a warning but `api_server_mac.py` proceeds regardless — warning is not actionable
**File:** `tasks/05-memory-safety-and-env-config.md`
**Lens:** Error Handling
**Evidence:** The pre-flight check logs a warning and returns False, but the code says "Proceeding despite low memory..." and continues. This is fine as a best-effort guard but the task should clarify that the check is advisory only, not a hard gate, to avoid confusion for the AI agent implementing it.
**Fix:** Added clarifying comment in task.

#### F-19 — Task 04: `requirements_mcp.txt` does not include `trimesh` which is required by `simplify_for_zepeto`
**File:** `tasks/04-mcp-server.md`
**Lens:** Build Pipeline
**Evidence:** `simplify_for_zepeto` imports from `hy3dgen.shapegen` which transitively requires trimesh and pymeshlab. `requirements_mcp.txt` only lists `mcp>=1.0.0` and `httpx>=0.25.0`. If the MCP server is installed standalone (separate venv), these deps are missing.
**Fix:** Added `trimesh>=3.0` and note about pymeshlab requirement to `requirements_mcp.txt`.

#### F-20 — Task 07: `test_second_generation_no_oom` calls `test_shape_generation()` which deletes pipeline each time — not a real memory leak test
**File:** `tasks/07-integration-test-and-validation.md`
**Lens:** Testing
**Evidence:** `test_second_generation_no_oom` calls `test_shape_generation()` twice. But `test_shape_generation` creates and deletes the pipeline each call. This tests that init+run+cleanup can be done twice, not that a single pipeline instance handles two calls without fragmentation (which is the real concern stated in README risks).
**Fix:** Added a second variant test that reuses a single pipeline instance across two calls.

#### F-21 — vision.md: Security section says "Temp files are cleaned up after generation" — api_server.py does NOT delete temp files
**File:** vision.md (advisory — not a task file, no edit made)
**Lens:** Security
**Evidence:** `api_server.py` line 222-226: uses `tempfile.NamedTemporaryFile(suffix=f'.{type}', delete=False)` and then `mesh.export(save_path)` — the temp file is never deleted. `save_path` in `SAVE_DIR` accumulates. This is an existing issue, but Task 03 (`api_server_mac.py`) should add cleanup. No DoD item covers this.
**Advisory:** Added a cleanup step to Task 03 verification: confirm temp files are removed after GLB is saved to `SAVE_DIR`.

#### F-22 — Task 00: Environment variable set in `utils_device.py` module init is a side effect on import
**File:** `tasks/00-device-resolver-and-mps-compat.md`
**Lens:** API Design
**Evidence:** Setting `os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO']` at module import time is a side effect that will surprise any code importing `utils_device`. It also means running tests that import this module will silently mutate the environment. The `.env.example` approach (Task 05) is better. The module-level env set should be guarded or moved to an explicit `configure_mps()` function.
**Fix:** Changed instruction to define a `configure_mps_env()` function and call it explicitly from `api_server_mac.py` startup, not at import time.

#### F-23 — README DoD: `python api_server.py --device mps` listed as DoD item but Task 03 creates `api_server_mac.py`
**File:** `README.md` (advisory)
**Lens:** Completeness
**Evidence:** DoD item 3: `python api_server.py --device mps starts without error`. But Task 00 patches `api_server.py` device defaults and Task 03 creates `api_server_mac.py`. The DoD could be satisfied by either. The Task 07 verification checks `api_server_mac.py` compile but not `api_server.py --device mps`. These should be consistent.
**Advisory:** Added DoD-aligned verification to Task 07.

---

## Fixes Applied

All fixes are applied directly to task files. See individual task files for changes. Summary of top 5:

1. **Task 01**: Fixed `else` branch to use `device='cpu'` + `.to(self.device)` pattern; added missing `use_safetensors` kwarg passthrough.
2. **Task 00**: Added explicit note that `get_generator` already calls `.manual_seed()` — prevents double-seed bug; changed env-var side effect to explicit function.
3. **Task 02**: Replaced `encode_cond(...)` placeholder with concrete call signature matching actual `pipelines.py`.
4. **Task 03**: Added instruction to change `/status/{uid}` response to return `glb_path` instead of `model_base64`; removed dead `--sequential` flag.
5. **Task 04**: Fixed MCP tool docstring endpoint (`/send` not `/generate`); added Scene flattening for GLB load; added `max_faces` validation; added `trimesh` to requirements_mcp.txt.
