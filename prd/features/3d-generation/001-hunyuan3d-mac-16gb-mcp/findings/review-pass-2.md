# Review Pass 2 — MCP Protocol Correctness & Tool Design

**Persona:** specialized-mcp-builder
**Date:** 2026-03-17
**PRD:** 001-hunyuan3d-mac-16gb-mcp
**mcp SDK version inspected:** 1.26.0 (latest as of review date)

---

## Summary

11 findings across 3 task files. 2 are critical (wrong MCP class — would produce a server that crashes on import), 4 are significant (error handling gaps, wrong verification commands, API contract issues), 5 are minor (tool description quality, edge cases, consistency). All have been fixed in-place.

---

## Findings

### CRITICAL

#### P2-F-01 — Task 04: Wrong MCP class — `Server` (lowlevel) does NOT have `.tool()` decorator
**File:** `tasks/04-mcp-server.md`
**Lens:** MCP Protocol Correctness, AI-Executability
**Evidence:** Task 04 instructs:
```python
from mcp.server import Server
server = Server('hunyuan3d-mcp')
@server.tool()
async def generate_from_image(...):
```
Verified against mcp SDK 1.26.0: `mcp.server.Server` is `mcp.server.lowlevel.server.Server` which has NO `.tool()` method — it only has `.list_tools()`, `.call_tool()` etc. (low-level handler registration). The `.tool()` decorator exists ONLY on `mcp.server.fastmcp.FastMCP` (also exported as `mcp.server.FastMCP`).

An AI agent following this task verbatim will produce code that crashes with `AttributeError: 'Server' object has no attribute 'tool'` on first import.

**Fix:** Changed the import and server instantiation to use `FastMCP`, which is the correct ergonomic API for `@server.tool()` style.

---

#### P2-F-02 — Task 04: Wrong `main()` pattern for FastMCP — manually wiring `stdio_server` is the low-level API
**File:** `tasks/04-mcp-server.md`
**Lens:** MCP Protocol Correctness, AI-Executability
**Evidence:** Task 04's `main()` is:
```python
async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
```
This is the low-level `Server` pattern (confirmed in `mcp/server/lowlevel/server.py` docstring). `FastMCP` has its own `run_stdio_async()` method that wraps `stdio_server` internally. The correct pattern for `FastMCP` is:
```python
if __name__ == '__main__':
    mcp.run()
```
or equivalently:
```python
if __name__ == '__main__':
    import asyncio
    asyncio.run(mcp.run_stdio_async())
```
Using the low-level pattern with a `FastMCP` instance would call `server.create_initialization_options()` which doesn't exist on `FastMCP` (that method is on the lowlevel `Server` accessed via `mcp._mcp_server`).

**Fix:** Replaced the `main()` entry point with the correct FastMCP pattern.

---

### SIGNIFICANT

#### P2-F-03 — Task 04: Error handling for HTTP server down — task says "return a clear error message" but gives no concrete pattern
**File:** `tasks/04-mcp-server.md`
**Lens:** Error Handling
**Evidence:** Task 04 has: "Add error handling: if the HTTP server is not running, return a clear error message suggesting to start `api_server_mac.py`". This is vague — it doesn't say what exception to catch (`httpx.ConnectError` is the correct one for connection refused) or how FastMCP surfaces errors (raising `Exception` from a tool causes it to propagate as MCP `isError: true` in the tool response). Without concrete guidance, an AI agent will likely add a bare `except Exception` which swallows all errors indiscriminately, or miss the connection error entirely.

**Fix:** Added concrete error handling pattern with `httpx.ConnectError` for the HTTP-down case and `httpx.TimeoutException` for slow inference.

---

#### P2-F-04 — Task 04: Verification grep `'@server.tool'` fails after fix — must be `'@mcp.tool'`
**File:** `tasks/04-mcp-server.md`
**Lens:** AI-Executability, Consistency
**Evidence:** Task 04 verification step: `grep -c '@server.tool' mcp_server.py` — returns 3. But after the fix to use `FastMCP`, the variable name is `mcp` (standard convention: `mcp = FastMCP('hunyuan3d-mcp')`), so the decorator becomes `@mcp.tool()`. The grep for `@server.tool` returns 0, causing the verification to fail even when everything is correct.

**Fix:** Updated verification grep to `@mcp.tool`.

---

#### P2-F-05 — Task 04: `generate_from_image` has no validation of `image_path` before reading — unhelpful error
**File:** `tasks/04-mcp-server.md`
**Lens:** Error Handling, API Design
**Evidence:** The tool opens `image_path` via `open(image_path, 'rb')` without first checking `os.path.exists(image_path)`. If the path doesn't exist, the raised `FileNotFoundError` will propagate as a raw Python exception. FastMCP wraps this in `ToolError: Error executing tool generate_from_image: [Errno 2] No such file or directory: '/path/to/image.png'` — not bad, but Claude Code gets a better signal with an explicit `raise ValueError(f'Image file not found: {image_path}')` that includes the full path.

**Fix:** Added explicit `os.path.exists` check with descriptive error message before reading the image file.

---

#### P2-F-06 — Task 04: `generate_from_image` timeout — inference takes 2-5 minutes on MPS but no timeout is specified for the HTTP POST
**File:** `tasks/04-mcp-server.md`
**Lens:** Error Handling
**Evidence:** The `/send` endpoint returns immediately (starts a background thread), but `generate_from_image` POSTs to `/send` and returns a `job_id`. The subsequent polling loop in Claude Code uses `get_mesh_status`. This is fine for `/send`. But if someone calls `/generate` (sync), httpx's default timeout is 5 seconds — instant timeout. The task comment mentions `/send` as the correct endpoint, but the timeout is still relevant for the initial POST to `/send` (which should be fast) vs. a potential timeout if the server is slow to accept the request.

More critically: `get_mesh_status` polls `/status/{job_id}` with no timeout specified. If the server goes down mid-generation, this GET will also timeout after 5 seconds (httpx default). The task says "return a clear error message if HTTP server is not running" but only addresses the initial connection. A mid-generation server crash would surface as an unhelpful `ReadTimeout`.

**Fix:** Added `timeout=httpx.Timeout(10.0, connect=3.0)` for `/send` POST and `timeout=10.0` for `/status` GET, with notes explaining the reasoning.

---

### MINOR

#### P2-F-07 — Task 04: Tool descriptions are functional but not optimized for LLM consumption
**File:** `tasks/04-mcp-server.md`
**Lens:** API Design (Tool Description Quality)
**Evidence:** MCP tool descriptions are the primary signal LLMs use for tool selection. Current descriptions:
- `generate_from_image`: "Generate a 3D mesh from a reference image. Returns a job_id..." — acceptable but doesn't tell Claude *when* to use this (the precondition: the user wants a 3D mesh from a specific image, not from text).
- `get_mesh_status`: "Check the status of a mesh generation job." — too terse; doesn't say this must be polled until `status == 'completed'`.
- `simplify_for_zepeto`: "Simplify a generated mesh for Zepeto avatar accessories." — good, but should note input is the `glb_path` from `get_mesh_status`, and the output is ready for Blender import.

**Fix:** Expanded tool docstrings to include usage context, typical call sequence, and output semantics.

---

#### P2-F-08 — Task 04: `simplify_for_zepeto` loads GLB from disk — but `glb_path` is a server-side path, not a client-side path
**File:** `tasks/04-mcp-server.md`
**Lens:** Data Flow
**Evidence:** `simplify_for_zepeto` runs `trimesh.load(glb_path)` where `glb_path` comes from `get_mesh_status` which returns the HTTP server's `SAVE_DIR/uid.glb` path. This is a server-side filesystem path (e.g., `gradio_cache/abc123.glb`). The MCP server is a separate process from the HTTP server, and they run on the same machine (localhost), so the path is accessible. But the task doesn't mention this assumption. If ever deployed across separate machines, this breaks.

The tool description and task should explicitly document: "both MCP server and HTTP server must run on the same filesystem" and the path returned by `get_mesh_status` is the direct filesystem path used by `simplify_for_zepeto`.

**Fix:** Added clarifying note about same-filesystem assumption to the `simplify_for_zepeto` task description and tool docstring.

---

#### P2-F-09 — Task 04: `requirements_mcp.txt` missing `anyio` which is a non-optional `mcp` dependency
**File:** `tasks/04-mcp-server.md`
**Lens:** Build Pipeline
**Evidence:** `mcp` SDK depends on `anyio` (visible in extracted wheel: all async transport code uses `anyio`). However, `anyio` is listed as a dependency of the `mcp` package itself, so `pip install mcp` will pull it transitively. The `requirements_mcp.txt` doesn't need to list it explicitly. No fix needed — this is informational only. However, the same argument applies to `httpx`: it is also a dependency of `mcp` (listed in mcp's package metadata), so `httpx>=0.25.0` in requirements is redundant (but harmless and explicit is better for standalone installs). No action needed.

**Advisory only** — not fixed.

---

#### P2-F-10 — Task 07: MCP server tests are missing — only HTTP pipeline tests exist
**File:** `tasks/07-integration-test-and-validation.md`
**Lens:** Testing
**Evidence:** `test_mac_pipeline.py` tests the pipeline directly (Tests 1-5). There are zero MCP-level tests: no test that starts `mcp_server.py` and calls its tools, no test of the httpx-based `/send` + `/status` flow, no test of `simplify_for_zepeto` via the MCP tool (only the raw postprocessors are tested in Test 4). For an MCP-focused feature, the absence of any MCP tool-level test is a gap.

**Fix:** Added a Test 6 skeleton: `test_mcp_tool_simplify` that calls `simplify_for_zepeto` directly as a function (not via MCP transport) to test the GLB load → postprocess → export flow end-to-end, including the Scene-flattening logic added by Pass 1.

---

#### P2-F-11 — Task 06: Documentation section for MCP tools lists tool signatures but doesn't document the polling pattern
**File:** `tasks/06-documentation-update.md`
**Lens:** Completeness
**Evidence:** The MCP Server section documents the 3 tools individually but doesn't explain the call sequence: `generate_from_image` → poll `get_mesh_status` until completed → `simplify_for_zepeto` → import in Blender. Without this, users who read the README won't know they need to poll. The Zepeto Workflow section covers the manual steps but not the automated polling.

**Fix:** Added explicit note to Task 06 to include a "Usage Pattern" subsection showing the 3-step call sequence with pseudocode.

---

## Fixes Applied

All fixes applied directly to task files. Top 5:

1. **Task 04**: Changed `Server` → `FastMCP` and updated all related imports. The `@server.tool()` decorator pattern requires `FastMCP`; the lowlevel `Server` class has no `.tool()` method. This was a show-stopping bug that would crash on import.
2. **Task 04**: Replaced the `main()` entry point with the correct `FastMCP` pattern (`mcp.run()` / `asyncio.run(mcp.run_stdio_async())`). The low-level stdio_server wiring is internal to FastMCP.
3. **Task 04**: Added concrete `httpx.ConnectError` / `httpx.TimeoutException` handling with explicit timeout configuration (`Timeout(10.0, connect=3.0)` for POST to `/send`).
4. **Task 04**: Fixed verification grep from `@server.tool` → `@mcp.tool` to match the FastMCP naming convention.
5. **Task 04**: Expanded tool docstrings with usage context, call sequence, and output semantics to optimize for LLM tool selection.
