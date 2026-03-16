# Use the `mcp` Python SDK (install via `pip install mcp`). Use **`FastMCP`** — NOT the low-level `Server` class. The `.tool()` decorator is only available on `FastMCP`. Server setup:

FastMCP setup.

```mermaid
flowchart LR
    A[FastMCP] --> B[@mcp.tool]
```
