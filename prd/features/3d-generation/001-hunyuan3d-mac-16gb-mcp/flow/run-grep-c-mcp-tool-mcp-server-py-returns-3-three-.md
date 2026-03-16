# Run `grep -c '@mcp.tool' mcp_server.py` — returns 3 (three tools defined; the variable is `mcp = FastMCP(...)`, so the decorator is `@mcp.tool()`)

Tool count.

```mermaid
flowchart LR
    A[grep @mcp.tool] --> B[3 tools]
```
