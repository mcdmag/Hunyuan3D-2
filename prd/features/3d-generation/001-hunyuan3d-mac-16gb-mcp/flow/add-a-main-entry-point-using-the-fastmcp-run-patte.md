# Add a `main()` entry point using the **FastMCP** run pattern. Do NOT manually wire `stdio_server` — that is the low-level pattern:

Entry point.

```mermaid
flowchart LR
    A[__main__] --> B[mcp.run]
```
