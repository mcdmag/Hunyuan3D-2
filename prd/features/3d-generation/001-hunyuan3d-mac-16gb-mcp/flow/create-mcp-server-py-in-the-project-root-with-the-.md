# Create `mcp_server.py` in the project root with the following MCP tools using the `mcp` Python SDK:

MCP server is a thin orchestration layer between Claude Code and the HTTP inference server.

```mermaid
flowchart TD
    CC[Claude Code] -->|generate_from_image| MCP[MCP Server]
    MCP -->|POST /send| HTTP[HTTP Server :8081]
    CC -->|get_mesh_status| MCP
    MCP -->|GET /status/uid| HTTP
    CC -->|simplify_for_zepeto| MCP
    MCP -->|local postprocessors| GLB[Simplified GLB]
    HTTP -->|GLB file on disk| MCP
```
