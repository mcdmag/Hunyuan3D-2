# Add `requirements_mcp.txt` with: `mcp>=1.0.0`, `httpx>=0.25.0`, `trimesh>=3.0`. Note: `pymeshlab` is also required transitively (used by `FloaterRemover`, `DegenerateFaceRemover`, `FaceReducer`). Add a comment in the requirements file: `# pymeshlab must be installed separately — see main requirements.txt`

Requirements.

```mermaid
flowchart LR
    A[requirements_mcp.txt] --> B[mcp + httpx + trimesh]
```
