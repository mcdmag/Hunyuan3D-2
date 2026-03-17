# Hunyuan3D MCP Server — AI Agent Guide

This document tells an AI agent (Claude Code) how to use the Hunyuan3D MCP tools to generate 3D models from text or images and import them into Blender.

---

## Architecture

```
User prompt → Claude Code → MCP Server (mcp_server.py)
                                 │
                                 ├─ generate_from_text ──→ fal.ai GPU cloud ──→ textured GLB
                                 ├─ generate_from_image ─→ fal.ai GPU cloud ──→ textured GLB
                                 ├─ simplify_for_zepeto ─→ local CPU ──────────→ decimated GLB
                                 └─ import_to_blender ──→ BlenderMCP socket ──→ Blender viewport
```

- **No local GPU needed.** All inference runs on fal.ai's cloud GPUs via Hunyuan3D v3.1 Pro.
- **Zero model downloads.** The MCP server is a thin API client (~200 lines).
- **Blender integration** via BlenderMCP addon (TCP socket on port 9876).

---

## Prerequisites

### 1. MCP Server Registration

Add to `~/.claude/settings.json` (or the project's `.claude/settings.json`):

```json
{
  "mcpServers": {
    "hunyuan3d": {
      "command": "python",
      "args": ["/Users/mmagsuci/repo/zepeto-clone/libs/Hunyuan3D-2/mcp_server.py"],
      "env": {
        "FAL_KEY": "<your-fal-api-key>"
      }
    }
  }
}
```

### 2. Python Dependencies

```bash
pip install fal-client python-dotenv mcp httpx trimesh
```

### 3. BlenderMCP (for Blender import)

- Install the BlenderMCP addon in Blender
- Enable it in the sidebar (View3D > Sidebar > BlenderMCP)
- Click "Connect to MCP server" — it listens on port 9876
- Blender must be open and BlenderMCP must show "Running on port 9876"

---

## Available Tools

### `generate_from_text`

Generate a fully textured 3D GLB model from a text description.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `prompt` | string | Yes | Text description of the 3D object to generate |

**Returns:**
```json
{
  "glb_path": "/abs/path/to/generated_meshes/prompt_slug_1234567890.glb",
  "glb_size_mb": 33.4,
  "thumbnail_path": "/abs/path/to/generated_meshes/prompt_slug_1234567890_thumb.png",
  "texture_path": "/abs/path/to/generated_meshes/prompt_slug_1234567890_texture.png",
  "generation_seconds": 123.7
}
```

**Behavior:**
- Calls `fal-ai/hunyuan-3d/v3.1/pro/text-to-3d` API
- Takes 1-3 minutes depending on queue
- Output is a high-poly textured GLB (typically 300K+ vertices, 500K+ faces, 20-40MB)
- Also downloads a thumbnail PNG and texture map PNG
- Files are saved to `generated_meshes/` directory

**Prompt tips for best results:**
- Be specific about shape and details: "A medieval knight's helmet with ornate gold filigree and a red plume"
- Mention material/style: "metallic", "wooden", "cartoon style", "realistic"
- Specify what it is, not what it's doing: "A dragon" not "A dragon flying"
- Single objects work best — avoid complex multi-object scenes

---

### `generate_from_image`

Generate a fully textured 3D GLB model from a reference image.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `image_path` | string | Yes | Absolute path to a reference image file (PNG, JPG) |

**Returns:** Same structure as `generate_from_text`.

**Behavior:**
- Uploads the image to fal.ai, then calls `fal-ai/hunyuan-3d/v3.1/pro/image-to-3d`
- Takes 1-3 minutes
- The image should be a clear view of the object, ideally:
  - Front-facing or 3/4 view
  - White or transparent background
  - Single object, well-lit, no occlusion
  - PNG with transparency works best

**When to use image vs text:**
- Use **image** when: user provides a reference image, concept art, or photo of an existing object
- Use **text** when: user describes something from imagination, or no reference exists

---

### `simplify_for_zepeto`

Reduce mesh polygon count for Zepeto avatar accessories/props.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `glb_path` | string | Yes | — | Path to a GLB file (from generate_from_text/image) |
| `max_faces` | int | No | 8000 | Target maximum face count |

**Returns:**
```json
{
  "simplified_glb_path": "/abs/path/to/generated_meshes/model_zepeto.glb",
  "face_count": 7982,
  "vertex_count": 4123
}
```

**Behavior:**
- Runs locally on CPU (no API call)
- Pipeline: FloaterRemover → DegenerateFaceRemover → FaceReducer
- Removes floating artifacts, degenerate faces, then decimates to target poly count
- Output file is saved next to the input with `_zepeto` suffix
- Typical Zepeto poly budgets: 8,000 faces for accessories, 15,000 for clothing

**When to use:**
- Always use before importing into Zepeto Studio
- Use when the generated mesh is too heavy for real-time rendering
- The raw output from fal.ai is typically 300K-500K faces — far too many for Zepeto

---

### `import_to_blender`

Import a GLB file into Blender's 3D viewport.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `glb_path` | string | Yes | — | Path to a GLB file |
| `blender_mcp_port` | int | No | 9876 | BlenderMCP socket port |

**Returns:**
```json
{
  "status": "success",
  "message": "Imported 1 objects, 307095 verts, 499720 faces"
}
```

**Behavior:**
- Connects to BlenderMCP addon via TCP socket
- Clears the current Blender scene (deletes all objects)
- Imports the GLB file
- Sets viewport to Material Preview mode (shows textures)
- Frames the imported object in the viewport
- Requires Blender to be open with BlenderMCP running

**Error handling:**
- If Blender is not open or BlenderMCP is not running, returns connection error
- If the GLB file doesn't exist, raises ValueError

---

## Common Workflows

### Workflow 1: Text to Blender (most common)

When the user says something like "make me a 3D sword" or "generate a spaceship":

```
1. generate_from_text(prompt="a detailed medieval sword with leather-wrapped handle")
2. import_to_blender(glb_path=result['glb_path'])
```

Tell the user the generation time and model stats after step 1.
After step 2, tell them to check Blender.

### Workflow 2: Image to Blender

When the user provides an image path or says "turn this into 3D":

```
1. generate_from_image(image_path="/path/to/reference.png")
2. import_to_blender(glb_path=result['glb_path'])
```

### Workflow 3: Generate for Zepeto

When the user mentions Zepeto, avatar accessories, or low-poly requirements:

```
1. generate_from_text(prompt="a cute cat ear headband accessory")
2. simplify_for_zepeto(glb_path=result['glb_path'], max_faces=8000)
3. import_to_blender(glb_path=result['simplified_glb_path'])
```

Always simplify before Blender import for Zepeto workflow — the raw mesh is too heavy.

### Workflow 4: Batch Generation

When the user wants multiple models:

```
# Generate each sequentially (fal.ai handles one at a time per key)
for prompt in prompts:
    result = generate_from_text(prompt=prompt)
    # Don't import each to Blender — just collect paths
    paths.append(result['glb_path'])

# Import the best one to Blender
import_to_blender(glb_path=paths[0])
```

### Workflow 5: Preview Then Refine

When the user wants to iterate:

```
1. generate_from_text(prompt="a robot") → show thumbnail_path to user
2. User says "make it more mechanical looking"
3. generate_from_text(prompt="a mechanical industrial robot with exposed gears and hydraulic pistons")
4. import_to_blender(glb_path=result['glb_path'])
```

Use the thumbnail to get feedback before importing to Blender.

---

## Decision Guide

| User says... | Action |
|-------------|--------|
| "make a 3D [thing]" | `generate_from_text` → `import_to_blender` |
| "turn this image into 3D" | `generate_from_image` → `import_to_blender` |
| "for Zepeto" / "low poly" | add `simplify_for_zepeto` between generate and import |
| "show me first" / "preview" | generate, then show `thumbnail_path` before importing |
| "just the file" / "don't import" | generate only, return the `glb_path` |
| "put it in Blender" | `import_to_blender` with existing glb_path |
| "simplify this mesh" | `simplify_for_zepeto` on an existing glb_path |

---

## Output Files

All generated files are saved to:
```
/Users/mmagsuci/repo/zepeto-clone/libs/Hunyuan3D-2/generated_meshes/
```

File naming pattern:
- `{slug}_{timestamp}.glb` — main textured 3D model
- `{slug}_{timestamp}_thumb.png` — thumbnail preview
- `{slug}_{timestamp}_texture.png` — UV texture map
- `{slug}_{timestamp}_zepeto.glb` — simplified version for Zepeto

---

## Limitations

- **Generation time:** 1-3 minutes per model (fal.ai cloud processing)
- **Cost:** fal.ai charges per generation (a few cents each via pay-as-you-go)
- **Single object:** Best results with single objects, not complex scenes
- **No animation:** Output is static mesh only, no rigging or animation
- **Blender required:** `import_to_blender` needs Blender open with BlenderMCP running
- **No editing:** Cannot modify a generated mesh — regenerate with a better prompt instead
- **Texture quality:** Text-to-3D texture is good but not photorealistic — image-to-3D preserves more detail from the reference

---

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| `MissingCredentialsError` | FAL_KEY not set | Check `.env` file or MCP server env config |
| `import_to_blender` connection refused | BlenderMCP not running | Open Blender, enable BlenderMCP addon, click Connect |
| Generation takes 5+ minutes | fal.ai queue busy | Wait — it will complete. Check fal.ai dashboard for status |
| Empty/broken GLB | Bad prompt or image | Try a clearer prompt or better reference image |
| `simplify_for_zepeto` import error | pymeshlab not installed | `pip install pymeshlab` |
