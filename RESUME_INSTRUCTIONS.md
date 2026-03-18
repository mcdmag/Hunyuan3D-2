# Hunyuan3D-2 Setup — Resume Instructions (Cloud Migration)

## Current Status (2026-03-18)

### What's Fully Working Locally
- Full Hunyuan3D-2 pipeline: image → 3D shape → textured mesh
- Shape generation: ~70s on RTX 3080 (10GB)
- Texture generation: ~20min on RTX 3080 (CPU offloading due to VRAM)
- Blender 5.1 + BlenderMCP addon installed and connected
- All models cached (~34GB in `~/.cache/huggingface/`)
- CUDA Toolkit 12.4 installed, C++ extensions built
- Generated outputs: `demo_textured.glb`, `baby_laughing.glb`, `baby_single.glb`

### What Needs Cloud GPU
- Text-to-3D (HunyuanDiT text-to-image → Hunyuan3D shape → texture) — too slow on 10GB
- Better quality: FLUX/SDXL for reference images feeding into Hunyuan3D
- Real-time API server (all models preloaded in VRAM)

---

## Cloud Setup Plan

### Target: Vast.ai RTX PRO 6000 (96GB VRAM) ~$0.80/hr

**Docker template:** `vastai/pytorch:2.6.1-cuda12.4.1-devel-ubuntu22.04-py3.12`

### Steps to Set Up Cloud Server

#### 1. Rent the GPU Instance
```bash
# Install vast CLI
pip install vastai

# Set API key
vastai set api-key YOUR_API_KEY

# Search for RTX PRO 6000 or similar high-VRAM GPU
vastai search offers 'gpu_ram >= 48 reliability > 0.95 dph < 1.0 cuda_vers >= 12.4'

# Rent instance (use the ID from search results)
vastai create instance INSTANCE_ID --image vastai/pytorch:2.6.1-cuda12.4.1-devel-ubuntu22.04-py3.12 --ssh --disk 100
```

#### 2. SSH In and Install Hunyuan3D-2
```bash
# Clone repo
git clone https://github.com/Tencent/Hunyuan3D-2.git
cd Hunyuan3D-2

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Build CUDA extensions
cd hy3dgen/texgen/custom_rasterizer && pip install -e . && cd ../../..
cd hy3dgen/texgen/differentiable_renderer && pip install -e . && cd ../../..

# Download all models (do this once, they cache)
python -c "
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline
from hy3dgen.text2image import HunyuanDiTPipeline

# Shape model
Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2', subfolder='hunyuan3d-dit-v2-0', variant='fp16')
# Texture model
Hunyuan3DPaintPipeline.from_pretrained('tencent/Hunyuan3D-2', subfolder='hunyuan3d-paint-v2-0')
# Text-to-image model
HunyuanDiTPipeline('Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled', device='cuda')
print('All models downloaded!')
"
```

#### 3. Start the API Server
```bash
# api_server.py has been modified — use the version from this repo
# It uses hunyuan3d-dit-v2-0 (full model) and hunyuan3d-paint-v2-0 (non-turbo)
python api_server.py --model_path tencent/Hunyuan3D-2 --enable_tex --port 8081
```

#### 4. Connect Blender MCP Remotely
In Blender's BlenderMCP panel, set API URL to:
```
http://CLOUD_SERVER_IP:8081
```

Or set up SSH tunnel:
```bash
ssh -L 8081:localhost:8081 root@CLOUD_SERVER_IP -p SSH_PORT
```
Then use `http://localhost:8081` in Blender.

---

## Key Files Modified from Upstream

### `api_server.py` — Changes:
- Line 150: `subfolder='hunyuan3d-dit-v2-0'` (was `hunyuan3d-dit-v2-mini-turbo`)
- Line 162: Added `variant='fp16'`
- Line 171-172: Texture uses `subfolder='hunyuan3d-paint-v2-0'` (was turbo)
- Text-to-image pipeline (`pipeline_t2i`) is commented out locally (enable on cloud)

### Blender MCP Setup:
- Addon installed in Blender 5.1: `addon.py` from `libs/blender-mcp/`
- Claude Code MCP: `claude mcp add blender uvx blender-mcp`
- Blender 2.93 is too old (Python 3.9, needs 3.10+ for match statements)

---

## Quick Reference

| Item | Value |
|------|-------|
| Python | 3.12 |
| PyTorch | 2.6.0+cu124 |
| CUDA Toolkit | 12.4 (must match PyTorch!) |
| Shape model | `tencent/Hunyuan3D-2` subfolder `hunyuan3d-dit-v2-0` |
| Texture model | `tencent/Hunyuan3D-2` subfolder `hunyuan3d-paint-v2-0` |
| Text-to-image | `Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled` |
| Blender | 5.1 (NOT 2.93) |
| BlenderMCP | `uvx blender-mcp` |
| Model cache | `~/.cache/huggingface/hub/` |
| API server port | 8081 (default) |

## Generated Outputs
- `demo_textured.glb` — Penguin mascot (good quality, textured)
- `baby_laughing.glb` — Two children from stock photo (distorted)
- `baby_single.glb` — Single baby on float (better, still imperfect)
- `baby_single_untextured.glb` — Same without texture
- `baby_laughing_untextured.glb` — Untextured backup

## Lessons Learned
1. **Always check CUDA Toolkit version matches PyTorch** before installing
2. **Single subject, clean background** images produce best 3D results
3. **Real photos of humans** → poor 3D quality; stylized/cartoon illustrations work much better
4. **10GB VRAM** can run the pipeline but requires sequential model loading (slow)
5. **Text-to-3D** needs the HunyuanDiT model (~8GB) which doesn't fit alongside other models on 10GB
6. **Blender MCP addon** times out on long generations — call API directly for reliability
7. **Port reuse on Windows** — use different ports if previous server crashed (TIME_WAIT)
8. **Never use `taskkill /F /IM python.exe /T`** — it kills Claude Code's bash shell too
