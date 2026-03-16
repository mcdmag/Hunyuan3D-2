#!/bin/bash
# Hunyuan3D-2 Local API Server for Apple Silicon (M4)
# Serves shape generation (1.1B turbo) + texture painting (1.3B turbo)
# Connects to BlenderMCP at http://localhost:8081

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"

export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

exec python3 "$SCRIPT_DIR/api_server.py" \
    --host 0.0.0.0 \
    --port 8081 \
    --model_path tencent/Hunyuan3D-2 \
    --subfolder hunyuan3d-dit-v2-0-turbo \
    --limit-model-concurrency 1 \
    "$@"
