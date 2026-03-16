"""
Mac-optimized API server for Hunyuan3D-2mini with sequential model loading.
Designed for 16GB Apple Silicon Macs using MPS backend.
"""
import argparse
import asyncio
import base64
import logging
import logging.handlers
import os
import sys
import tempfile
import threading
import traceback
import uuid
from io import BytesIO

import numpy as np
import torch
import trimesh
import uvicorn
from PIL import Image
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover, FaceReducer
from hy3dgen.utils_device import get_device, empty_cache, get_generator, configure_mps_env, check_memory_budget, get_memory_info

LOGDIR = '.'
SAVE_DIR = 'gradio_cache'

server_error_msg = "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**"

handler = None


def build_logger(logger_name, logger_filename):
    global handler
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)
    logging.getLogger().handlers[0].setFormatter(formatter)

    stdout_logger = logging.getLogger("stdout")
    stdout_logger.setLevel(logging.INFO)
    sl = StreamToLogger(stdout_logger, logging.INFO)
    sys.stdout = sl

    stderr_logger = logging.getLogger("stderr")
    stderr_logger.setLevel(logging.ERROR)
    sl = StreamToLogger(stderr_logger, logging.ERROR)
    sys.stderr = sl

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    if handler is None:
        os.makedirs(LOGDIR, exist_ok=True)
        filename = os.path.join(LOGDIR, logger_filename)
        handler = logging.handlers.TimedRotatingFileHandler(
            filename, when='D', utc=True, encoding='UTF-8')
        handler.setFormatter(formatter)
        for name, item in logging.root.manager.loggerDict.items():
            if isinstance(item, logging.Logger):
                item.addHandler(handler)

    return logger


class StreamToLogger(object):
    def __init__(self, logger, log_level=logging.INFO):
        self.terminal = sys.stdout
        self.logger = logger
        self.log_level = log_level
        self.linebuf = ''

    def __getattr__(self, attr):
        return getattr(self.terminal, attr)

    def write(self, buf):
        temp_linebuf = self.linebuf + buf
        self.linebuf = ''
        for line in temp_linebuf.splitlines(True):
            if line[-1] == '\n':
                self.logger.log(self.log_level, line.rstrip())
            else:
                self.linebuf += line

    def flush(self):
        if self.linebuf != '':
            self.logger.log(self.log_level, self.linebuf.rstrip())
        self.linebuf = ''


os.makedirs(SAVE_DIR, exist_ok=True)
worker_id = str(uuid.uuid4())[:6]
logger = build_logger("controller", f"{SAVE_DIR}/controller.log")

# Progress tracking for async jobs
job_progress = {}


def load_image_from_base64(image):
    return Image.open(BytesIO(base64.b64decode(image)))


def validate_mesh(mesh):
    """Validate that generated mesh is not degenerate."""
    if mesh is None:
        raise ValueError('Generation produced no mesh')
    if hasattr(mesh, 'vertices') and len(mesh.vertices) < 100:
        raise ValueError(f'Degenerate mesh: only {len(mesh.vertices)} vertices')
    bounds = mesh.bounds if hasattr(mesh, 'bounds') else None
    if bounds is not None:
        volume = np.prod(bounds[1] - bounds[0])
        if volume < 1e-10:
            raise ValueError('Degenerate mesh: zero-volume bounding box')
    return mesh


class ModelWorker:
    def __init__(self,
                 model_path='tencent/Hunyuan3D-2mini',
                 subfolder='hunyuan3d-dit-v2-mini-turbo',
                 device=None):
        self.model_path = model_path
        self.worker_id = worker_id
        self.device = device or get_device()
        logger.info(f"Loading the model {model_path} on worker {worker_id} (device={self.device})...")

        self.rembg = BackgroundRemover()
        self.pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_path,
            subfolder=subfolder,
            use_safetensors=True,
            device=self.device,
            lazy=True,
        )
        self.pipeline.enable_flashvdm(mc_algo='mc')
        self.pipeline.enable_sequential_inference()
        logger.info("Pipeline loaded with sequential inference enabled.")

    @torch.inference_mode()
    def generate(self, uid, params):
        # Pre-flight memory check
        if not check_memory_budget(required_gb=5.0):
            logger.warning('Low memory — proceeding anyway. Close other apps if generation fails with OOM.')

        if 'image' in params:
            image = params["image"]
            image = load_image_from_base64(image)
        else:
            raise ValueError("No input image provided. Text-to-image is disabled on Mac 16GB server.")

        image = self.rembg(image)
        params['image'] = image

        seed = params.get("seed", 1234)
        params['generator'] = get_generator(seed, self.device)
        params['octree_resolution'] = params.get("octree_resolution", args.octree_resolution)
        params['num_inference_steps'] = params.get("num_inference_steps", 5)
        params['guidance_scale'] = params.get('guidance_scale', 5.0)
        params['mc_algo'] = 'mc'

        # Progress callback
        def progress_callback(step_idx, t, outputs):
            job_progress[str(uid)] = {
                'step': step_idx,
                'total': params.get('num_inference_steps', 5),
                'phase': 'denoising'
            }

        params['callback'] = progress_callback
        params['callback_steps'] = 1

        import time
        start_time = time.time()
        mesh = self.pipeline(**params)[0]
        logger.info("--- %s seconds ---" % (time.time() - start_time))

        # Validate mesh
        mesh = validate_mesh(mesh)

        type_ext = params.get('type', 'glb')
        with tempfile.NamedTemporaryFile(suffix=f'.{type_ext}', delete=False) as temp_file:
            mesh.export(temp_file.name)
            mesh = trimesh.load(temp_file.name)
            save_path = os.path.join(SAVE_DIR, f'{str(uid)}.{type_ext}')
            mesh.export(save_path)

        empty_cache()

        # Post-generation memory diagnostics
        mem_info = get_memory_info()
        logger.info(f'Post-generation memory: {mem_info}')
        if mem_info.get('mps_allocated_gb', 0) > 2.0:
            logger.warning(f'MPS memory not fully released: {mem_info["mps_allocated_gb"]}GB still allocated')

        # Update progress to completed
        job_progress[str(uid)] = {
            'step': params.get('num_inference_steps', 5),
            'total': params.get('num_inference_steps', 5),
            'phase': 'completed'
        }

        return save_path, uid


app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/generate")
async def generate_sync(request: Request):
    logger.info("Worker generating (sync)...")
    params = await request.json()
    uid = uuid.uuid4()
    try:
        file_path, uid = worker.generate(uid, params)
        return FileResponse(file_path)
    except ValueError as e:
        traceback.print_exc()
        return JSONResponse({"text": str(e), "error_code": 1}, status_code=400)
    except RuntimeError as e:
        print("Caught RuntimeError:", e)
        return JSONResponse({"text": server_error_msg, "error_code": 1}, status_code=500)
    except Exception as e:
        print("Caught Unknown Error", e)
        traceback.print_exc()
        return JSONResponse({"text": server_error_msg, "error_code": 1}, status_code=500)


@app.post("/send")
async def generate_async(request: Request):
    logger.info("Worker send (async)...")
    params = await request.json()
    uid = uuid.uuid4()
    threading.Thread(target=worker.generate, args=(uid, params,)).start()
    ret = {"uid": str(uid)}
    return JSONResponse(ret, status_code=200)


@app.get("/status/{uid}")
async def status(uid: str):
    save_file_path = os.path.join(SAVE_DIR, f'{uid}.glb')
    if not os.path.exists(save_file_path):
        response = {'status': 'processing'}
        # Add progress info if available
        if uid in job_progress:
            progress = job_progress[uid]
            response['phase'] = progress.get('phase', 'unknown')
            response['progress_pct'] = int((progress['step'] / max(progress['total'], 1)) * 100)
        return JSONResponse(response, status_code=200)
    else:
        response = {'status': 'completed', 'glb_path': save_file_path}
        return JSONResponse(response, status_code=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model_path", type=str, default='tencent/Hunyuan3D-2mini')
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--octree_resolution", type=int, default=128)
    parser.add_argument("--limit-model-concurrency", type=int, default=5)
    args = parser.parse_args()

    # Configure MPS environment before loading models
    configure_mps_env()

    logger.info(f"args: {args}")
    model_semaphore = asyncio.Semaphore(args.limit_model_concurrency)

    device = args.device or get_device()
    worker = ModelWorker(model_path=args.model_path, device=device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
