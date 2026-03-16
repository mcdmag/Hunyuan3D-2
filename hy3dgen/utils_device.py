"""
Device resolver and memory management utilities for MPS/CUDA/CPU compatibility.
"""

import gc

import torch


def get_device() -> str:
    """Resolve the best available compute device."""
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def empty_cache():
    """Clear GPU memory cache for the current backend."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def free_model(model):
    """Move model to CPU, delete, and clear GPU cache."""
    if model is not None:
        model.to('cpu')
        del model
    gc.collect()
    empty_cache()


def get_generator(seed: int, device: str = None) -> torch.Generator:
    """Create a seeded generator. Use CPU generator for MPS compatibility."""
    if device and 'mps' in str(device):
        gen = torch.Generator('cpu')
    elif device and 'cuda' in str(device):
        gen = torch.Generator(device)
    else:
        gen = torch.Generator('cpu')
    return gen.manual_seed(seed)


def configure_mps_env():
    """Call this explicitly at server startup, not at import time."""
    import os
    if not os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO'):
        os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'


def get_memory_info() -> dict:
    """Get current memory usage info for diagnostics."""
    import psutil
    process = psutil.Process()
    rss = process.memory_info().rss / 1024**3
    system = psutil.virtual_memory()
    info = {
        'process_rss_gb': round(rss, 2),
        'system_total_gb': round(system.total / 1024**3, 2),
        'system_available_gb': round(system.available / 1024**3, 2),
        'system_percent_used': system.percent,
    }
    if torch.backends.mps.is_available():
        try:
            info['mps_allocated_gb'] = round(torch.mps.current_allocated_memory() / 1024**3, 2)
        except Exception:
            pass
    elif torch.cuda.is_available():
        info['cuda_allocated_gb'] = round(torch.cuda.memory_allocated() / 1024**3, 2)
    return info


def check_memory_budget(required_gb: float = 5.0) -> bool:
    """Check if enough memory is available for generation. Warn if tight."""
    info = get_memory_info()
    available = info.get('system_available_gb', 0)
    if available < required_gb:
        import logging
        logging.warning(
            f'Low memory: {available:.1f}GB available, {required_gb:.1f}GB recommended. '
            f'Close other applications to prevent OOM.'
        )
        return False
    return True
