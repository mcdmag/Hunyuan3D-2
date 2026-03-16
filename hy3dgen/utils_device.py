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
