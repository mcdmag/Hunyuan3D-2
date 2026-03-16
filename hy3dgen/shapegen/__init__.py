# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import torch
import torch.nn.functional as F

# ─── MPS fp16 safety patch ────────────────────────────────────────────────────
# Apple Silicon MPS produces garbage with fp16 scaled_dot_product_attention.
# Monkey-patch F.scaled_dot_product_attention to auto-upcast on MPS.
# This single patch covers ALL attention calls (DiT, VAE, FlashVDM).
if torch.backends.mps.is_available():
    _orig_sdpa = F.scaled_dot_product_attention

    def _safe_sdpa(query, key, value, **kwargs):
        if query.device.type == 'mps' and query.dtype == torch.float16:
            return _orig_sdpa(
                query.float(), key.float(), value.float(), **kwargs
            ).to(torch.float16)
        return _orig_sdpa(query, key, value, **kwargs)

    F.scaled_dot_product_attention = _safe_sdpa
# ──────────────────────────────────────────────────────────────────────────────

from .pipelines import Hunyuan3DDiTPipeline, Hunyuan3DDiTFlowMatchingPipeline
from .postprocessors import FaceReducer, FloaterRemover, DegenerateFaceRemover, MeshSimplifier
from .preprocessors import ImageProcessorV2, IMAGE_PROCESSORS, DEFAULT_IMAGEPROCESSOR
