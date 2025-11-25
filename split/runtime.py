from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import torch

from core.model_utils import load_model_and_tokenizer

MODEL_NAME = "openai-community/gpt2"
EDGE_LAYER = 4
DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
INTERCEPT_DIR = Path(__file__).resolve().parent / "data" / "intercepts"


def ensure_intercept_dir() -> Path:
    """Create (if needed) and return the directory used for activation dumps."""
    INTERCEPT_DIR.mkdir(parents=True, exist_ok=True)
    return INTERCEPT_DIR


@lru_cache(maxsize=1)
def get_model_bundle(
    model_name: str = MODEL_NAME,
) -> Tuple[torch.nn.Module, "AutoTokenizer", str]:
    """Load and memoize the language model, tokenizer, and device string."""
    model, tokenizer, device = load_model_and_tokenizer(model_name)
    return model, tokenizer, device


def tensor_to_base64(tensor: torch.Tensor) -> str:
    """Serialize a tensor for transport using base64-encoded torch.save bytes."""
    buffer = io.BytesIO()
    torch.save(tensor.detach().cpu(), buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def tensor_from_base64(
    payload: str, device: str | torch.device | None = None
) -> torch.Tensor:
    """Deserialize a tensor that was serialized by tensor_to_base64."""
    raw = base64.b64decode(payload.encode("ascii"))
    buffer = io.BytesIO(raw)
    tensor = torch.load(buffer, map_location="cpu")
    if device is not None:
        tensor = tensor.to(device)
    return tensor
