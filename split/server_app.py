from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional
from uuid import uuid4

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .runtime import (
    EDGE_LAYER,
    MODEL_NAME,
    ensure_intercept_dir,
    get_model_bundle,
    tensor_from_base64,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

app = FastAPI(
    title="Split-Compute GPT-2 Cloud",
    description="Accepts hidden states from the edge device and finishes GPT-2.",
    version="0.1.0",
)

model, tokenizer, device = get_model_bundle(MODEL_NAME)
_transformer = model.transformer
_total_layers = len(_transformer.h)


class ActivationRequest(BaseModel):
    activations_b64: str = Field(..., description="Base64 torch.save tensor payload")
    layer_idx: int = Field(
        default=EDGE_LAYER,
        ge=-1,
        description="Index of the last transformer block executed on the edge device.",
    )
    model_name: str = Field(
        default=MODEL_NAME,
        description="Model identifier that produced the hidden states.",
    )
    request_id: Optional[str] = Field(
        default=None, description="Optional client-supplied capture identifier."
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of suggestion tokens to return for demo purposes.",
    )


class ActivationResponse(BaseModel):
    request_id: str
    layer_idx: int
    intercept_path: str
    top_tokens: List[dict]


def _run_tail_from_hidden(
    hidden_states: torch.Tensor, completed_layer_idx: int
) -> torch.Tensor:
    """Run the remaining transformer blocks plus the LM head."""
    if hidden_states.dim() == 2:
        hidden_states = hidden_states.unsqueeze(0)

    with torch.no_grad():
        start_block = max(completed_layer_idx + 1, 0)
        if start_block > _total_layers:
            start_block = _total_layers

        for block_idx in range(start_block, _total_layers):
            block = _transformer.h[block_idx]
            hidden_states = block(hidden_states, use_cache=False)[0]

        hidden_states = _transformer.ln_f(hidden_states)
        logits = model.lm_head(hidden_states)
    return logits


def _store_intercept(request_id: str, layer_idx: int, activations: torch.Tensor) -> str:
    """Persist the intercepted activation tensor for later attacks."""
    target_dir = ensure_intercept_dir()
    path = target_dir / f"{request_id}.pt"
    payload = {
        "request_id": request_id,
        "layer_idx": layer_idx,
        "model_name": MODEL_NAME,
        "activations": activations.detach().cpu(),
        "seq_len": (
            activations.shape[1] if activations.dim() == 3 else activations.shape[0]
        ),
    }
    torch.save(payload, path)
    project_root = Path(__file__).resolve().parents[1]
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


@app.post("/forward", response_model=ActivationResponse)
def forward(payload: ActivationRequest) -> ActivationResponse:
    if payload.model_name != MODEL_NAME:
        raise HTTPException(status_code=400, detail="Unsupported model requested")

    hidden_states = tensor_from_base64(payload.activations_b64, device)
    if hidden_states.dim() not in (2, 3):
        raise HTTPException(
            status_code=400, detail="Activation tensor must be rank-2 or rank-3"
        )

    if payload.layer_idx >= _total_layers:
        raise HTTPException(
            status_code=400, detail="Layer index exceeds available transformer blocks"
        )

    captured_states = hidden_states.detach().cpu().clone()
    logits = _run_tail_from_hidden(hidden_states, payload.layer_idx)
    last_logits = logits[:, -1, :]
    probs = torch.softmax(last_logits, dim=-1)
    top_k = min(payload.top_k, probs.shape[-1])
    top_scores, top_ids = torch.topk(probs, k=top_k)

    token_summaries = []
    for score, idx in zip(top_scores[0], top_ids[0]):
        decoded = tokenizer.decode([idx.item()])
        token_summaries.append(
            {
                "token_id": int(idx.item()),
                "token": repr(decoded),
                "prob": float(score.item()),
            }
        )

    request_id = payload.request_id or uuid4().hex
    intercept_path = _store_intercept(request_id, payload.layer_idx, captured_states)
    logger.info(
        "Captured activations for request %s (layer %s)", request_id, payload.layer_idx
    )

    return ActivationResponse(
        request_id=request_id,
        layer_idx=payload.layer_idx,
        intercept_path=intercept_path,
        top_tokens=token_summaries,
    )
