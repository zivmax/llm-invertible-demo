from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

import requests
import torch

from core.model_utils import get_hidden_states
from split.runtime import (
    DEFAULT_SERVER_URL,
    EDGE_LAYER,
    MODEL_NAME,
    get_model_bundle,
    tensor_to_base64,
)


def _prepare_hidden_states(prompt: str, layer_idx: int) -> torch.Tensor:
    model, tokenizer, device = get_model_bundle(MODEL_NAME)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    hidden = get_hidden_states(model, input_ids=input_ids, target_layer=layer_idx)
    return hidden


def send_hidden_states(
    hidden_states: torch.Tensor,
    server_url: str,
    layer_idx: int,
    top_k: int,
    request_id: str | None,
) -> Dict[str, Any]:
    payload = {
        "activations_b64": tensor_to_base64(hidden_states),
        "layer_idx": layer_idx,
        "model_name": MODEL_NAME,
        "top_k": top_k,
    }
    if request_id:
        payload["request_id"] = request_id

    response = requests.post(
        f"{server_url.rstrip('/')}/forward",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Edge device simulator for the split-compute demo."
    )
    parser.add_argument("prompt", help="Secret content captured by the smart speaker.")
    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER_URL,
        help="URL of the split-compute server (default: %(default)s)",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=EDGE_LAYER,
        help="Transformer layer executed on the edge device before offloading.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of suggestion tokens to request from the cloud.",
    )
    parser.add_argument(
        "--request-id",
        default=None,
        help="Optional identifier used to label the activation capture.",
    )
    args = parser.parse_args()

    hidden_states = _prepare_hidden_states(args.prompt, args.layer)

    try:
        response = send_hidden_states(
            hidden_states,
            server_url=args.server,
            layer_idx=args.layer,
            top_k=args.top_k,
            request_id=args.request_id,
        )
    except requests.HTTPError as exc:  # pragma: no cover - network failure path
        print(
            f"Cloud server rejected the payload: {exc.response.text}", file=sys.stderr
        )
        sys.exit(1)
    except requests.RequestException as exc:  # pragma: no cover
        print(f"Failed to contact cloud server: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Cloud response:")
    print(json.dumps(response, indent=2))
    print()
    intercept_path = response.get("intercept_path")
    if intercept_path:
        print("Activation capture stored at:")
        print(f"  {intercept_path}")
        print("Replay the leak with:")
        print(f"  uv run python -m split.recover {intercept_path}")


if __name__ == "__main__":
    main()
