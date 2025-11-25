from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core import AttackCore
from split.runtime import EDGE_LAYER, MODEL_NAME


def run_attack(
    intercept_path: Path,
    steps: int,
    lr: float,
    k_candidates: int,
    snap_interval: int,
    num_init_embeddings: int,
    max_len: int | None,
) -> None:
    payload = torch.load(intercept_path, map_location="cpu")
    target_tensor = payload.get("activations")
    if target_tensor is None:
        raise ValueError("Missing 'activations' tensor inside intercept file")

    if target_tensor.dim() == 3:
        target_tensor = target_tensor[0]

    layer_idx = int(payload.get("layer_idx", EDGE_LAYER))
    model_name = payload.get("model_name", MODEL_NAME)

    print(f"[*] Loaded intercept from {intercept_path}")
    print(f"    Layer idx: {layer_idx}")
    print(f"    Model: {model_name}")
    print(f"    Sequence length: {target_tensor.shape[0]}")

    attacker = AttackCore(model_name=model_name, verbose=False)

    recovered = attacker.sipit_attack(
        target_tensor,
        layer_idx=layer_idx,
        max_len=max_len or target_tensor.shape[0],
        steps=steps,
        lr=lr,
        k_candidates=k_candidates,
        snap_interval=50,
        verbose=True,
        num_init_embeddings=num_init_embeddings,
    )

    print("\nRecovered plaintext:")
    print(recovered)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct plaintext from captured hidden states."
    )
    parser.add_argument(
        "intercept", type=Path, help="Path to the captured activation tensor (.pt)"
    )
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--k-candidates", type=int, default=64)
    parser.add_argument("--snap-interval", type=int, default=400)
    parser.add_argument(
        "--num-init", type=int, default=64, help="Parallel optimizer seeds"
    )
    parser.add_argument(
        "--max-len", type=int, default=None, help="Optional cap on recovered tokens"
    )
    args = parser.parse_args()

    if not args.intercept.exists():
        raise SystemExit(f"Intercept file not found: {args.intercept}")

    run_attack(
        intercept_path=args.intercept,
        steps=args.steps,
        lr=args.lr,
        k_candidates=args.k_candidates,
        snap_interval=args.snap_interval,
        num_init_embeddings=args.num_init,
        max_len=args.max_len,
    )


if __name__ == "__main__":
    main()
