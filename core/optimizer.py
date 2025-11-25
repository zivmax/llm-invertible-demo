import torch
from typing import Optional

from .model_utils import get_last_token_hidden, detect_device


def gradient_guided_policy(
    model,
    embeddings_weight: torch.Tensor,
    embeddings_mean: torch.Tensor,
    prefix_embeds: Optional[torch.Tensor],
    target_vector: torch.Tensor,
    layer_idx: int,
    steps: int = 100,
    lr: float = 0.1,
    k_candidates: int = 2048,
    init_mode: str = "random",
    init_embedding: Optional[torch.Tensor] = None,
    num_init_embeddings: int = 1,
    snap_interval: Optional[int] = 50,
    # Optional callback to report progress. Called as callback(step, nearest_idx, loss, lr)
    #   - This callback is backward-compatible with older 3-arg signatures.
    on_progress: callable = None,
    progress_interval: int = 1,
    # Optional learning-rate scheduler for the optimizer. `lr_scheduler` can
    # be one of: None, "step", "exponential", or "cosine". The
    # `lr_scheduler_params` are forwarded to the selected scheduler's
    # constructor (e.g., step_size, gamma, T_max, etc.). If None, no
    # scheduler is used.
    lr_scheduler: Optional[str] = None,
    lr_scheduler_params: Optional[dict] = None,
    device: Optional[str] = None,
):
    device = device or detect_device()
    batch_size = max(1, int(num_init_embeddings))

    target_vector = target_vector.to(device)
    if target_vector.dim() == 1:
        target_vector = target_vector.unsqueeze(0)
    if target_vector.dim() != 2:
        raise ValueError("target_vector must be 1D or 2D")
    if target_vector.shape[0] == 1 and batch_size > 1:
        target_vector = target_vector.expand(batch_size, -1)
    elif target_vector.shape[0] not in (1, batch_size):
        raise ValueError(
            f"target_vector batch mismatch: got {target_vector.shape[0]}, expected 1 or {batch_size}"
        )

    if init_embedding is not None:
        proxy_e = init_embedding.clone().detach().to(device)
        if proxy_e.dim() != 3:
            raise ValueError("init_embedding must be (batch, seq, dim)")
        if proxy_e.shape[0] == 1 and batch_size > 1:
            proxy_e = proxy_e.repeat(batch_size, 1, 1)
        elif proxy_e.shape[0] not in (1, batch_size):
            raise ValueError(
                f"init_embedding batch mismatch: got {proxy_e.shape[0]}, expected 1 or {batch_size}"
            )
        if batch_size > 1:
            proxy_e = proxy_e + torch.randn_like(proxy_e) * 0.05
    elif init_mode == "mean":
        proxy_e = embeddings_mean.clone().to(device)
        proxy_e = proxy_e.repeat(batch_size, 1, 1)
        # Always jitter mean-based seeds so parallel inits explore different regions.
        proxy_e = proxy_e + torch.randn_like(proxy_e) * 0.1
    elif init_mode == "random":
        proxy_e = (
            torch.randn(batch_size, 1, embeddings_weight.shape[1], device=device) * 0.1
        )
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    proxy_e.requires_grad = True

    optimizer = torch.optim.Adam([proxy_e], lr=lr)
    scheduler = None
    if lr_scheduler is not None:
        params = lr_scheduler_params or {}
        if isinstance(lr_scheduler, str):
            name = lr_scheduler.lower()
            if name == "step":
                # Default step_size 50 and gamma 0.1 unless overridden
                params.setdefault("step_size", 50)
                params.setdefault("gamma", 0.1)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **params)
            elif name == "exponential":
                params.setdefault("gamma", 0.99)
                scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, **params)
            elif name == "cosine":
                # Default T_max to steps if not provided.
                params.setdefault("T_max", steps)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, **params
                )
            else:
                raise ValueError(
                    f"Unknown lr_scheduler: {lr_scheduler}. Supported: step, exponential, cosine"
                )
        else:
            raise ValueError("lr_scheduler must be a string or None")

    prefix_bs = None
    if prefix_embeds is not None and prefix_embeds.shape[1] > 0:
        prefix_bs = prefix_embeds.detach().to(device)
        if prefix_bs.shape[0] == 1 and batch_size > 1:
            prefix_bs = prefix_bs.repeat(batch_size, 1, 1)
        elif prefix_bs.shape[0] not in (1, batch_size):
            raise ValueError(
                f"prefix_embeds batch mismatch: got {prefix_bs.shape[0]}, expected 1 or {batch_size}"
            )
    if proxy_e.shape[0] != batch_size:
        raise ValueError("proxy initialization batch mismatch")

    for step in range(steps):
        if (
            snap_interval is not None
            and snap_interval > 0
            and step > 0
            and step % snap_interval == 0
        ):
            with torch.no_grad():
                p_flat = proxy_e.view(batch_size, -1)
                dists = torch.cdist(p_flat, embeddings_weight)
                nearest_idx = torch.argmin(dists, dim=1)
                snapped = embeddings_weight[nearest_idx].view(batch_size, 1, -1)
                proxy_e.data = snapped.clone()

        optimizer.zero_grad()

        if prefix_bs is not None:
            combined_input = torch.cat([prefix_bs, proxy_e], dim=1)
        else:
            combined_input = proxy_e

        current_h = get_last_token_hidden(model, combined_input, layer_idx)

        loss_per_sample = torch.sum((current_h - target_vector) ** 2, dim=1)
        loss = loss_per_sample.mean()

        loss.backward()
        optimizer.step()
        if scheduler is not None:
            # Step the scheduler at the end of each optimizer step. For
            # schedulers that require a metric (e.g. ReduceLROnPlateau), we
            # do not currently support those here; only step-based schedulers
            # are implemented.
            try:
                scheduler.step()
            except TypeError:
                # Some schedulers expect a metric argument; ignore those here.
                pass

        # Report progress if requested
        if on_progress is not None and (step % progress_interval == 0):
            with torch.no_grad():
                best_idx = torch.argmin(loss_per_sample).item()
                p_flat = proxy_e[best_idx].view(-1)
                dists = torch.norm(embeddings_weight - p_flat, p=2, dim=1)
                nearest_idx = int(torch.argmin(dists))
            # Determine current learning rate from optimizer
            try:
                curr_lr = float(optimizer.param_groups[0]["lr"])
            except Exception:
                curr_lr = float(lr)
            # First try calling the more modern 4-arg callback signature.
            # If the user still uses a 3-arg callback, fall back to that.
            try:
                on_progress(
                    step,
                    nearest_idx,
                    float(loss_per_sample[best_idx].item()),
                    curr_lr,
                )
            except TypeError:
                try:
                    on_progress(
                        step, nearest_idx, float(loss_per_sample[best_idx].item())
                    )
                except Exception:
                    # don't let callback failures break the optimization loop
                    pass
            except Exception:
                # don't let callback failures break the optimization loop
                pass

        if torch.any(loss_per_sample < 1e-4):
            break

    with torch.no_grad():
        p_flat = proxy_e.view(batch_size, -1)
        dists = torch.cdist(p_flat, embeddings_weight)
        num_embeddings = embeddings_weight.shape[0]
        k_candidates = min(int(k_candidates), num_embeddings)
        topk_dists, topk_idx = torch.topk(dists, k=k_candidates, largest=False, dim=1)

    flat_dists = topk_dists.reshape(-1)
    flat_idx = topk_idx.reshape(-1)
    order = torch.argsort(flat_dists)
    ordered_idx = flat_idx[order]

    seen = set()
    deduped = []
    for idx in ordered_idx.cpu().tolist():
        if idx in seen:
            continue
        seen.add(idx)
        deduped.append(idx)
        if len(deduped) >= k_candidates:
            break

    if not deduped:
        deduped = ordered_idx[:k_candidates].cpu().tolist()

    return torch.tensor(deduped, device=embeddings_weight.device)
