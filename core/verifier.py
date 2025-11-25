import torch
from .model_utils import get_hidden_states


def verify_candidates(
    model,
    tokenizer,
    candidate_ids,
    recovered_ids,
    target_h,
    layer_idx,
    epsilon,
    true_token_id=None,
):
    best_token = None
    min_dist = float("inf")
    found_exact = False

    # Ensure candidate_ids is a tensor on the same device as the target
    if not isinstance(candidate_ids, torch.Tensor):
        candidate_ids = torch.tensor(
            list(candidate_ids), dtype=torch.long, device=target_h.device
        )
    else:
        candidate_ids = candidate_ids.to(target_h.device)

    # Process candidates in chunks to avoid memory blowups for large candidate sets
    chunk_size = 128
    num_cands = candidate_ids.shape[0]

    for start in range(0, num_cands, chunk_size):
        chunk = candidate_ids[start : start + chunk_size]

        if recovered_ids.shape[1] > 0:
            # Repeat the recovered prefix for each candidate in the chunk
            prefix_bs = recovered_ids.repeat(chunk.shape[0], 1)
            input_batch = torch.cat([prefix_bs, chunk.unsqueeze(1)], dim=1)
        else:
            input_batch = chunk.unsqueeze(1)

        # Compute hidden states for the input batch and only examine the last token
        hs = get_hidden_states(model, input_ids=input_batch, target_layer=layer_idx)
        h_actual = hs[:, -1, :]

        # Broadcast target_h to chunk length and compute distances
        target_repeat = target_h.unsqueeze(0).repeat(h_actual.shape[0], 1)
        dists = torch.norm(h_actual - target_repeat, dim=1)

        # Convert to CPU for numpy operations and iterating
        dists_cpu = dists.detach().cpu()
        chunk_cpu = chunk.detach().cpu()

        # Check for exact token presence first (faster check before distances loop)
        if true_token_id is not None:
            matches = (chunk_cpu == int(true_token_id)).nonzero(as_tuple=False)
            if matches.numel() > 0:
                idx = matches[0].item()
                found_exact = True
                best_token = int(chunk_cpu[idx].item())
                min_dist = float(dists_cpu[idx].item())
                break

        # Find the minimum distance in this chunk
        local_min = torch.min(dists_cpu).item()
        if local_min < min_dist:
            min_idx = torch.argmin(dists_cpu).item()
            min_dist = float(local_min)
            best_token = int(chunk_cpu[min_idx].item())

        # Check if any distance meets the epsilon threshold
        if torch.any(dists_cpu < epsilon):
            found_exact = True
            # find index of first item below epsilon
            eps_idx = int((dists_cpu < epsilon).nonzero(as_tuple=False)[0].item())
            best_token = int(chunk_cpu[eps_idx].item())
            min_dist = float(dists_cpu[eps_idx].item())
            break

    return best_token, min_dist, found_exact
