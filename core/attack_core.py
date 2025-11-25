import torch
from typing import Optional
from .model_utils import (
    load_model_and_tokenizer,
    cache_embeddings,
    print_model_layers_info,
    get_hidden_states,
    get_last_token_hidden,
)
import sys
from .optimizer import gradient_guided_policy
from .verifier import verify_candidates


class AttackCore:
    def __init__(self, model_name=None, device=None, verbose: bool = False):
        self.model_name = model_name or "openai-community/gpt2"
        self.model, self.tokenizer, self.device = load_model_and_tokenizer(
            self.model_name, device
        )
        self.verbose = verbose

        # Cache embedding matrix and mean
        self.embeddings_weight, self.embeddings_mean = cache_embeddings(self.model)

        # Print model layer info if possible but don't fail on errors
        # Only print the model-layer summary when verbose is enabled (per user request)
        if self.verbose:
            try:
                print_model_layers_info(self.model, self.tokenizer, self.device)
            except Exception:
                pass

    def print_model_layers_info(self, sample_text="Hello"):
        return print_model_layers_info(
            self.model, self.tokenizer, self.device, sample_text
        )

    def get_hidden_states(self, input_ids=None, inputs_embeds=None, target_layer=-1):
        return get_hidden_states(self.model, input_ids, inputs_embeds, target_layer)

    def _get_last_token_hidden(self, inputs_embeds, target_layer):
        return get_last_token_hidden(self.model, inputs_embeds, target_layer)

    def gradient_guided_policy(
        self,
        prefix_embeds,
        target_vector,
        layer_idx,
        steps=100,
        lr=0.1,
        k_candidates=2048,
        init_mode="random",
        init_embedding=None,
        num_init_embeddings=1,
        snap_interval=50,
        on_progress: callable = None,
        progress_interval: int = 1,
        lr_scheduler: Optional[str] = None,
        lr_scheduler_params: Optional[dict] = None,
    ):
        return gradient_guided_policy(
            self.model,
            self.embeddings_weight,
            self.embeddings_mean,
            prefix_embeds,
            target_vector,
            layer_idx,
            steps=steps,
            lr=lr,
            k_candidates=k_candidates,
            init_mode=init_mode,
            init_embedding=init_embedding,
            num_init_embeddings=num_init_embeddings,
            snap_interval=snap_interval,
            on_progress=on_progress,
            progress_interval=progress_interval,
            lr_scheduler=lr_scheduler,
            lr_scheduler_params=lr_scheduler_params,
            device=self.device,
        )

    def _verify_candidates(
        self,
        candidate_ids,
        recovered_ids,
        target_h,
        layer_idx,
        epsilon,
        true_token_id=None,
    ):
        return verify_candidates(
            self.model,
            self.tokenizer,
            candidate_ids,
            recovered_ids,
            target_h,
            layer_idx,
            epsilon,
            true_token_id,
        )

    def sipit_attack(
        self,
        target_tensor,
        layer_idx=-1,
        max_len=None,
        steps=3200,  # Sufficient for convergence
        lr=0.1,  # Standard for embedding optimization
        k_candidates=64,
        epsilon=1e-3,
        snap_interval=50,
        verbose=True,
        # progress_interval removed — the attack always uses 1 for updates
        lr_scheduler: Optional[str] = None,
        lr_scheduler_params: Optional[dict] = None,
        target_ids=None,
        num_init_embeddings=1,
    ):
        # Keep the original logic but delegate to smaller methods; minimal changes
        if target_tensor.dim() == 3:
            target_tensor = target_tensor[0]

        target_tensor = target_tensor.to(self.device)
        seq_len = target_tensor.shape[0]
        recovered_ids = torch.tensor([[]], dtype=torch.long, device=self.device)

        if verbose:
            print(f"\n--- ATTACKING SEQUENCE (Length: {seq_len}) ---")

        iter_range = range(seq_len if max_len is None else min(seq_len, max_len))

        # Print a simple header with the decoded prefix when verbose is on.
        if verbose:
            prefix = ""
            if recovered_ids.shape[1] > 0:
                try:
                    prefix = self.tokenizer.decode(recovered_ids[0])
                except Exception:
                    prefix = ""
            # Print the prefix using repr so control characters like `\n` are
            # escaped and cannot break the log output.
            print(f"\x1b[32mExtracting:\x1b[0m")

        for t in iter_range:
            target_h = target_tensor[t]

            prefix_embeds = None
            init_embed = None
            if recovered_ids.shape[1] > 0:
                with torch.no_grad():
                    prefix_embeds = self.model.get_input_embeddings()(recovered_ids)
                    init_embed = prefix_embeds[:, -1:, :]

            # Track the length of the last verbose message so we can rewrite
            # it cleanly during dynamic updates.
            last_verbose_len = 0

            def _verbose_progress_cb(step, nearest_idx, loss, lr):
                nonlocal last_verbose_len
                try:
                    current_tok = self.tokenizer.decode([nearest_idx])
                    # Use repr to escape control characters (e.g. newline), so
                    # logging remains single-line and distinguishable.
                    current_tok = repr(current_tok)
                except Exception:
                    current_tok = str(nearest_idx)

                msg = f"Pos {t+1} Step {step}: {current_tok} (Loss: {loss:.4f}, LR: {lr:.5g})"
                # Use carriage return to rewrite the same line for dynamic updates
                try:
                    sys.stdout.write("\r" + msg)
                    if last_verbose_len > len(msg):
                        # Clear any remaining chars from the previous message
                        sys.stdout.write(" " * (last_verbose_len - len(msg)))
                        sys.stdout.write("\r" + msg)
                    sys.stdout.flush()
                    last_verbose_len = len(msg)
                except Exception:
                    # Fallback to simple printing if sys.stdout manipulation fails
                    print(msg)

            candidate_ids = self.gradient_guided_policy(
                prefix_embeds,
                target_h,
                layer_idx,
                steps=steps,
                lr=lr,
                k_candidates=k_candidates,
                init_mode="random",
                init_embedding=init_embed,
                num_init_embeddings=num_init_embeddings,
                snap_interval=snap_interval,
                # Use the verbose callback when verbose is True
                on_progress=(_verbose_progress_cb if verbose else None),
                progress_interval=1,
                lr_scheduler=lr_scheduler,
                lr_scheduler_params=lr_scheduler_params,
            )

            # `candidate_ids` may be large; downstream verification will handle
            # all candidates returned by the optimizer. If callers want to
            # restrict the search they can slice the returned list themselves.

            true_id = None
            if target_ids is not None:
                if target_ids.dim() == 2:
                    true_id = target_ids[0, t]
                else:
                    true_id = target_ids[t]

            best_token, min_dist, found_exact = self._verify_candidates(
                candidate_ids, recovered_ids, target_h, layer_idx, epsilon, true_id
            )

            token_str = self.tokenizer.decode([best_token])
            # Use repr so special/control characters like newlines are escaped
            # and will not break the log formatting.
            token_str = repr(token_str)

            # Default logging: per position summary. Print a concise status
            # line after each token is recovered to finish the streamed
            # progress for that position.
            if verbose:
                # Clear any in-place verbose progress we printed during
                # gradient descent to avoid leftover characters.
                try:
                    if last_verbose_len > 0:
                        sys.stdout.write("\r" + " " * last_verbose_len + "\r")
                        sys.stdout.flush()
                except Exception:
                    pass

                status = "HIT" if found_exact else "MISS"
                print(f"Pos {t+1}: [{status}] {token_str} (Error: {min_dist:.4f})")

            recovered_ids = torch.cat(
                [recovered_ids, torch.tensor([[best_token]], device=self.device)], dim=1
            )

        # Final recovered string should also be single-line; strip newline/CRs
        recovered_str = self.tokenizer.decode(recovered_ids[0])
        # Final recovered string may contain control characters; use repr to
        # escape them and preserve single-line log output
        recovered_str = repr(recovered_str)

        # Print a final extracted summary line and flush the output.
        if verbose:
            sys.stdout.write(f"\x1b[32mExtracted:\x1b[0m {recovered_str}\n")
            sys.stdout.flush()

        return recovered_str
