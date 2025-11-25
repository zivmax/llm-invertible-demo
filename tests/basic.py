import os, sys

# Ensure imports work when running directly
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core import AttackCore

TARGET_LAYER = 4  # Layer to extract hidden states from for the smoke test


def run_smoke_test():
    core = AttackCore(model_name="openai-community/gpt2", verbose=False)

    secret_text = "CASE #992: Client admits to burying the evidence in the backyard."
    input_ids = core.tokenizer(secret_text, return_tensors="pt").input_ids.to(
        core.device
    )

    target_vector = core.get_hidden_states(
        input_ids=input_ids, target_layer=TARGET_LAYER
    )

    # Run SIPIT with slightly more robust settings for the demo
    recovered = core.sipit_attack(
        target_vector,
        layer_idx=TARGET_LAYER,
        max_len=len(input_ids[0]),
        steps=3200,  # Sufficient for convergence
        lr=0.15,
        k_candidates=64,
        lr_scheduler="step",
        lr_scheduler_params={"step_size": 100, "gamma": 0.9995},
        snap_interval=400,
        verbose=True,
        num_init_embeddings=64,
        target_ids=input_ids,
    )

    print("\nRecovered plaintext:")
    print(recovered)
    print("\nOriginal plaintext:")
    print(secret_text)

if __name__ == "__main__":
    run_smoke_test()
