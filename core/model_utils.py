import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def detect_device(device=None):
    if device:
        return device
    elif torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def load_model_and_tokenizer(model_name, device=None):
    device = detect_device(device)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map=None, trust_remote_code=True
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    return model, tokenizer, device


def cache_embeddings(model):
    embeddings_weight = model.get_input_embeddings().weight.detach()
    embeddings_mean = embeddings_weight.mean(dim=0).unsqueeze(0).unsqueeze(0)
    return embeddings_weight, embeddings_mean


def print_model_layers_info(model, tokenizer, device, sample_text="Hello"):
    # Keep the same analysis routine as before
    from torchinfo import summary

    cfg = model.config
    num_layers_cfg = (
        getattr(cfg, "num_hidden_layers", None)
        or getattr(cfg, "n_layer", None)
        or getattr(cfg, "num_layers", None)
    )

    num_blocks = None
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        num_blocks = len(model.transformer.h)

    with torch.no_grad():
        sample = tokenizer(sample_text, return_tensors="pt").input_ids.to(device)

    try:
        summary(
            model,
            input_data=(sample,),
            depth=2,
            col_names=("input_size", "output_size", "num_params", "trainable"),
            device=device,
        )
    except Exception as e:
        print(f"torchinfo summary failed: {e}")
        return

    with torch.no_grad():
        sample = tokenizer(sample_text, return_tensors="pt").input_ids.to(device)
        outputs = model(input_ids=sample, output_hidden_states=True)
        hs_len = len(outputs.hidden_states)

    if num_layers_cfg is not None:
        num_transformer_layers = num_layers_cfg
    elif num_blocks is not None:
        num_transformer_layers = num_blocks
    else:
        num_transformer_layers = hs_len - 1

    attackable_count = num_transformer_layers + 1

    print("--- Model Layer Analysis ---")
    if num_layers_cfg is not None:
        print(f"Config-reported transformer layers: {num_layers_cfg}")
    if num_blocks is not None:
        print(f"Module-reported transformer blocks: {num_blocks}")
    print(f"Model output_hidden_states length: {hs_len}")
    print(
        f"Attackable 'target_layer' indices: 0..{num_transformer_layers-1} (transformer block outputs) and -1 (final layer) — total attackable layers: {attackable_count}"
    )
    if (
        num_blocks is not None
        and num_layers_cfg is not None
        and num_blocks != num_layers_cfg
    ):
        print(
            f"Note: config-reported layers ({num_layers_cfg}) and module blocks ({num_blocks}) don't match — use the printed mapping to verify which is correct."
        )
    print("--- End Model Layer Analysis ---")


def get_hidden_states(model, input_ids=None, inputs_embeds=None, target_layer=-1):
    with torch.no_grad():
        if input_ids is not None:
            outputs = model(input_ids=input_ids, output_hidden_states=True)
        else:
            outputs = model(inputs_embeds=inputs_embeds, output_hidden_states=True)

    if target_layer == -1:
        return outputs.hidden_states[-1]
    return outputs.hidden_states[target_layer + 1]


def get_last_token_hidden(model, inputs_embeds, target_layer):
    outputs = model(inputs_embeds=inputs_embeds, output_hidden_states=True)
    if target_layer == -1:
        return outputs.hidden_states[-1][:, -1, :]
    return outputs.hidden_states[target_layer + 1][:, -1, :]
