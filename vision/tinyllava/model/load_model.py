import torch
from .modeling_tinyllava import TinyLlavaForConditionalGeneration


def load_pretrained_model(model_name_or_path, device="cuda", **kwargs):
    (model, info) = TinyLlavaForConditionalGeneration.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        output_loading_info=True,
    )
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info[field]:
            raise RuntimeError(f"{field}: {info[field]}")
    model.to(device).eval()
    return (
        model,
        model.tokenizer,
        model.vision_tower._image_processor,
        getattr(model.config, "max_sequence_length", 2048),
    )
