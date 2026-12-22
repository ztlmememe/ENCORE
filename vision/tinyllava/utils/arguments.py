from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, TYPE_CHECKING
import transformers

if TYPE_CHECKING:
    import transformers


@dataclass
class ModelArguments:
    cache_dir: Optional[str] = field(default=None)
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-0.5B")
    tokenizer_name_or_path: Optional[str] = field(default=None)
    attn_implementation: Optional[str] = field(default=None)
    vision_tower: Optional[str] = field(default="")
    vision_tower2: Optional[str] = field(default="")
    connector_type: str = field(default="encore")
    mm_vision_select_layer: Optional[int] = field(default=-1)
    mm_patch_merge_type: Optional[str] = field(default="flat")
    mm_vision_select_feature: Optional[str] = field(default="patch")
    resampler_hidden_size: Optional[int] = field(default=768)
    num_queries: Optional[int] = field(default=128)
    num_resampler_layers: Optional[int] = field(default=3)
    encore_fusion_layers: Optional[int] = field(default=1)
    encore_gamma_init: Optional[float] = field(default=0.0)
    encore_use_self_attn: Optional[bool] = field(default=True)
    encore_mlp_ratio: Optional[float] = field(default=4.0)
    encore_dropout: Optional[float] = field(default=0.1)
    encore_res_scale: Optional[float] = field(default=0.5)
    encore_gate_type: Optional[str] = field(default="linear")
    encore_gate_channelwise: Optional[bool] = field(default=False)
    encore_gate_mlp_ratio: Optional[float] = field(default=2.0)
    encore_embed_fusion: Optional[bool] = field(default=True)
    encore_inject_layers: Optional[str] = field(default=None)
    encore_gamma_type: Optional[str] = field(default=None)
    encore_gamma_channelwise: Optional[bool] = field(default=None)
    encore_share_fusion: Optional[bool] = field(default=False)
    encore_context_type: Optional[str] = field(default=None)
    encore_gate_bias_init: Optional[float] = field(default=None)
    encore_gate_bias_init_embed: Optional[float] = field(default=None)
    encore_gate_bias_init_layer: Optional[float] = field(default=None)
    extractor_query_inject_type: Optional[str] = field(default="gated")
    extractor_embed_use_ffn: Optional[bool] = field(default=True)
    extractor_embed_ffn_ratio: Optional[float] = field(default=4.0)
    extractor_embed_num_heads: Optional[int] = field(default=None)
    extractor_gate_init: Optional[float] = field(default=-4.0)
    extractor_gate_channelwise: Optional[bool] = field(default=True)
    extractor_low_rank: Optional[int] = field(default=32)
    compressor_query_inject_type: Optional[str] = field(default=None)
    compressor_embed_use_ffn: Optional[bool] = field(default=None)
    compressor_embed_ffn_ratio: Optional[float] = field(default=None)
    compressor_embed_num_heads: Optional[int] = field(default=None)
    compressor_gate_init: Optional[float] = field(default=None)
    compressor_gate_channelwise: Optional[bool] = field(default=None)
    compressor_low_rank: Optional[int] = field(default=None)
    recovery_route_layers: Optional[str] = field(default="12")
    recovery_gate_init: Optional[float] = field(default=0.001)
    recovery_num_heads: Optional[int] = field(default=None)
    recovery_attn_dropout: Optional[float] = field(default=0.0)
    recovery_inject_target: Optional[str] = field(default="text")
    recovery_gate_mode: Optional[str] = field(default="scalar")
    recovery_share_route_params: Optional[bool] = field(default=False)
    encore_gate_tau: Optional[float] = field(default=0.18)
    encore_gate_slope: Optional[float] = field(default=8.0)
    encore_gamma_max: Optional[float] = field(default=0.1)
    encore_gate_gamma_min: Optional[float] = field(default=0.0)
    encore_gate_use_zscore: Optional[bool] = field(default=False)
    encore_gate_sigma_default: Optional[float] = field(default=0.001)
    encore_gate_sigma_floor: Optional[float] = field(default=0.0001)
    encore_gate_entropy_ema: Optional[bool] = field(default=False)
    encore_gate_entropy_ema_decay: Optional[float] = field(default=0.9)
    encore_gate_warmup_steps: Optional[int] = field(default=1200)
    encore_norm_cap_eps: Optional[float] = field(default=0.1)
    encore_delta_orth: Optional[bool] = field(default=False)
    encore_use_channel_gate: Optional[bool] = field(default=True)
    conditioning_layer_metrics_json: Optional[str] = field(default=None)
    conditioning_layer_top_m: Optional[int] = field(default=3)
    conditioning_layer_min: Optional[int] = field(default=15)
    conditioning_layer_max: Optional[int] = field(default=19)
    conditioning_exclude_last_n: Optional[int] = field(default=3)
    conditioning_auto_layer_select: Optional[bool] = field(default=True)
    conditioning_gate_tau: Optional[float] = field(default=0.6)
    conditioning_gate_slope: Optional[float] = field(default=12.0)
    conditioning_gamma_max: Optional[float] = field(default=0.08)
    conditioning_gate_gamma_min: Optional[float] = field(default=0.0)
    conditioning_gate_use_zscore: Optional[bool] = field(default=True)
    conditioning_gate_sigma_default: Optional[float] = field(default=0.001)
    conditioning_gate_sigma_floor: Optional[float] = field(default=0.0001)
    conditioning_gate_entropy_ema: Optional[bool] = field(default=True)
    conditioning_gate_entropy_ema_decay: Optional[float] = field(default=0.9)
    conditioning_gate_warmup_steps: Optional[int] = field(default=1200)
    conditioning_norm_cap_eps: Optional[float] = field(default=0.05)
    conditioning_instr_mix_alpha: Optional[float] = field(default=0.7)
    conditioning_delta_rank: Optional[int] = field(default=256)
    conditioning_aux_mode: Optional[str] = field(default="none")
    conditioning_aux_weight: Optional[float] = field(default=0.0)
    conditioning_warmstart_mode: Optional[str] = field(default="embed_only")
    conditioning_phase2_unfreeze_embed_tail: Optional[bool] = field(default=False)
    conditioning_train_embed_extractor: Optional[bool] = field(default=False)
    conditioning_metric_ema_decay: Optional[float] = field(default=0.95)
    encore_text_only_query_position: Optional[str] = field(
        default="front",
        metadata={
            "help": "For text-only samples in encore stage2 connectors, place query tokens at 'front' or 'back'."
        },
    )
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    tokenizer_use_fast: bool = field(default=False)
    tokenizer_padding_side: str = field(default="right")


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = True
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: str = "square"
    conv_version: str = "pretrain"
    encore_text_only_mode: Optional[str] = field(
        default="pseudo",
        metadata={"help": "For encore stage2 connectors: none|pseudo|drop text-only samples."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    training_recipe: str = field(default="common")
    tune_type_llm: str = field(default="frozen")
    tune_type_vision_tower: str = field(default="frozen")
    tune_vision_tower_from_layer: Optional[int] = field(default=10)
    tune_type_connector: str = field(default="full")
    tune_embed_tokens: Optional[int] = field(default=False)
    freeze_llm_first_steps: bool = field(
        default=False,
        metadata={"help": "Freeze LLM parameters for the first N percent of training steps."},
    )
    freeze_llm_first_ratio: float = field(
        default=0.0, metadata={"help": "Ratio of total steps to keep LLM frozen (0.0-1.0)."}
    )
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."},
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."},
    )
    bits: int = field(default=16, metadata={"help": "How many bits to use."})
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    vision_tower_lr: Optional[float] = None
    pretrained_model_path: Optional[str] = field(default=None)
