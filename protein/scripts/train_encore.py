"""Encore training script for contrastive alignment and instruction tuning."""

import argparse
import json
import warnings
from contextlib import nullcontext
from datetime import datetime
import os
import random
from typing import Any, Dict, Optional, Union
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW, Optimizer
from transformers import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, EsmModel, LlamaForCausalLM, LlamaModel
from dataset import Prot2TextLightDataset, Prot2TextEncoreCollater
from models import (
    EncoreFusion_NoAdapter,
    PoolingProtein_Exit,
    ExtractorProtein_Exit,
    RecoveryProtein_Exit,
    EncoreProtein_Exit,
)
import scripts.utils_argparse as utils_argparse
import scripts.utils_checkpoint as utils_checkpoint
from scripts.contrast import average_gradients

warnings.filterwarnings("ignore", message=".*pyg-lib.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*torch_geometric.*", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
warnings.filterwarnings(
    "ignore", message=".*torch\\.cpu\\.amp\\.autocast.*", category=FutureWarning
)
argParser = argparse.ArgumentParser()
argParser.add_argument("--esm_path", type=str, required=True)
argParser.add_argument("--llama_path", type=str, required=True)
argParser.add_argument("--root_csv_dir", type=str, required=True)
argParser.add_argument("--save_checkpoint_dir", type=str, required=True)
argParser.add_argument("--load_model_checkpoint_path", type=str, default="")
argParser.add_argument("--load_adapter_checkpoint_dir", type=str, default="")
argParser.add_argument("--load_esm_adapter_checkpoint_dir", type=str, default="")
argParser.add_argument("--load_optimizer_scheduler_checkpoint_path", type=str, default="")
argParser.add_argument("--resume_dir", type=str, default="")
argParser.add_argument(
    "--load_on_cpu",
    type=utils_argparse.str2bool,
    default=True,
    help="Load base model and checkpoints on CPU first to reduce GPU peak memory.",
)
argParser.add_argument("--stage", type=str, choices=["contrast", "instruct"], required=True)
argParser.add_argument(
    "--stage2_only_init",
    type=utils_argparse.str2bool,
    default=False,
    help="In instruct stage, ignore all stage1/resume checkpoints and initialize stage2 directly from base models.",
)
argParser.add_argument("--torch_dtype", type=utils_argparse.str2dtype)
argParser.add_argument("--batch_size_per_device", type=int, required=True)
argParser.add_argument("--num_epochs", type=int, required=True)
argParser.add_argument("--save_every_epochs", type=int, required=True)
argParser.add_argument("--gradient_accumulation_steps", type=int, required=True)
argParser.add_argument("--learning_rate", type=float, required=True)
argParser.add_argument("--esm_learning_rate", type=float, default=None)
argParser.add_argument("--adapter_learning_rate", type=float, default=None)
argParser.add_argument("--fusion_learning_rate", type=float, default=None)
argParser.add_argument("--llm_learning_rate", type=float, default=None)
argParser.add_argument("--encore_learning_rate", type=float, default=None)
argParser.add_argument("--gradient_clipping", type=float, default=None)
argParser.add_argument(
    "--disable_gradient_checkpointing", type=utils_argparse.str2bool, default=False
)
argParser.add_argument(
    "--attn_implementation",
    type=str,
    default="flash_attention_2",
    choices=["flash_attention_2", "sdpa", "eager"],
)
argParser.add_argument("--warmup_ratio", type=float, default=0.06)
argParser.add_argument("--random_seed", type=int, required=True)
argParser.add_argument("--train_split", type=str, required=True)
argParser.add_argument("--eval_split", type=str, required=True)
argParser.add_argument("--debug_trim_train_split", type=int, default=None)
argParser.add_argument("--debug_trim_eval_split", type=int, default=None)
argParser.add_argument(
    "--esm_tuning", type=str, choices=["frozen", "lora", "full"], default="frozen"
)
argParser.add_argument("--esm_lora_rank", type=int, default=32)
argParser.add_argument("--esm_lora_alpha", type=int, default=64)
argParser.add_argument("--esm_lora_dropout", type=float, default=0.1)
argParser.add_argument(
    "--esm_load_tuning", type=str, choices=["auto", "frozen", "lora", "full"], default="auto"
)
argParser.add_argument("--esm_load_lora_rank", type=int, default=32)
argParser.add_argument("--esm_load_lora_alpha", type=int, default=64)
argParser.add_argument("--esm_load_lora_dropout", type=float, default=0.1)
argParser.add_argument("--include_text_fields", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--name_dropout", type=float, default=0.0)
argParser.add_argument("--taxonomy_dropout", type=float, default=0.0)
argParser.add_argument("--max_sequence_length", type=int, default=1021)
argParser.add_argument("--max_description_length", type=int, default=512)
argParser.add_argument("--max_aa_tokens", type=int, default=None)
argParser.add_argument(
    "--compression_type", type=str, choices=["segment_pool", "fps"], default="segment_pool"
)
argParser.add_argument("--pooling_type", type=str, choices=["mean", "max"], default="mean")
argParser.add_argument("--num_protein_tokens", type=int, required=True)
argParser.add_argument("--esm_layer", type=int, default=-1)
argParser.add_argument("--fusion_layer", type=int, default=0)
argParser.add_argument(
    "--fusion_layers",
    type=str,
    default="",
    help="Comma-separated LLM layer indices for multi-layer fusion (e.g., 8,16,24).",
)
argParser.add_argument(
    "--fusion_num_layers",
    type=int,
    default=None,
    help="If set and fusion_layers is empty, choose this many fusion layers uniformly across depth.",
)
argParser.add_argument(
    "--share_fusion_across_layers",
    type=utils_argparse.str2bool,
    default=False,
    help="Use a single trainable fusion module shared across all fusion layers.",
)
argParser.add_argument("--enable_fusion", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--gamma_init", type=float, default=0.0)
argParser.add_argument("--train_fusion", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--encore_version", type=str, choices=["encore_exit"], default="encore_exit")
argParser.add_argument("--encore_embed_fusion", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--encore_use_self_attn", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--encore_dropout", type=float, default=0.1)
argParser.add_argument(
    "--compressor_query_inject_type",
    type=str,
    choices=["gated", "film", "low_rank"],
    default="low_rank",
)
argParser.add_argument("--compressor_embed_use_ffn", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--compressor_embed_ffn_ratio", type=float, default=4.0)
argParser.add_argument("--compressor_embed_num_heads", type=int, default=None)
argParser.add_argument("--compressor_gate_init", type=float, default=-4.0)
argParser.add_argument("--compressor_gate_channelwise", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--compressor_low_rank", type=int, default=32)
argParser.add_argument("--extractor_embed_fusion", type=utils_argparse.str2bool, default=True)
argParser.add_argument(
    "--extractor_query_inject_type",
    type=str,
    choices=["gated", "film", "low_rank"],
    default="gated",
)
argParser.add_argument("--extractor_embed_use_ffn", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--extractor_embed_ffn_ratio", type=float, default=4.0)
argParser.add_argument("--extractor_embed_num_heads", type=int, default=None)
argParser.add_argument("--extractor_gate_init", type=float, default=-4.0)
argParser.add_argument("--extractor_gate_channelwise", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--extractor_low_rank", type=int, default=32)
argParser.add_argument("--extractor_query_init_std", type=float, default=0.02)
argParser.add_argument("--encore_route_layers", type=str, default="15")
argParser.add_argument("--encore_route_gate_init", type=float, default=0.001)
argParser.add_argument("--encore_route_num_heads", type=int, default=8)
argParser.add_argument("--encore_route_attn_dropout", type=float, default=0.0)
argParser.add_argument(
    "--encore_route_inject_target", type=str, choices=["text", "vision"], default="text"
)
argParser.add_argument(
    "--encore_route_gate_mode",
    type=str,
    choices=["scalar", "per_channel", "per_head"],
    default="scalar",
)
argParser.add_argument("--recovery_route_layers", type=str, default=None)
argParser.add_argument("--recovery_gate_init", type=float, default=None)
argParser.add_argument("--recovery_num_heads", type=int, default=None)
argParser.add_argument("--recovery_attn_dropout", type=float, default=None)
argParser.add_argument(
    "--recovery_inject_target", type=str, choices=["text", "vision"], default=None
)
argParser.add_argument(
    "--recovery_gate_mode", type=str, choices=["scalar", "per_channel", "per_head"], default=None
)
argParser.add_argument("--encore_gate_tau", type=float, default=0.18)
argParser.add_argument("--encore_gate_slope", type=float, default=8.0)
argParser.add_argument("--encore_gamma_max", type=float, default=0.1)
argParser.add_argument("--encore_gate_gamma_min", type=float, default=0.0)
argParser.add_argument("--encore_gate_use_zscore", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--encore_gate_sigma_default", type=float, default=0.001)
argParser.add_argument("--encore_gate_sigma_floor", type=float, default=0.0001)
argParser.add_argument("--encore_gate_entropy_ema", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--encore_gate_entropy_ema_decay", type=float, default=0.9)
argParser.add_argument("--encore_gate_warmup_steps", type=int, default=1200)
argParser.add_argument("--encore_norm_cap_eps", type=float, default=0.1)
argParser.add_argument("--encore_delta_orth", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--contrastive_num_segments", type=int, default=1)
argParser.add_argument("--contrastive_output_llama_layer", type=int, default=16)
argParser.add_argument("--use_lora", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--lora_rank", type=int, default=8)
argParser.add_argument(
    "--llama_lora_target", type=str, choices=["self_attn", "self_attn_mlp"], default="self_attn_mlp"
)
argParser.add_argument("--fix_modality_adapter", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--use_wandb", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--wandb_project", type=str, default="Prot2Text-V2")
argParser.add_argument("--wandb_run_name", type=str, default=None)
argParser.add_argument("--wandb_entity", type=str, default=None)
argParser.add_argument("--cache_esm_per_batch", type=utils_argparse.str2bool, default=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_int_list(value: str) -> list:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    items = []
    for token in text.split(","):
        token = token.strip()
        if token:
            items.append(int(token))
    return items


def resolve_fusion_layers(args: Dict[str, Any], total_layers: int) -> list:
    layers = parse_int_list(args.get("fusion_layers", ""))
    if layers:
        return layers
    num_layers = args.get("fusion_num_layers")
    if num_layers is None:
        return [int(args["fusion_layer"])]
    num_layers = int(num_layers)
    if num_layers <= 0:
        raise ValueError("fusion_num_layers must be positive.")
    if num_layers > total_layers:
        raise ValueError(
            f"fusion_num_layers ({num_layers}) exceeds total LLM layers ({total_layers})."
        )
    if num_layers == 1:
        return [int(args["fusion_layer"])]
    step = (total_layers - 1) / float(num_layers - 1)
    layers = [int(round(i * step)) for i in range(num_layers)]
    seen = set()
    unique = []
    for idx in layers:
        if idx in seen:
            continue
        seen.add(idx)
        unique.append(idx)
    if len(unique) != num_layers:
        raise ValueError(
            "fusion_num_layers produced duplicate layer indices; please set fusion_layers explicitly."
        )
    return unique


def apply_resume_args(args: Dict[str, Any]) -> None:
    resume_dir = args.get("resume_dir") or ""
    if not resume_dir:
        return
    resolved = utils_checkpoint.resolve_resume_paths(
        resume_dir, model_alt_prefixes=("model_ckeckpoint_",)
    )
    args["load_model_checkpoint_path"] = resolved["model_path"]
    args["load_optimizer_scheduler_checkpoint_path"] = resolved["optim_path"]
    if resolved.get("resume_idx") is not None:
        args["resume_start_epoch"] = int(resolved["resume_idx"]) + 1
    args["save_checkpoint_dir"] = resolved["resume_root"]
    epoch_dir = resolved.get("epoch_dir") or ""
    if epoch_dir:
        adapter_dir = os.path.join(epoch_dir, "adapter_checkpoint")
        if os.path.isdir(adapter_dir):
            args["load_adapter_checkpoint_dir"] = adapter_dir
        esm_adapter_dir = os.path.join(epoch_dir, "esm_adapter_checkpoint")
        if os.path.isdir(esm_adapter_dir):
            args["load_esm_adapter_checkpoint_dir"] = esm_adapter_dir
    utils_checkpoint.log_load_plan(args, context="Resume")


def apply_stage2_only_args(args: Dict[str, Any]) -> None:
    if str(args.get("stage", "")).lower() != "instruct":
        return
    if not bool(args.get("stage2_only_init", False)):
        return
    args["resume_dir"] = ""
    args["load_model_checkpoint_path"] = ""
    args["load_adapter_checkpoint_dir"] = ""
    args["load_esm_adapter_checkpoint_dir"] = ""
    args["load_optimizer_scheduler_checkpoint_path"] = ""


def _strip_state_dict_prefixes(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return utils_checkpoint.strip_state_dict_prefixes(state_dict)


def _remap_encore_route_state_dict_keys(
    state_dict: Dict[str, torch.Tensor], args: Dict[str, Any]
) -> Dict[str, torch.Tensor]:
    if not _is_encore_encore(args):
        return state_dict
    remapped: Dict[str, torch.Tensor] = {}
    for key, val in state_dict.items():
        new_key = key
        if key.startswith("recovery_route_blocks."):
            new_key = "encore_route_blocks." + key[len("recovery_route_blocks.") :]
        elif key.startswith("recovery_route_gates."):
            new_key = "encore_route_gates." + key[len("recovery_route_gates.") :]
        remapped[new_key] = val
    return remapped


def _filter_checkpoint_state_dict(
    state_dict: Dict[str, torch.Tensor], *, exclude_esm: bool
) -> Dict[str, torch.Tensor]:
    return utils_checkpoint.filter_non_base_state_dict(
        state_dict, exclude_llm=True, exclude_esm=exclude_esm
    )


def setup(rank: int, world_size: int):
    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "9901")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def enable_grad_checkpointing(module) -> None:
    if not hasattr(module, "gradient_checkpointing_enable"):
        return
    try:
        module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        module.gradient_checkpointing_enable()


def cleanup():
    dist.destroy_process_group()


def init_wandb(args: Dict[str, Any]):
    if not args.get("use_wandb"):
        return None
    import wandb

    run = wandb.init(
        project=args.get("wandb_project"),
        name=args.get("wandb_run_name"),
        entity=args.get("wandb_entity"),
        config={
            "encore_version": args.get("encore_version", "pooling_exit"),
            "compression_type": args["compression_type"],
            "pooling_type": args["pooling_type"],
            "num_protein_tokens": args["num_protein_tokens"],
            "esm_layer": args["esm_layer"],
            "fusion_layer": args["fusion_layer"],
            "fusion_layers": args.get("fusion_layers_resolved", args.get("fusion_layers")),
            "fusion_num_layers": args.get("fusion_num_layers"),
            "enable_fusion": args["enable_fusion"],
            "encore_embed_fusion": args.get("encore_embed_fusion"),
            "encore_use_self_attn": args.get("encore_use_self_attn"),
            "encore_dropout": args.get("encore_dropout"),
            "compressor_query_inject_type": args.get("compressor_query_inject_type"),
            "compressor_embed_use_ffn": args.get("compressor_embed_use_ffn"),
            "compressor_embed_ffn_ratio": args.get("compressor_embed_ffn_ratio"),
            "compressor_embed_num_heads": args.get("compressor_embed_num_heads"),
            "compressor_gate_init": args.get("compressor_gate_init"),
            "compressor_gate_channelwise": args.get("compressor_gate_channelwise"),
            "compressor_low_rank": args.get("compressor_low_rank"),
            "extractor_embed_fusion": args.get("extractor_embed_fusion"),
            "extractor_query_inject_type": args.get("extractor_query_inject_type"),
            "extractor_embed_use_ffn": args.get("extractor_embed_use_ffn"),
            "extractor_embed_ffn_ratio": args.get("extractor_embed_ffn_ratio"),
            "extractor_gate_init": args.get("extractor_gate_init"),
            "extractor_gate_channelwise": args.get("extractor_gate_channelwise"),
            "extractor_low_rank": args.get("extractor_low_rank"),
            "encore_route_layers": _resolve_encore_route_arg(
                args, "encore_route_layers", "recovery_route_layers", "15"
            ),
            "encore_route_gate_init": float(
                _resolve_encore_route_arg(
                    args, "encore_route_gate_init", "recovery_gate_init", 0.001
                )
            ),
            "encore_route_num_heads": _resolve_encore_route_arg(
                args, "encore_route_num_heads", "recovery_num_heads", 8
            ),
            "encore_route_attn_dropout": float(
                _resolve_encore_route_arg(
                    args, "encore_route_attn_dropout", "recovery_attn_dropout", 0.0
                )
            ),
            "encore_route_inject_target": str(
                _resolve_encore_route_arg(
                    args, "encore_route_inject_target", "recovery_inject_target", "text"
                )
            ),
            "encore_route_gate_mode": str(
                _resolve_encore_route_arg(
                    args, "encore_route_gate_mode", "recovery_gate_mode", "scalar"
                )
            ),
            "encore_gate_tau": args.get("encore_gate_tau"),
            "encore_gate_slope": args.get("encore_gate_slope"),
            "encore_gamma_max": args.get("encore_gamma_max"),
            "encore_gate_gamma_min": args.get("encore_gate_gamma_min"),
            "encore_gate_use_zscore": args.get("encore_gate_use_zscore"),
            "encore_gate_sigma_default": args.get("encore_gate_sigma_default"),
            "encore_gate_sigma_floor": args.get("encore_gate_sigma_floor"),
            "encore_gate_entropy_ema": args.get("encore_gate_entropy_ema"),
            "encore_gate_entropy_ema_decay": args.get("encore_gate_entropy_ema_decay"),
            "encore_gate_warmup_steps": args.get("encore_gate_warmup_steps"),
            "encore_norm_cap_eps": args.get("encore_norm_cap_eps"),
            "encore_delta_orth": args.get("encore_delta_orth"),
        },
    )
    return run


def unwrap_model(model: Union[DistributedDataParallel, FullyShardedDataParallel, torch.nn.Module]):
    if isinstance(model, (DistributedDataParallel, FullyShardedDataParallel)):
        model = model.module
    if hasattr(model, "get_fusion_metrics"):
        return model
    if hasattr(model, "base_model"):
        base = model.base_model
        if hasattr(base, "get_fusion_metrics"):
            return base
        if hasattr(base, "model") and hasattr(base.model, "get_fusion_metrics"):
            return base.model
    return model


def _is_extractor_encore(args: Dict[str, Any]) -> bool:
    return str(args.get("encore_version", "pooling_exit")).lower() == "extractor_exit"


def _is_recovery_encore(args: Dict[str, Any]) -> bool:
    return str(args.get("encore_version", "pooling_exit")).lower() == "recovery_exit"


def _is_encore_encore(args: Dict[str, Any]) -> bool:
    return str(args.get("encore_version", "pooling_exit")).lower() == "encore_exit"


def _resolve_encore_route_arg(args: Dict[str, Any], primary_key: str, legacy_key: str, default):
    value = args.get(primary_key, None)
    if value is not None:
        return value
    legacy = args.get(legacy_key, None)
    if legacy is not None:
        return legacy
    return default


def apply_route_only_no_fusion_args(args: Dict[str, Any]) -> None:
    if not (_is_recovery_encore(args) or _is_encore_encore(args)):
        return
    if bool(args.get("enable_fusion", False)):
        print(
            "[INFO] encore_version=recovery_exit/encore_exit does not support fusion; forcing enable_fusion=false."
        )
    args["enable_fusion"] = False


def _collect_extractor_encore_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    if not metrics:
        return {}
    payload = {
        "encore/fusion_strength_embed": float(metrics.get("embed_delta_norm", 0.0)),
        "encore/rel_strength_embed": float(metrics.get("embed_rel_strength", 0.0)),
        "encore/embed_attn_norm": float(metrics.get("embed_attn_norm", 0.0)),
        "encore/embed_lora_out_strength": float(metrics.get("embed_lora_out_strength", 0.0)),
    }
    optional = {
        "embed_ffn_norm": "encore/embed_ffn_norm",
        "embed_self_attn_norm": "encore/embed_self_attn_norm",
        "embed_inject_gate_mean": "encore/embed_inject_gate_mean",
        "embed_inject_scale": "encore/embed_inject_scale",
        "embed_lora_out_rel": "encore/embed_lora_out_rel",
    }
    for src_key, dst_key in optional.items():
        if src_key in metrics:
            payload[dst_key] = float(metrics[src_key])
    filtered: Dict[str, float] = {}
    for key, val in payload.items():
        if ("gate" in key or "strength" in key) and abs(float(val)) <= 1e-12:
            continue
        filtered[key] = float(val)
    return filtered


def _collect_recovery_encore_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    if not metrics:
        return {}
    payload = _collect_extractor_encore_metrics(metrics)
    payload["encore/recovery_route_strength"] = float(metrics.get("recovery_route_strength", 0.0))
    payload["encore/recovery_num_route_layers"] = float(
        metrics.get("recovery_num_route_layers", 0.0)
    )
    for key in (
        "recovery_route_strength_mean_selected",
        "recovery_route_strength_std_selected",
        "recovery_route_strength_max_selected",
        "recovery_route_strength_min_selected",
    ):
        if key in metrics:
            payload[f"encore/{key}"] = float(metrics[key])
    for key, value in metrics.items():
        if key.startswith("recovery_route_strength_layer_"):
            payload[f"encore/{key}"] = float(value)
    return payload


def _collect_encore_encore_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    if not metrics:
        return {}
    payload: Dict[str, float] = {}
    embed_keep = {
        "embed_lora_out_strength": "encore/embed_lora_out_strength",
        "embed_inject_scale": "encore/embed_inject_scale",
        "embed_delta_norm": "encore/fusion_strength_embed",
    }
    for src_key, dst_key in embed_keep.items():
        if src_key in metrics:
            payload[dst_key] = float(metrics[src_key])
    layer_prefixes = (
        "encore_route_strength_layer_",
        "encore_entropy_norm_layer_",
        "encore_entropy_gate_layer_",
        "encore_gamma_layer_",
        "encore_cap_scale_layer_",
        "encore_cap_hit_ratio_layer_",
        "encore_hidden_norm_layer_",
        "encore_delta_raw_norm_layer_",
        "encore_delta_norm_layer_",
        "encore_shift_layer_",
    )
    for key, value in metrics.items():
        if key.startswith(layer_prefixes):
            payload[f"encore/{key}"] = float(value)
    return payload


def log_model_trainables(model: torch.nn.Module, rank: int) -> None:
    if rank != 0:
        return
    base_model = unwrap_model(model)
    print(base_model)
    total_params = sum((p.numel() for p in base_model.parameters()))
    trainable_params = sum((p.numel() for p in base_model.parameters() if p.requires_grad))
    ratio = trainable_params / total_params if total_params else 0.0
    print(f"Trainable parameters: {trainable_params}/{total_params} ({ratio:.2%})")
    module_totals: Dict[str, int] = {}
    for name, param in base_model.named_parameters():
        if not param.requires_grad:
            continue
        for prefix in ("base_model.", "model."):
            while name.startswith(prefix):
                name = name[len(prefix) :]
        root = name.split(".", 1)[0]
        module_totals[root] = module_totals.get(root, 0) + param.numel()
    if module_totals:
        print("Trainable modules:")
        for root, count in sorted(module_totals.items()):
            print(f"  {root} ({count})")


def build_param_groups(model: torch.nn.Module, args: Dict[str, Any]):
    base_lr = args["learning_rate"]
    esm_lr = args.get("esm_learning_rate")
    adapter_lr = args.get("adapter_learning_rate")
    fusion_lr = args.get("fusion_learning_rate")
    llm_lr = args.get("llm_learning_rate")
    encore_lr = args.get("encore_learning_rate")
    if all((lr is None for lr in [esm_lr, adapter_lr, fusion_lr, llm_lr, encore_lr])):
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": base_lr}]
    groups = {
        "esm_encoder": {"params": [], "lr": esm_lr or base_lr},
        "adapter": {"params": [], "lr": adapter_lr or base_lr},
        "fusion": {"params": [], "lr": fusion_lr or base_lr},
        "llama_decoder": {"params": [], "lr": llm_lr or base_lr},
        "encore": {"params": [], "lr": encore_lr or base_lr},
        "other": {"params": [], "lr": base_lr},
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("esm_encoder."):
            groups["esm_encoder"]["params"].append(param)
        elif name.startswith("adapter."):
            groups["adapter"]["params"].append(param)
        elif name.startswith("fusion."):
            groups["fusion"]["params"].append(param)
        elif name.startswith("llama_decoder."):
            groups["llama_decoder"]["params"].append(param)
        elif (
            name.startswith("embed_extractor.")
            or name.startswith("encore_route_blocks.")
            or name.startswith("encore_route_gates.")
            or name.startswith("recovery_route_blocks.")
            or name.startswith("recovery_route_gates.")
            or name.startswith("layer_route_blocks.")
            or name.startswith("layer_gate_alpha.")
        ):
            groups["encore"]["params"].append(param)
        else:
            groups["other"]["params"].append(param)
    return [group for group in groups.values() if group["params"]]


def readout_embeddings(
    embeddings: torch.Tensor, attention_mask: torch.Tensor, readout_fn: str
) -> torch.Tensor:
    if readout_fn == "last":
        last_token_indices = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(attention_mask.size(0), device=attention_mask.device)
        return embeddings[batch_indices, last_token_indices, :]
    if readout_fn == "mean":
        masked_embeddings = embeddings * attention_mask.unsqueeze(-1)
        sum_embeddings = masked_embeddings.sum(dim=1)
        count_attn_mask = attention_mask.sum(dim=1, keepdim=True)
        return sum_embeddings / count_attn_mask
    if readout_fn == "std":
        mean_embeddings = readout_embeddings(embeddings, attention_mask, "mean")
        diff_embeddings = embeddings - mean_embeddings.unsqueeze(1)
        diff_embeddings_2 = diff_embeddings.pow(2)
        masked_diff_embeddings_2 = diff_embeddings_2 * attention_mask.unsqueeze(-1)
        sum_diff_embeddings_2 = masked_diff_embeddings_2.sum(dim=1)
        count_attn_mask = attention_mask.sum(dim=1, keepdim=True)
        var = (sum_diff_embeddings_2 / count_attn_mask).clamp_min(1e-06)
        return var.sqrt()
    if readout_fn == "mix":
        mean_embeddings = readout_embeddings(embeddings, attention_mask, "mean")
        std_embeddings = readout_embeddings(embeddings, attention_mask, "std")
        return torch.cat([mean_embeddings, std_embeddings], dim=1)
    raise ValueError(f"Invalid readout_fn: {readout_fn}")


def readout_mean_std(embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mean_embeddings = readout_embeddings(embeddings, attention_mask, "mean")
    std_embeddings = readout_embeddings(embeddings, attention_mask, "std")
    return (mean_embeddings, std_embeddings)


class SegmentedBatchInfoNCELoss(torch.nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = float(temperature)

    def forward(
        self, segment_output1: torch.Tensor, batch_output2: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        segment_output1 = segment_output1.float()
        batch_output2 = batch_output2.float()
        logits = segment_output1 @ batch_output2.t() / self.temperature
        return F.cross_entropy(logits, labels)


def build_model(args: Dict[str, Any], rank: Optional[int] = None) -> torch.nn.Module:
    load_on_cpu = bool(args.get("load_on_cpu", True))
    if not load_on_cpu and rank is None:
        raise ValueError("rank is required when load_on_cpu is False.")
    device_map = "cpu" if load_on_cpu else {"": rank}
    utils_checkpoint.log_load_plan(args, context="Load", rank=rank)
    esm_encoder = EsmModel.from_pretrained(
        args["esm_path"],
        add_pooling_layer=False,
        torch_dtype=args["torch_dtype"],
        device_map=device_map,
        low_cpu_mem_usage=True,
        local_files_only=False,
    )
    attn_impl = args.get("attn_implementation", "sdpa")
    llama_decoder = LlamaForCausalLM.from_pretrained(
        args["llama_path"],
        torch_dtype=args["torch_dtype"],
        device_map=device_map,
        attn_implementation=attn_impl,
        low_cpu_mem_usage=True,
        local_files_only=False,
    )
    fusion_layers = resolve_fusion_layers(
        args, total_layers=len(getattr(llama_decoder.model, "layers", []))
    )
    args["fusion_layers_resolved"] = fusion_layers
    args["fusion_layer"] = int(min(fusion_layers))
    encore_version = str(args.get("encore_version", "pooling_exit")).lower()
    fusion = None
    if encore_version not in ("recovery_exit", "encore_exit"):
        fusion = EncoreFusion_NoAdapter(
            llama_hidden_size=llama_decoder.config.hidden_size,
            esm_hidden_size=esm_encoder.config.hidden_size,
            num_heads=llama_decoder.config.num_attention_heads,
            gamma_init=args["gamma_init"],
        )
        fusion.to(args["torch_dtype"])
    model_kwargs: Dict[str, Any] = {
        "esm_encoder": esm_encoder,
        "llama_decoder": llama_decoder,
        "fusion": fusion,
        "fusion_layer": args["fusion_layer"],
        "fusion_layers": fusion_layers,
        "share_fusion_across_layers": bool(args.get("share_fusion_across_layers", False)),
        "enable_fusion": args["enable_fusion"],
        "num_protein_tokens": args["num_protein_tokens"],
    }
    if encore_version in ("extractor_exit", "recovery_exit", "encore_exit"):
        model_kwargs.update(
            encore_embed_fusion=bool(args.get("encore_embed_fusion", True)),
            encore_use_self_attn=bool(args.get("encore_use_self_attn", False)),
            encore_dropout=float(args.get("encore_dropout", 0.1)),
            compressor_query_inject_type=args.get("compressor_query_inject_type", "low_rank"),
            compressor_embed_use_ffn=bool(args.get("compressor_embed_use_ffn", True)),
            compressor_embed_ffn_ratio=float(args.get("compressor_embed_ffn_ratio", 4.0)),
            compressor_embed_num_heads=args.get("compressor_embed_num_heads"),
            compressor_gate_init=float(args.get("compressor_gate_init", -4.0)),
            compressor_gate_channelwise=bool(args.get("compressor_gate_channelwise", True)),
            compressor_low_rank=int(args.get("compressor_low_rank", 32)),
            extractor_embed_fusion=bool(args.get("extractor_embed_fusion", True)),
            extractor_query_inject_type=args.get("extractor_query_inject_type", "gated"),
            extractor_embed_use_ffn=bool(args.get("extractor_embed_use_ffn", True)),
            extractor_embed_ffn_ratio=float(args.get("extractor_embed_ffn_ratio", 4.0)),
            extractor_embed_num_heads=args.get("extractor_embed_num_heads"),
            extractor_gate_init=float(args.get("extractor_gate_init", -4.0)),
            extractor_gate_channelwise=bool(args.get("extractor_gate_channelwise", True)),
            extractor_low_rank=int(args.get("extractor_low_rank", 32)),
            extractor_query_init_std=float(args.get("extractor_query_init_std", 0.02)),
        )
        if encore_version in ("recovery_exit", "encore_exit"):
            if encore_version == "encore_exit":
                model_kwargs.update(
                    encore_route_layers=_resolve_encore_route_arg(
                        args, "encore_route_layers", "recovery_route_layers", "15"
                    ),
                    encore_route_gate_init=float(
                        _resolve_encore_route_arg(
                            args, "encore_route_gate_init", "recovery_gate_init", 0.001
                        )
                    ),
                    encore_route_num_heads=_resolve_encore_route_arg(
                        args, "encore_route_num_heads", "recovery_num_heads", None
                    ),
                    encore_route_attn_dropout=float(
                        _resolve_encore_route_arg(
                            args, "encore_route_attn_dropout", "recovery_attn_dropout", 0.0
                        )
                    ),
                    encore_route_inject_target=_resolve_encore_route_arg(
                        args, "encore_route_inject_target", "recovery_inject_target", "text"
                    ),
                    encore_route_gate_mode=_resolve_encore_route_arg(
                        args, "encore_route_gate_mode", "recovery_gate_mode", "scalar"
                    ),
                )
            else:
                model_kwargs.update(
                    recovery_route_layers=args.get("recovery_route_layers") or "15",
                    recovery_gate_init=float(args.get("recovery_gate_init") or 0.001),
                    recovery_num_heads=args.get("recovery_num_heads"),
                    recovery_attn_dropout=float(args.get("recovery_attn_dropout") or 0.0),
                    recovery_inject_target=args.get("recovery_inject_target") or "text",
                    recovery_gate_mode=args.get("recovery_gate_mode") or "scalar",
                )
            if encore_version == "encore_exit":
                model_kwargs.update(
                    encore_gate_tau=float(args.get("encore_gate_tau", 0.18)),
                    encore_gate_slope=float(args.get("encore_gate_slope", 8.0)),
                    encore_gamma_max=float(args.get("encore_gamma_max", 0.1)),
                    encore_gate_gamma_min=float(args.get("encore_gate_gamma_min", 0.0)),
                    encore_gate_use_zscore=bool(args.get("encore_gate_use_zscore", False)),
                    encore_gate_sigma_default=float(args.get("encore_gate_sigma_default", 0.001)),
                    encore_gate_sigma_floor=float(args.get("encore_gate_sigma_floor", 0.0001)),
                    encore_gate_entropy_ema=bool(args.get("encore_gate_entropy_ema", False)),
                    encore_gate_entropy_ema_decay=float(
                        args.get("encore_gate_entropy_ema_decay", 0.9)
                    ),
                    encore_gate_warmup_steps=int(args.get("encore_gate_warmup_steps", 1200)),
                    encore_norm_cap_eps=float(args.get("encore_norm_cap_eps", 0.1)),
                    encore_delta_orth=bool(args.get("encore_delta_orth", False)),
                )
                model = EncoreProtein_Exit(**model_kwargs)
            else:
                model = RecoveryProtein_Exit(**model_kwargs)
        else:
            model = ExtractorProtein_Exit(**model_kwargs)
    else:
        model = PoolingProtein_Exit(**model_kwargs)

    def maybe_wrap_esm_lora(use_load_params: bool) -> None:
        nonlocal esm_encoder, model
        if hasattr(model.esm_encoder, "peft_config"):
            return
        lora_rank = args["esm_load_lora_rank"] if use_load_params else args["esm_lora_rank"]
        lora_alpha = args["esm_load_lora_alpha"] if use_load_params else args["esm_lora_alpha"]
        lora_dropout = (
            args["esm_load_lora_dropout"] if use_load_params else args["esm_lora_dropout"]
        )
        from peft import get_peft_model, LoraConfig

        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            init_lora_weights=True,
            target_modules=[
                "attention.self.query",
                "attention.self.key",
                "attention.self.value",
                "attention.output.dense",
            ],
            modules_to_save=None,
        )
        model.esm_encoder = get_peft_model(model.esm_encoder, lora_config)

    load_esm_tuning = args.get("esm_load_tuning", "auto")
    if load_esm_tuning == "auto":
        load_esm_tuning = args.get("esm_tuning")
    if load_esm_tuning == "lora":
        if args.get("load_esm_adapter_checkpoint_dir"):
            from peft import PeftModel

            model.esm_encoder = PeftModel.from_pretrained(
                model.esm_encoder,
                args["load_esm_adapter_checkpoint_dir"],
                is_trainable=True,
                device_map=device_map,
            )
        else:
            maybe_wrap_esm_lora(use_load_params=True)
    if args["load_model_checkpoint_path"]:
        print(f"Loading {args['load_model_checkpoint_path']}")
        model_state_dict = torch.load(
            args["load_model_checkpoint_path"],
            weights_only=True,
            map_location="cpu" if load_on_cpu else f"cuda:{rank}",
        )
        model_state_dict = _strip_state_dict_prefixes(model_state_dict)
        model_state_dict = _remap_encore_route_state_dict_keys(model_state_dict, args)
        (missing, unexpected) = model.load_state_dict(model_state_dict, strict=False)
        if missing:
            utils_checkpoint.log_missing_keys(missing, context="")
        if unexpected:
            print(f"Unexpected keys: {len(unexpected)}")
    if args.get("esm_tuning") == "full":
        model.esm_encoder.requires_grad_(True)
        enable_grad_checkpointing(model.esm_encoder)
    elif args.get("esm_tuning") == "lora":
        maybe_wrap_esm_lora(use_load_params=False)
        enable_grad_checkpointing(model.esm_encoder)
    else:
        model.esm_encoder.requires_grad_(False)
        for param in model.esm_encoder.parameters():
            param.requires_grad = False
        if hasattr(model.esm_encoder, "gradient_checkpointing_disable"):
            model.esm_encoder.gradient_checkpointing_disable()
    model.train_esm = args.get("esm_tuning") != "frozen"
    return model


def maybe_apply_lora(model: torch.nn.Module, args: Dict[str, Any]):
    if not args.get("use_lora"):
        model.llama_decoder.requires_grad_(False)
        return model
    from peft import get_peft_model, LoraConfig, PeftModel

    llama_targets = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
    if args.get("llama_lora_target") == "self_attn_mlp":
        llama_targets.extend(["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"])
    lora_config = LoraConfig(
        r=args["lora_rank"],
        lora_alpha=args["lora_rank"] * 2,
        lora_dropout=0.1,
        bias="none",
        init_lora_weights=True,
        target_modules=llama_targets,
        modules_to_save=None,
    )
    device_map = "cpu" if args.get("load_on_cpu", True) else {"": torch.cuda.current_device()}
    if args.get("load_adapter_checkpoint_dir"):
        model = PeftModel.from_pretrained(
            model, args["load_adapter_checkpoint_dir"], is_trainable=True, device_map=device_map
        )
    else:
        model = get_peft_model(model, lora_config)
    if args.get("esm_tuning") == "frozen":
        target = model
        if hasattr(model, "base_model"):
            target = model.base_model
            if hasattr(target, "model"):
                target = target.model
        if hasattr(target, "esm_encoder"):
            target.esm_encoder.requires_grad_(False)
            for param in target.esm_encoder.parameters():
                param.requires_grad = False
    base_model = model
    if hasattr(base_model, "base_model"):
        base_model = base_model.base_model
    if hasattr(base_model, "model"):
        base_model = base_model.model
    if args.get("train_fusion"):
        model_version = str(args.get("encore_version", "pooling_exit")).lower()
        if model_version in ("extractor_exit", "recovery_exit", "encore_exit"):
            enabled = []
            embed_extractor = getattr(base_model, "embed_extractor", None)
            if embed_extractor is not None and hasattr(embed_extractor, "requires_grad_"):
                embed_extractor.requires_grad_(True)
                enabled.append("embed_extractor")
            if model_version in ("recovery_exit", "encore_exit"):
                route_blocks = getattr(base_model, "encore_route_blocks", None)
                route_blocks_name = "encore_route_blocks"
                if route_blocks is None:
                    route_blocks = getattr(base_model, "recovery_route_blocks", None)
                    route_blocks_name = "recovery_route_blocks"
                if route_blocks is not None and hasattr(route_blocks, "requires_grad_"):
                    route_blocks.requires_grad_(True)
                    enabled.append(route_blocks_name)
                route_gates = getattr(base_model, "encore_route_gates", None)
                route_gates_name = "encore_route_gates"
                if route_gates is None:
                    route_gates = getattr(base_model, "recovery_route_gates", None)
                    route_gates_name = "recovery_route_gates"
                if route_gates is not None and hasattr(route_gates, "requires_grad_"):
                    route_gates.requires_grad_(True)
                    enabled.append(route_gates_name)
            if model_version == "extractor_exit" and bool(args.get("enable_fusion", False)):
                fusion = getattr(base_model, "fusion", None)
                if fusion is not None and hasattr(fusion, "requires_grad_"):
                    fusion.requires_grad_(True)
                    enabled.append("fusion")
            if enabled:
                print(f"Enabling {model_version} fusion training with LoRA: {', '.join(enabled)}")
            else:
                print(f"Warning: train_fusion=true but no {model_version} fusion module was found.")
        else:
            fusion = getattr(base_model, "fusion", None)
            if fusion is not None:
                fusion.requires_grad_(True)
                print("Enabling fusion training with LoRA.")
    model.print_trainable_parameters()
    return model


def get_description_embeddings(
    model: torch.nn.Module,
    description_input_ids: torch.Tensor,
    description_attention_mask: torch.Tensor,
    output_llama_layer: int,
) -> torch.Tensor:
    base_model = unwrap_model(model)
    hidden_states = base_model.forward_features_partial(
        input_ids=description_input_ids,
        attention_mask=description_attention_mask,
        target_layer_idx=output_llama_layer,
    )
    return readout_mean_std(embeddings=hidden_states, attention_mask=description_attention_mask)


def get_sequence_embeddings(
    model: torch.nn.Module,
    protein_input_ids: torch.Tensor,
    protein_attention_mask: torch.Tensor,
    aa_input_ids: torch.Tensor,
    aa_attention_mask: torch.Tensor,
    esm_layer: int,
    enable_fusion: bool,
    output_llama_layer: int,
    esm_tokens: Optional[torch.Tensor] = None,
    compressed_tokens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    base_model = unwrap_model(model)
    if str(getattr(base_model.config, "encore_version", "")).lower() in (
        "recovery_exit",
        "encore_exit",
    ):
        enable_fusion = False
    base_model.enable_fusion = bool(enable_fusion)
    if esm_tokens is None:
        esm_tokens = base_model.compute_esm_tokens(
            protein_input_ids=protein_input_ids,
            protein_attention_mask=protein_attention_mask,
            esm_layer=esm_layer,
            train_esm=bool(getattr(base_model, "train_esm", False)),
        )
    if compressed_tokens is None:
        compressed_tokens = base_model.compute_compressed_tokens(aa_input_ids, aa_attention_mask)
    (bsz, num_tokens, _) = compressed_tokens.shape
    placeholder_id = base_model.config.placeholder_id
    prompt_input_ids = torch.full(
        (bsz, num_tokens), placeholder_id, device=protein_input_ids.device, dtype=torch.long
    )
    prompt_attention_mask = torch.ones(
        (bsz, num_tokens), device=protein_input_ids.device, dtype=torch.long
    )
    llama_model = base_model.llama_decoder.model
    inputs_embeds = compressed_tokens.to(base_model.llama_decoder.dtype)
    if enable_fusion:
        base_model.set_fusion_cache(
            esm_hidden_states=esm_tokens,
            esm_attention_mask=protein_attention_mask,
            num_tokens=num_tokens,
        )
    target_layer = output_llama_layer
    if target_layer < 0:
        target_layer = len(llama_model.layers) + target_layer
    if enable_fusion:
        fusion_layers = getattr(base_model, "fusion_layers", None)
        if fusion_layers:
            min_target = max(fusion_layers)
        else:
            min_target = base_model.fusion_layer
        if target_layer < min_target:
            print(
                f"Warning: target_layer {target_layer} is before fusion_layer {min_target}. Clamping."
            )
            target_layer = min_target
    try:
        hidden_states = base_model.forward_features_partial(
            input_ids=prompt_input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=prompt_attention_mask,
            target_layer_idx=target_layer,
        )
    finally:
        if enable_fusion:
            base_model.clear_fusion_cache()
    return readout_mean_std(hidden_states, prompt_attention_mask)


def contrastive_forward(
    rank: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    data_batch: Dict[str, Any],
    args: Dict[str, Any],
) -> torch.Tensor:
    protein_input_ids = data_batch["protein_input_ids"].to(rank)
    protein_attention_mask = data_batch["protein_attention_mask"].to(rank)
    aa_input_ids = data_batch["aa_input_ids"].to(rank)
    aa_attention_mask = data_batch["aa_attention_mask"].to(rank)
    description_input_ids = data_batch["description_input_ids"].to(rank)
    description_attention_mask = data_batch["description_attention_mask"].to(rank)
    base_model = unwrap_model(model)
    batch_size = protein_input_ids.size(0)
    segment_size = batch_size // args["contrastive_num_segments"]
    if segment_size * args["contrastive_num_segments"] != batch_size:
        print(
            "WARNING: batch size not divisible by contrastive_num_segments; last samples ignored."
        )
    acc_loss = torch.zeros([], device=rank)
    acc_l_mean = torch.zeros([], device=rank)
    acc_l_std = torch.zeros([], device=rank)
    loss_fn = SegmentedBatchInfoNCELoss()
    with torch.no_grad():
        (desc_mean, desc_std) = get_description_embeddings(
            base_model,
            description_input_ids,
            description_attention_mask,
            args["contrastive_output_llama_layer"],
        )
        desc_mean = F.normalize(desc_mean, p=2, dim=-1, eps=1e-06)
        desc_std = F.normalize(desc_std, p=2, dim=-1, eps=1e-06)
    batch_esm_tokens = None
    batch_compressed_tokens = None
    if args.get("cache_esm_per_batch"):
        batch_esm_tokens = base_model.compute_esm_tokens(
            protein_input_ids=protein_input_ids,
            protein_attention_mask=protein_attention_mask,
            esm_layer=args["esm_layer"],
            train_esm=bool(getattr(base_model, "train_esm", False)),
        )
        batch_compressed_tokens = base_model.compute_compressed_tokens(
            aa_input_ids, aa_attention_mask
        )
    for segment_id in range(args["contrastive_num_segments"]):
        seg_start = segment_id * segment_size
        seg_end = (segment_id + 1) * segment_size
        segment_protein_attention_mask = protein_attention_mask[seg_start:seg_end]
        segment_protein_input_ids = protein_input_ids[seg_start:seg_end]
        segment_aa_input_ids = aa_input_ids[seg_start:seg_end]
        segment_aa_attention_mask = aa_attention_mask[seg_start:seg_end]
        segment_esm_tokens = None
        segment_compressed_tokens = None
        if batch_esm_tokens is not None:
            segment_esm_tokens = batch_esm_tokens[seg_start:seg_end]
        if batch_compressed_tokens is not None:
            segment_compressed_tokens = batch_compressed_tokens[seg_start:seg_end]
        (seg_mean, seg_std) = get_sequence_embeddings(
            base_model,
            segment_protein_input_ids,
            segment_protein_attention_mask,
            segment_aa_input_ids,
            segment_aa_attention_mask,
            args["esm_layer"],
            args["enable_fusion"],
            args["contrastive_output_llama_layer"],
            segment_esm_tokens,
            segment_compressed_tokens,
        )
        seg_mean = F.normalize(seg_mean, p=2, dim=-1, eps=1e-06)
        seg_std = F.normalize(seg_std, p=2, dim=-1, eps=1e-06)
        labels = torch.arange(seg_start, seg_end, device=rank)
        loss_mean = loss_fn(segment_output1=seg_mean, batch_output2=desc_mean, labels=labels)
        loss_std = loss_fn(segment_output1=seg_std, batch_output2=desc_std, labels=labels)
        acc_loss += 0.7 * loss_mean + 0.3 * loss_std
        acc_l_mean += loss_mean.detach()
        acc_l_std += loss_std.detach()
    num_seg = args["contrastive_num_segments"]
    return (acc_loss / num_seg, acc_l_mean / num_seg, acc_l_std / num_seg)


def train_epoch_contrast(
    rank: int,
    current_epoch: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    dataloader: DataLoader,
    optimizer: Optimizer,
    scheduler,
    args: Dict[str, Any],
    global_step: int,
    wandb_run,
) -> int:
    model.train()
    ddp_loss = torch.zeros(4).to(rank)
    ddp_gradnorm = torch.zeros(2).to(rank)
    optimizer.zero_grad()
    loss_accum = 0.0
    loss_mean_accum = 0.0
    loss_std_accum = 0.0
    micro_count = 0
    t = tqdm(iter(dataloader)) if rank == 0 else iter(dataloader)
    for batch_idx, data_batch in enumerate(t):
        (loss, loss_mean, loss_std) = contrastive_forward(rank, model, data_batch, args)
        loss_to_back = loss / args["gradient_accumulation_steps"]
        if rank == 0:
            t.set_postfix(
                {
                    "mode": "train",
                    "epoch": f"{current_epoch}/{args['num_epochs']}",
                    "batch_loss": loss.item(),
                    "device": f"rank:{rank}",
                }
            )
        ddp_loss[0] += loss.item()
        ddp_loss[1] += loss_mean.item()
        ddp_loss[2] += loss_std.item()
        ddp_loss[3] += 1
        loss_accum += loss.item()
        loss_mean_accum += loss_mean.item()
        loss_std_accum += loss_std.item()
        micro_count += 1
        should_sync = (batch_idx + 1) % args["gradient_accumulation_steps"] == 0
        sync_ctx = (
            nullcontext() if should_sync or not hasattr(model, "no_sync") else model.no_sync()
        )
        with sync_ctx:
            loss_to_back.backward()
        if should_sync:
            average_gradients(model)
            gradnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float("inf")
                if args["gradient_clipping"] is None
                else args["gradient_clipping"],
            )
            ddp_gradnorm[0] += gradnorm
            ddp_gradnorm[1] += 1
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if rank == 0 and wandb_run is not None:
                avg_loss = loss_accum / max(micro_count, 1)
                avg_loss_mean = loss_mean_accum / max(micro_count, 1)
                avg_loss_std = loss_std_accum / max(micro_count, 1)
                log_payload = {
                    "train/loss": avg_loss,
                    "train/loss_mean": avg_loss_mean,
                    "train/loss_std": avg_loss_std,
                    "train/grad_norm": gradnorm.item() if torch.is_tensor(gradnorm) else gradnorm,
                    "train/lr": optimizer.param_groups[0]["lr"],
                }
                should_log_encore = global_step % 20 == 0
                if should_log_encore:
                    metrics = unwrap_model(model).get_fusion_metrics()
                    if _is_extractor_encore(args):
                        log_payload.update(_collect_extractor_encore_metrics(metrics))
                    elif _is_encore_encore(args):
                        log_payload.update(_collect_encore_encore_metrics(metrics))
                    elif _is_recovery_encore(args):
                        log_payload.update(_collect_recovery_encore_metrics(metrics))
                    else:
                        log_payload.update(
                            {
                                "encore/gamma": metrics.get("gamma", 0.0),
                                "encore/z_in_norm": metrics.get("z_in_norm", 0.0),
                                "encore/delta_norm": metrics.get("delta_norm", 0.0),
                                "encore/rel_strength": metrics.get("rel_strength", 0.0),
                            }
                        )
                        gamma_by_layer = metrics.get("gamma_by_layer", {})
                        if isinstance(gamma_by_layer, dict):
                            for layer_idx, gamma in gamma_by_layer.items():
                                log_payload[f"encore/gamma_layer_{layer_idx}"] = gamma
                wandb_run.log(log_payload, step=global_step)
            loss_accum = 0.0
            loss_mean_accum = 0.0
            loss_std_accum = 0.0
            micro_count = 0
            global_step += 1
    dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
    if rank == 0:
        count = ddp_loss[3]
        print(
            f"[epoch={current_epoch}/{args['num_epochs']}, train_loss={ddp_loss[0] / count}, epoch_lr={optimizer.param_groups[0]['lr']}, epoch_gradnorm={ddp_gradnorm[0] / ddp_gradnorm[1]}]"
        )
        if ddp_loss[0] != ddp_loss[0]:
            raise ValueError("NaN detected in training loss.")
    return global_step


def eval_epoch_contrast(
    rank: int,
    current_epoch: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    dataloader: DataLoader,
    args: Dict[str, Any],
    global_step: int,
    wandb_run,
):
    model.eval()
    ddp_loss = torch.zeros(4).to(rank)
    t = tqdm(iter(dataloader)) if rank == 0 else iter(dataloader)
    for data_batch in t:
        with torch.no_grad():
            (loss, loss_mean, loss_std) = contrastive_forward(rank, model, data_batch, args)
            if rank == 0:
                t.set_postfix(
                    {
                        "mode": "eval",
                        "epoch": f"{current_epoch}/{args['num_epochs']}",
                        "batch_loss": loss.item(),
                        "device": f"rank:{rank}",
                    }
                )
            ddp_loss[0] += loss.item()
            ddp_loss[1] += loss_mean.item()
            ddp_loss[2] += loss_std.item()
            ddp_loss[3] += 1
    dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
    if rank == 0:
        count = ddp_loss[3]
        eval_loss = ddp_loss[0] / count
        eval_loss_mean = ddp_loss[1] / count
        eval_loss_std = ddp_loss[2] / count
        print(f"[epoch={current_epoch}/{args['num_epochs']}, eval_loss={eval_loss}]")
        if wandb_run is not None:
            wandb_run.log(
                {
                    "eval/loss": eval_loss,
                    "eval/loss_mean": eval_loss_mean,
                    "eval/loss_std": eval_loss_std,
                },
                step=global_step,
            )


def instruct_forward(
    rank: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    data_batch: Dict[str, Any],
    args: Dict[str, Any],
) -> torch.Tensor:
    labels = data_batch["labels"].to(rank)
    outputs = model(
        input_ids=data_batch["input_ids"].to(rank),
        attention_mask=data_batch["attention_mask"].to(rank),
        protein_input_ids=data_batch["protein_input_ids"].to(rank),
        protein_attention_mask=data_batch["protein_attention_mask"].to(rank),
        aa_input_ids=data_batch["aa_input_ids"].to(rank),
        aa_attention_mask=data_batch["aa_attention_mask"].to(rank),
        esm_layer=args["esm_layer"],
        labels=None,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    logits = outputs.logits.float()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100
    )


def train_epoch_instruct(
    rank: int,
    current_epoch: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    dataloader: DataLoader,
    optimizer: Optimizer,
    scheduler,
    args: Dict[str, Any],
    global_step: int,
    wandb_run,
) -> int:
    model.train()
    ddp_loss = torch.zeros(2).to(rank)
    ddp_gradnorm = torch.zeros(2).to(rank)
    optimizer.zero_grad()
    loss_accum = 0.0
    micro_count = 0
    t = tqdm(iter(dataloader)) if rank == 0 else iter(dataloader)
    for batch_idx, data_batch in enumerate(t):
        loss = instruct_forward(rank, model, data_batch, args)
        loss = loss / args["gradient_accumulation_steps"]
        if rank == 0:
            t.set_postfix(
                {
                    "mode": "train",
                    "epoch": f"{current_epoch}/{args['num_epochs']}",
                    "batch_loss": loss.item() * args["gradient_accumulation_steps"],
                    "device": f"rank:{rank}",
                }
            )
        ddp_loss[0] += loss.item() * args["gradient_accumulation_steps"]
        ddp_loss[1] += 1
        loss_accum += loss.item() * args["gradient_accumulation_steps"]
        micro_count += 1
        should_sync = (batch_idx + 1) % args["gradient_accumulation_steps"] == 0
        sync_ctx = (
            nullcontext() if should_sync or not hasattr(model, "no_sync") else model.no_sync()
        )
        with sync_ctx:
            loss.backward()
        if should_sync:
            gradnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float("inf")
                if args["gradient_clipping"] is None
                else args["gradient_clipping"],
            )
            ddp_gradnorm[0] += gradnorm
            ddp_gradnorm[1] += 1
            if rank == 0 and wandb_run is not None:
                avg_loss = loss_accum / max(micro_count, 1)
                log_payload = {
                    "train/loss": avg_loss,
                    "train/grad_norm": gradnorm.item() if torch.is_tensor(gradnorm) else gradnorm,
                    "train/lr": optimizer.param_groups[0]["lr"],
                }
                should_log_encore = global_step % 20 == 0
                if should_log_encore:
                    base_model = unwrap_model(model)
                    metrics = base_model.get_fusion_metrics()
                    if _is_extractor_encore(args):
                        log_payload.update(_collect_extractor_encore_metrics(metrics))
                    elif _is_encore_encore(args):
                        log_payload.update(_collect_encore_encore_metrics(metrics))
                    elif _is_recovery_encore(args):
                        log_payload.update(_collect_recovery_encore_metrics(metrics))
                    else:
                        gamma_grad = None
                        gamma_requires_grad = None
                        fusion = getattr(base_model, "fusion", None)
                        if fusion is not None:
                            if hasattr(fusion, "gamma"):
                                gamma_requires_grad = fusion.gamma.requires_grad
                            elif isinstance(fusion, torch.nn.ModuleList):
                                gamma_requires_grad = any(
                                    (
                                        hasattr(module, "gamma") and module.gamma.requires_grad
                                        for module in fusion
                                    )
                                )
                        log_payload.update(
                            {
                                "encore/gamma": metrics.get("gamma", 0.0),
                                "encore/gamma_grad": gamma_grad if gamma_grad is not None else 0.0,
                                "encore/gamma_requires_grad": 1.0 if gamma_requires_grad else 0.0,
                                "encore/z_in_norm": metrics.get("z_in_norm", 0.0),
                                "encore/delta_norm": metrics.get("delta_norm", 0.0),
                                "encore/rel_strength": metrics.get("rel_strength", 0.0),
                            }
                        )
                        gamma_by_layer = metrics.get("gamma_by_layer", {})
                        if isinstance(gamma_by_layer, dict):
                            for layer_idx, gamma in gamma_by_layer.items():
                                log_payload[f"encore/gamma_layer_{layer_idx}"] = gamma
                wandb_run.log(log_payload, step=global_step)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            micro_count = 0
            global_step += 1
    dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
    if rank == 0:
        print(
            f"[epoch={current_epoch}/{args['num_epochs']}, train_loss={ddp_loss[0] / ddp_loss[1]}, epoch_lr={optimizer.param_groups[0]['lr']}, epoch_gradnorm={ddp_gradnorm[0] / ddp_gradnorm[1]}]"
        )
        if ddp_loss[0] != ddp_loss[0]:
            raise ValueError("NaN detected in training loss.")
    return global_step


def eval_epoch_instruct(
    rank: int,
    current_epoch: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    dataloader: DataLoader,
    args: Dict[str, Any],
    global_step: int,
    wandb_run,
):
    model.eval()
    ddp_loss = torch.zeros(2).to(rank)
    t = tqdm(iter(dataloader)) if rank == 0 else iter(dataloader)
    for data_batch in t:
        with torch.no_grad():
            loss = instruct_forward(rank, model, data_batch, args)
            if rank == 0:
                t.set_postfix(
                    {
                        "mode": "eval",
                        "epoch": f"{current_epoch}/{args['num_epochs']}",
                        "batch_loss": loss.item(),
                        "device": f"rank:{rank}",
                    }
                )
            ddp_loss[0] += loss.item()
            ddp_loss[1] += 1
    dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
    if rank == 0:
        eval_loss = ddp_loss[0] / ddp_loss[1]
        print(f"[epoch={current_epoch}/{args['num_epochs']}, eval_loss={eval_loss}]")
        if wandb_run is not None:
            wandb_run.log({"eval/loss": eval_loss}, step=global_step)


def train_on_device(rank: int, world_size: int, args: Dict[str, Any]):
    setup(rank, world_size)
    esm_tokenizer = AutoTokenizer.from_pretrained(args["esm_path"])
    llama_tokenizer = AutoTokenizer.from_pretrained(
        args["llama_path"], pad_token="<|reserved_special_token_0|>"
    )
    mode = "contrast" if args["stage"] == "contrast" else "train"
    is_contrast = args["stage"] == "contrast"
    truncate_strategy = "head" if is_contrast else "random"
    drop_last = is_contrast
    train_dataset = Prot2TextLightDataset(
        csv_path=os.path.join(args["root_csv_dir"], f"{args['train_split']}.csv")
    )
    if args["debug_trim_train_split"]:
        train_dataset.data = train_dataset.data[: args["debug_trim_train_split"]]
    train_sampler = DistributedSampler(
        train_dataset, rank=rank, num_replicas=world_size, shuffle=True
    )
    train_collater = Prot2TextEncoreCollater(
        sequence_tokenizer=esm_tokenizer,
        description_tokenizer=llama_tokenizer,
        mode=mode,
        include_text_fields=args["include_text_fields"],
        name_dropout=0.0 if is_contrast else args["name_dropout"],
        taxonomy_dropout=0.0 if is_contrast else args["taxonomy_dropout"],
        max_sequence_length=args["max_sequence_length"],
        max_description_length=args["max_description_length"],
        max_aa_tokens=args["max_aa_tokens"],
        protein_token_count=args["num_protein_tokens"],
        sequence_truncate_strategy=truncate_strategy,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args["batch_size_per_device"],
        sampler=train_sampler,
        collate_fn=train_collater,
        num_workers=4,
        pin_memory=True,
        shuffle=False,
        drop_last=drop_last,
    )
    print(f"Train dataset loaded on rank:{rank}")
    eval_dataset = Prot2TextLightDataset(
        csv_path=os.path.join(args["root_csv_dir"], f"{args['eval_split']}.csv")
    )
    if args["debug_trim_eval_split"]:
        eval_dataset.data = eval_dataset.data[: args["debug_trim_eval_split"]]
    eval_sampler = DistributedSampler(
        eval_dataset, rank=rank, num_replicas=world_size, shuffle=False
    )
    eval_collater = Prot2TextEncoreCollater(
        sequence_tokenizer=esm_tokenizer,
        description_tokenizer=llama_tokenizer,
        mode=mode,
        include_text_fields=args["include_text_fields"],
        name_dropout=0.0,
        taxonomy_dropout=0.0,
        max_sequence_length=args["max_sequence_length"],
        max_description_length=args["max_description_length"],
        max_aa_tokens=args["max_aa_tokens"],
        protein_token_count=args["num_protein_tokens"],
        sequence_truncate_strategy=truncate_strategy,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args["batch_size_per_device"],
        sampler=eval_sampler,
        collate_fn=eval_collater,
        num_workers=4,
        pin_memory=True,
        shuffle=False,
        drop_last=drop_last,
    )
    print(f"Eval dataset loaded on rank:{rank}")
    torch.cuda.set_device(rank)
    model = build_model(args, rank=rank)
    if args["stage"] == "instruct":
        model = maybe_apply_lora(model, args)
        base_model = unwrap_model(model)
        if hasattr(base_model, "global_tokens") and str(
            args.get("encore_version", "pooling_exit")
        ).lower() not in ("extractor_exit", "recovery_exit", "encore_exit"):
            base_model.global_tokens.requires_grad_(True)
        enable_grad_checkpointing(model.llama_decoder)
        if hasattr(model.llama_decoder, "enable_input_require_grads"):
            model.llama_decoder.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.llama_decoder.get_input_embeddings().register_forward_hook(
                make_inputs_require_grad
            )
    else:
        model.llama_decoder.requires_grad_(False)
        model.llama_decoder.gradient_checkpointing_disable()
    if args.get("disable_gradient_checkpointing"):
        if hasattr(model.llama_decoder, "gradient_checkpointing_disable"):
            model.llama_decoder.gradient_checkpointing_disable()
        if hasattr(model.esm_encoder, "gradient_checkpointing_disable"):
            model.esm_encoder.gradient_checkpointing_disable()
        print(f"[rank {rank}] gradient checkpointing disabled")
    utils_checkpoint.log_loaded_components(model, args, context=f"[rank {rank}] Loaded", rank=rank)
    model = model.to(rank)
    model = DistributedDataParallel(model)
    model._set_static_graph()
    print(f"DDP model loaded on rank:{rank}")
    log_model_trainables(model, rank)
    param_groups = build_param_groups(unwrap_model(model), args)
    optimizer = AdamW(
        param_groups, lr=args["learning_rate"], betas=(0.9, 0.999), eps=1e-06, fused=True
    )
    steps_per_epoch = len(train_loader) // args["gradient_accumulation_steps"]
    if steps_per_epoch * args["gradient_accumulation_steps"] < len(train_loader):
        steps_per_epoch += 1
    total_steps = steps_per_epoch * args["num_epochs"]
    warmup_steps = int(total_steps * args["warmup_ratio"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    if args["load_optimizer_scheduler_checkpoint_path"]:
        print(f"Loading {args['load_optimizer_scheduler_checkpoint_path']}")
        checkpoint_state_dicts = torch.load(
            args["load_optimizer_scheduler_checkpoint_path"], weights_only=True
        )
        optimizer.load_state_dict(checkpoint_state_dicts["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint_state_dicts["scheduler_state_dict"])
    wandb_run = None
    if rank == 0:
        wandb_run = init_wandb(args)
    start_epoch = int(args.get("resume_start_epoch", 1))
    global_step = steps_per_epoch * max(start_epoch - 1, 0)
    for epoch_idx in range(start_epoch, args["num_epochs"] + 1):
        train_sampler.set_epoch(epoch=epoch_idx)
        if args["stage"] == "contrast":
            global_step = train_epoch_contrast(
                rank,
                epoch_idx,
                model,
                train_loader,
                optimizer,
                scheduler,
                args,
                global_step,
                wandb_run,
            )
            dist.barrier()
            eval_epoch_contrast(rank, epoch_idx, model, eval_loader, args, global_step, wandb_run)
            dist.barrier()
        else:
            global_step = train_epoch_instruct(
                rank,
                epoch_idx,
                model,
                train_loader,
                optimizer,
                scheduler,
                args,
                global_step,
                wandb_run,
            )
            dist.barrier()
            eval_epoch_instruct(rank, epoch_idx, model, eval_loader, args, global_step, wandb_run)
            dist.barrier()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dist.barrier()
        if (
            epoch_idx == 1
            or epoch_idx == args["num_epochs"]
            or epoch_idx % args["save_every_epochs"] == 0
        ):
            if rank == 0:
                epoch_dir = os.path.join(args["save_checkpoint_dir"], f"epoch_{epoch_idx}")
                os.makedirs(epoch_dir, exist_ok=True)
                with open(os.path.join(epoch_dir, "train_args.json"), "w") as f:
                    json.dump(args, f, indent=2, default=str)
                meta = {
                    "epoch_idx": epoch_idx,
                    "global_step": global_step,
                    "stage": args.get("stage"),
                    "saved_at": datetime.now().isoformat(),
                }
                with open(os.path.join(epoch_dir, "checkpoint_meta.json"), "w") as f:
                    json.dump(meta, f, indent=2, default=str)
                base_model = unwrap_model(model)
                base_model.config.compression_type = args["compression_type"]
                base_model.config.pooling_type = args["pooling_type"]
                base_model.config.num_protein_tokens = int(args["num_protein_tokens"])
                base_model.config.esm_layer = int(args["esm_layer"])
                base_model.config.fusion_layer = int(args["fusion_layer"])
                if args.get("fusion_layers_resolved"):
                    base_model.config.fusion_layers = list(args["fusion_layers_resolved"])
                base_model.config.enable_fusion = bool(args["enable_fusion"])
                base_model.config.encore_version = str(args.get("encore_version", "pooling_exit"))
                base_model.config.encore_embed_fusion = bool(args.get("encore_embed_fusion", True))
                base_model.config.encore_use_self_attn = bool(
                    args.get("encore_use_self_attn", False)
                )
                base_model.config.encore_dropout = float(args.get("encore_dropout", 0.1))
                base_model.config.compressor_query_inject_type = str(
                    args.get("compressor_query_inject_type", "low_rank")
                )
                base_model.config.compressor_embed_use_ffn = bool(
                    args.get("compressor_embed_use_ffn", True)
                )
                base_model.config.compressor_embed_ffn_ratio = float(
                    args.get("compressor_embed_ffn_ratio", 4.0)
                )
                base_model.config.compressor_embed_num_heads = args.get(
                    "compressor_embed_num_heads"
                )
                base_model.config.compressor_gate_init = float(
                    args.get("compressor_gate_init", -4.0)
                )
                base_model.config.compressor_gate_channelwise = bool(
                    args.get("compressor_gate_channelwise", True)
                )
                base_model.config.compressor_low_rank = int(args.get("compressor_low_rank", 32))
                base_model.config.extractor_embed_fusion = bool(
                    args.get("extractor_embed_fusion", True)
                )
                base_model.config.extractor_query_inject_type = str(
                    args.get("extractor_query_inject_type", "gated")
                )
                base_model.config.extractor_embed_use_ffn = bool(
                    args.get("extractor_embed_use_ffn", True)
                )
                base_model.config.extractor_embed_ffn_ratio = float(
                    args.get("extractor_embed_ffn_ratio", 4.0)
                )
                base_model.config.extractor_embed_num_heads = args.get("extractor_embed_num_heads")
                base_model.config.extractor_gate_init = float(args.get("extractor_gate_init", -4.0))
                base_model.config.extractor_gate_channelwise = bool(
                    args.get("extractor_gate_channelwise", True)
                )
                base_model.config.extractor_low_rank = int(args.get("extractor_low_rank", 32))
                base_model.config.extractor_query_init_std = float(
                    args.get("extractor_query_init_std", 0.02)
                )
                route_layers_encore = _resolve_encore_route_arg(
                    args, "encore_route_layers", "recovery_route_layers", "15"
                )
                route_gate_init_encore = float(
                    _resolve_encore_route_arg(
                        args, "encore_route_gate_init", "recovery_gate_init", 0.001
                    )
                )
                route_num_heads_encore = _resolve_encore_route_arg(
                    args, "encore_route_num_heads", "recovery_num_heads", None
                )
                route_attn_dropout_encore = float(
                    _resolve_encore_route_arg(
                        args, "encore_route_attn_dropout", "recovery_attn_dropout", 0.0
                    )
                )
                route_inject_target_encore = str(
                    _resolve_encore_route_arg(
                        args, "encore_route_inject_target", "recovery_inject_target", "text"
                    )
                )
                route_gate_mode_encore = str(
                    _resolve_encore_route_arg(
                        args, "encore_route_gate_mode", "recovery_gate_mode", "scalar"
                    )
                )
                base_model.config.encore_route_layers = route_layers_encore
                base_model.config.encore_route_gate_init = route_gate_init_encore
                base_model.config.encore_route_num_heads = route_num_heads_encore
                base_model.config.encore_route_attn_dropout = route_attn_dropout_encore
                base_model.config.encore_route_inject_target = route_inject_target_encore
                base_model.config.encore_route_gate_mode = route_gate_mode_encore
                base_model.config.recovery_route_layers = route_layers_encore
                base_model.config.recovery_gate_init = route_gate_init_encore
                base_model.config.recovery_num_heads = route_num_heads_encore
                base_model.config.recovery_attn_dropout = route_attn_dropout_encore
                base_model.config.recovery_inject_target = route_inject_target_encore
                base_model.config.recovery_gate_mode = route_gate_mode_encore
                base_model.config.encore_gate_tau = float(args.get("encore_gate_tau", 0.18))
                base_model.config.encore_gate_slope = float(args.get("encore_gate_slope", 8.0))
                base_model.config.encore_gamma_max = float(args.get("encore_gamma_max", 0.1))
                base_model.config.encore_gate_gamma_min = float(
                    args.get("encore_gate_gamma_min", 0.0)
                )
                base_model.config.encore_gate_use_zscore = bool(
                    args.get("encore_gate_use_zscore", False)
                )
                base_model.config.encore_gate_sigma_default = float(
                    args.get("encore_gate_sigma_default", 0.001)
                )
                base_model.config.encore_gate_sigma_floor = float(
                    args.get("encore_gate_sigma_floor", 0.0001)
                )
                base_model.config.encore_gate_entropy_ema = bool(
                    args.get("encore_gate_entropy_ema", False)
                )
                base_model.config.encore_gate_entropy_ema_decay = float(
                    args.get("encore_gate_entropy_ema_decay", 0.9)
                )
                base_model.config.encore_gate_warmup_steps = int(
                    args.get("encore_gate_warmup_steps", 1200)
                )
                base_model.config.encore_norm_cap_eps = float(args.get("encore_norm_cap_eps", 0.1))
                base_model.config.encore_delta_orth = bool(args.get("encore_delta_orth", False))
                model_state_dict = model.module.state_dict()
                model_state_dict = _strip_state_dict_prefixes(model_state_dict)
                model_state_dict = _filter_checkpoint_state_dict(
                    model_state_dict, exclude_esm=args.get("esm_tuning") != "full"
                )
                model_checkpoint_path = os.path.join(epoch_dir, f"model_checkpoint_{epoch_idx}.pt")
                torch.save(model_state_dict, model_checkpoint_path)
                print(f"Saving {model_checkpoint_path}")
                if args["stage"] == "instruct" and args.get("use_lora"):
                    adapter_checkpoint_dir = os.path.join(epoch_dir, "adapter_checkpoint")
                    model.module.save_pretrained(adapter_checkpoint_dir)
                    print(f"Saving {adapter_checkpoint_dir}")
                base_model = unwrap_model(model)
                esm_encoder = getattr(base_model, "esm_encoder", None)
                if esm_encoder is not None and hasattr(esm_encoder, "peft_config"):
                    esm_adapter_checkpoint_dir = os.path.join(epoch_dir, "esm_adapter_checkpoint")
                    esm_encoder.save_pretrained(esm_adapter_checkpoint_dir)
                    print(f"Saving {esm_adapter_checkpoint_dir}")
                optimizer_scheduler_checkpoint_path = os.path.join(
                    epoch_dir, f"optimizer_scheduler_checkpoint_{epoch_idx}.pt"
                )
                torch.save(
                    {
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    },
                    optimizer_scheduler_checkpoint_path,
                )
                print(f"Saving {optimizer_scheduler_checkpoint_path}")
            dist.barrier()
    if wandb_run is not None:
        wandb_run.finish()
    cleanup()


def train_distributed(args: Dict[str, Any]):
    torch.multiprocessing.spawn(
        train_on_device, args=(args["world_size"], args), nprocs=args["world_size"], join=True
    )


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["LOGURU_LEVEL"] = "INFO"
    parsed_args = argParser.parse_args()
    parsed_args.world_size = torch.cuda.device_count()
    set_seed(parsed_args.random_seed)
    apply_stage2_only_args(parsed_args.__dict__)
    apply_route_only_no_fusion_args(parsed_args.__dict__)
    if parsed_args.resume_dir:
        parsed_args.save_checkpoint_dir = os.path.abspath(parsed_args.resume_dir)
    else:
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        path_parts = [parsed_args.save_checkpoint_dir, parsed_args.compression_type]
        if parsed_args.compression_type != "fps":
            path_parts.append(parsed_args.pooling_type)
        path_parts.append(timestamp)
        parsed_args.save_checkpoint_dir = os.path.join(*path_parts)
        if not os.path.exists(parsed_args.save_checkpoint_dir):
            os.makedirs(parsed_args.save_checkpoint_dir, exist_ok=True)
    apply_resume_args(parsed_args.__dict__)
    print("####################")
    for key, value in parsed_args.__dict__.items():
        print(f"{key}: {value}")
    print("####################")
    train_distributed(parsed_args.__dict__)


if __name__ == "__main__":
    main()
