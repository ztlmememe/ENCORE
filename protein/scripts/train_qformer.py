"""Q-Former baseline training script for contrastive alignment and instruction tuning."""

import argparse
import json
from datetime import datetime
import os
import random
import warnings
from typing import Any, Dict, Optional, Union
from contextlib import nullcontext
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
from transformers import AutoTokenizer, EsmModel, LlamaForCausalLM, LlamaModel
from dataset import Prot2TextLightDataset, Prot2TextEncoreCollater
from models import QFormer, QFormerForCausalLM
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
argParser.add_argument("--load_optimizer_scheduler_checkpoint_path", type=str, default="")
argParser.add_argument("--resume_dir", type=str, default="")
argParser.add_argument("--load_esm_adapter_checkpoint_dir", type=str, default="")
argParser.add_argument("--load_adapter_checkpoint_dir", type=str, default="")
argParser.add_argument("--legacy_esm_lora_in_ckpt", type=utils_argparse.str2bool, default=False)
argParser.add_argument(
    "--load_on_cpu",
    type=utils_argparse.str2bool,
    default=True,
    help="Load base model and checkpoints on CPU first to reduce GPU peak memory.",
)
argParser.add_argument("--stage", type=str, choices=["contrast", "instruct"], required=True)
argParser.add_argument("--torch_dtype", type=utils_argparse.str2dtype)
argParser.add_argument("--batch_size_per_device", type=int, required=True)
argParser.add_argument("--num_epochs", type=int, required=True)
argParser.add_argument("--save_every_epochs", type=int, required=True)
argParser.add_argument("--gradient_accumulation_steps", type=int, required=True)
argParser.add_argument("--learning_rate", type=float, required=True)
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
argParser.add_argument("--num_protein_tokens", type=int, required=True)
argParser.add_argument("--esm_layer", type=int, default=-1)
argParser.add_argument("--qformer_layers", type=int, default=2)
argParser.add_argument("--qformer_mlp_ratio", type=float, default=4.0)
argParser.add_argument("--train_qformer", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--contrastive_num_segments", type=int, default=1)
argParser.add_argument("--contrastive_output_llama_layer", type=int, default=16)
argParser.add_argument("--use_lora", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--lora_rank", type=int, default=8)
argParser.add_argument(
    "--llama_lora_target", type=str, choices=["self_attn", "self_attn_mlp"], default="self_attn_mlp"
)
argParser.add_argument("--use_wandb", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--wandb_project", type=str, default="Prot2Text-V2")
argParser.add_argument("--wandb_run_name", type=str, default=None)
argParser.add_argument("--wandb_entity", type=str, default=None)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _strip_state_dict_prefixes(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return utils_checkpoint.strip_state_dict_prefixes(state_dict)


def _filter_checkpoint_state_dict(
    state_dict: Dict[str, torch.Tensor], *, exclude_esm: bool
) -> Dict[str, torch.Tensor]:
    return utils_checkpoint.filter_non_base_state_dict(
        state_dict, exclude_llm=True, exclude_esm=exclude_esm
    )


def _extract_esm_lora_state(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return {}
    extracted: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if not key.startswith("esm_encoder."):
            continue
        if "lora_" not in key:
            continue
        stripped = key[len("esm_encoder.") :]
        extracted[stripped] = value
    return extracted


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
            "num_protein_tokens": args["num_protein_tokens"],
            "esm_layer": args["esm_layer"],
            "qformer_layers": args["qformer_layers"],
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


def build_model(args: Dict[str, Any], rank: Optional[int] = None) -> QFormerForCausalLM:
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
        low_cpu_mem_usage=True,
        local_files_only=False,
        attn_implementation=attn_impl,
    )
    qformer = QFormer(
        num_queries=args["num_protein_tokens"],
        hidden_size=llama_decoder.config.hidden_size,
        num_heads=llama_decoder.config.num_attention_heads,
        num_layers=args["qformer_layers"],
        mlp_ratio=args["qformer_mlp_ratio"],
        kv_input_dim=esm_encoder.config.hidden_size,
    )
    qformer.to(args["torch_dtype"])
    print("Using Q-Former (no extra LayerNorm/scale).")
    model = QFormerForCausalLM(
        esm_encoder=esm_encoder, qformer=qformer, llama_decoder=llama_decoder
    )
    if args.get("stage") == "instruct":

        def _get_input_embeddings(self):
            return self.llama_decoder.get_input_embeddings()

        def _set_input_embeddings(self, new_embeddings):
            return self.llama_decoder.set_input_embeddings(new_embeddings)

        model.get_input_embeddings = _get_input_embeddings.__get__(model, type(model))
        model.set_input_embeddings = _set_input_embeddings.__get__(model, type(model))

    def maybe_wrap_esm_lora(use_load_params: bool) -> None:
        if hasattr(model.esm_encoder, "peft_config"):
            return
        from peft import get_peft_model, LoraConfig

        lora_rank = args["esm_load_lora_rank"] if use_load_params else args["esm_lora_rank"]
        lora_alpha = args["esm_load_lora_alpha"] if use_load_params else args["esm_lora_alpha"]
        lora_dropout = (
            args["esm_load_lora_dropout"] if use_load_params else args["esm_lora_dropout"]
        )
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
        maybe_wrap_esm_lora(use_load_params=True)
    if args.get("load_esm_adapter_checkpoint_dir"):
        from peft import PeftModel

        model.esm_encoder = PeftModel.from_pretrained(
            model.esm_encoder,
            args["load_esm_adapter_checkpoint_dir"],
            is_trainable=True,
            device_map="cpu" if load_on_cpu else {"": rank},
        )
    if args["load_model_checkpoint_path"]:
        print(f"Loading {args['load_model_checkpoint_path']}")
        model_state_dict = torch.load(
            args["load_model_checkpoint_path"],
            weights_only=True,
            map_location="cpu" if load_on_cpu else f"cuda:{rank}",
        )
        model_state_dict = _strip_state_dict_prefixes(model_state_dict)
        esm_lora_state = {}
        if args.get("legacy_esm_lora_in_ckpt"):
            esm_lora_state = _extract_esm_lora_state(model_state_dict)
            if esm_lora_state:
                for key in list(model_state_dict.keys()):
                    if key.startswith("esm_encoder.") and "lora_" in key:
                        model_state_dict.pop(key, None)
        (missing, unexpected) = model.load_state_dict(model_state_dict, strict=False)
        if missing:
            utils_checkpoint.log_missing_keys(missing, context="")
        if unexpected:
            print(f"Unexpected keys: {len(unexpected)}")
        if esm_lora_state:
            try:
                from peft.utils.save_and_load import set_peft_model_state_dict

                if hasattr(model.esm_encoder, "peft_config"):
                    set_peft_model_state_dict(
                        model.esm_encoder, esm_lora_state, adapter_name="default"
                    )
                    print(f"Loaded legacy ESM LoRA from checkpoint ({len(esm_lora_state)} keys)")
                else:
                    print("Warning: legacy ESM LoRA found but esm_encoder is not a PEFT model.")
            except Exception as exc:
                print(f"Warning: failed to load legacy ESM LoRA from checkpoint ({exc})")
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


def maybe_apply_lora(model: QFormerForCausalLM, args: Dict[str, Any]):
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
    if args.get("train_qformer"):
        base_model = model.base_model if hasattr(model, "base_model") else model
        qformer = getattr(base_model, "qformer", None)
        if qformer is not None:
            qformer.requires_grad_(True)
            print("Enabling Q-Former training with LoRA.")
    model.print_trainable_parameters()
    return model


def get_description_embeddings(
    model: QFormerForCausalLM,
    description_input_ids: torch.Tensor,
    description_attention_mask: torch.Tensor,
    output_llama_layer: int,
) -> torch.Tensor:
    llama_model: LlamaModel = model.llama_decoder.model
    layers = getattr(llama_model, "layers", None)
    if layers is None:
        raise AttributeError("LlamaModel has no attribute 'layers'")
    layer_idx = output_llama_layer
    if layer_idx < 0:
        layer_idx = len(layers) + layer_idx
    if layer_idx < 0 or layer_idx >= len(layers):
        raise ValueError(f"Invalid contrastive_output_llama_layer: {output_llama_layer}")
    captured: Dict[str, torch.Tensor] = {}

    def capture_hidden_state(_, __, output):
        if isinstance(output, tuple):
            captured["hidden_states"] = output[0]
        else:
            captured["hidden_states"] = output

    handle = layers[layer_idx].register_forward_hook(capture_hidden_state)
    try:
        llama_model(
            input_ids=description_input_ids,
            attention_mask=description_attention_mask,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=False,
        )
    finally:
        handle.remove()
    hidden_states = captured.get("hidden_states")
    if hidden_states is None:
        raise RuntimeError("Failed to capture Llama hidden states for contrastive readout.")
    return readout_mean_std(embeddings=hidden_states, attention_mask=description_attention_mask)


def get_sequence_embeddings(
    model: QFormerForCausalLM,
    protein_input_ids: torch.Tensor,
    protein_attention_mask: torch.Tensor,
    esm_layer: int,
    output_llama_layer: int,
) -> torch.Tensor:
    esm_tokens = model.compute_esm_tokens(
        protein_input_ids=protein_input_ids,
        protein_attention_mask=protein_attention_mask,
        esm_layer=esm_layer,
        train_esm=bool(getattr(model, "train_esm", False)),
    )
    qformer_tokens = model.qformer(esm_tokens, protein_attention_mask)
    placeholder_id = model.config.placeholder_id
    (bsz, num_tokens, _) = qformer_tokens.shape
    prompt_input_ids = torch.full(
        (bsz, num_tokens), placeholder_id, device=protein_input_ids.device, dtype=torch.long
    )
    prompt_attention_mask = torch.ones(
        (bsz, num_tokens), device=protein_input_ids.device, dtype=torch.long
    )
    hidden_states = model.forward_features_partial(
        input_ids=prompt_input_ids,
        inputs_embeds=qformer_tokens.to(model.llama_decoder.dtype),
        attention_mask=prompt_attention_mask,
        target_layer_idx=output_llama_layer,
    )
    return readout_mean_std(hidden_states, prompt_attention_mask)


def contrastive_forward(
    rank: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    data_batch: Dict[str, Any],
    args: Dict[str, Any],
) -> torch.Tensor:
    protein_input_ids = data_batch["protein_input_ids"].to(rank)
    protein_attention_mask = data_batch["protein_attention_mask"].to(rank)
    description_input_ids = data_batch["description_input_ids"].to(rank)
    description_attention_mask = data_batch["description_attention_mask"].to(rank)
    base_model = unwrap_model(model)
    batch_size = protein_input_ids.size(0)
    segment_size = batch_size // args["contrastive_num_segments"]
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
    for segment_id in range(args["contrastive_num_segments"]):
        seg_start = segment_id * segment_size
        seg_end = (segment_id + 1) * segment_size
        segment_protein_input_ids = protein_input_ids[seg_start:seg_end]
        segment_protein_attention_mask = protein_attention_mask[seg_start:seg_end]
        (seg_mean, seg_std) = get_sequence_embeddings(
            base_model,
            segment_protein_input_ids,
            segment_protein_attention_mask,
            args["esm_layer"],
            args["contrastive_output_llama_layer"],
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
                if global_step % 20 == 0:
                    metrics = unwrap_model(model).get_fusion_metrics()
                    log_payload.update(
                        {
                            "encore/z_in_norm": metrics.get("z_in_norm", 0.0),
                            "encore/delta_norm": metrics.get("delta_norm", 0.0),
                            "encore/rel_strength": metrics.get("rel_strength", 0.0),
                        }
                    )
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
        labels=None,
        protein_input_ids=data_batch["protein_input_ids"].to(rank),
        protein_attention_mask=data_batch["protein_attention_mask"].to(rank),
        esm_layer=args["esm_layer"],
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
        if batch_idx == 0 and rank == 0:
            print("loss:", loss)
            print("loss.requires_grad:", loss.requires_grad)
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
                if global_step % 20 == 0:
                    base_model = unwrap_model(model)
                    metrics = base_model.get_fusion_metrics()
                    log_payload.update(
                        {
                            "encore/z_in_norm": metrics.get("z_in_norm", 0.0),
                            "encore/delta_norm": metrics.get("delta_norm", 0.0),
                            "encore/rel_strength": metrics.get("rel_strength", 0.0),
                        }
                    )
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
        protein_token_count=args["num_protein_tokens"],
        sequence_truncate_strategy=truncate_strategy,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args["batch_size_per_device"],
        sampler=train_sampler,
        collate_fn=train_collater,
        num_workers=8,
        pin_memory=True,
        shuffle=False,
        drop_last=drop_last,
        persistent_workers=True,
        prefetch_factor=4,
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
        protein_token_count=args["num_protein_tokens"],
        sequence_truncate_strategy=truncate_strategy,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args["batch_size_per_device"],
        sampler=eval_sampler,
        collate_fn=eval_collater,
        num_workers=8,
        pin_memory=True,
        shuffle=False,
        drop_last=drop_last,
        persistent_workers=True,
        prefetch_factor=4,
    )
    print(f"Eval dataset loaded on rank:{rank}")
    torch.cuda.set_device(rank)
    model = build_model(args, rank=rank)
    print(f"Model is loaded. Llama Decoder dtype is: {model.llama_decoder.dtype}")
    if model.llama_decoder.dtype == torch.float16:
        raise ValueError(
            "FATAL: Model is still in float16! Please check 'load_model' or 'from_pretrained' calls."
        )
    model.llama_decoder.config.pad_token_id = llama_tokenizer.pad_token_id
    if args["stage"] == "instruct":
        model = maybe_apply_lora(model, args)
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
    optimizer = AdamW(
        model.parameters(), lr=args["learning_rate"], betas=(0.9, 0.999), eps=1e-06, fused=True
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
                base_model.config.num_protein_tokens = int(args["num_protein_tokens"])
                base_model.config.qformer_layers = int(args["qformer_layers"])
                base_model.config.qformer_mlp_ratio = float(args["qformer_mlp_ratio"])
                base_model.config.esm_layer = int(args["esm_layer"])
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


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["LOGURU_LEVEL"] = "INFO"
    parsed_args = argParser.parse_args()
    parsed_args.world_size = torch.cuda.device_count()
    set_seed(parsed_args.random_seed)
    if parsed_args.resume_dir:
        parsed_args.save_checkpoint_dir = os.path.abspath(parsed_args.resume_dir)
    else:
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        parsed_args.save_checkpoint_dir = os.path.join(
            parsed_args.save_checkpoint_dir, f"checkpoints_{timestamp}"
        )
        if not os.path.exists(parsed_args.save_checkpoint_dir):
            os.makedirs(parsed_args.save_checkpoint_dir, exist_ok=True)
    apply_resume_args(parsed_args.__dict__)
    print("####################")
    for key, value in parsed_args.__dict__.items():
        print(f"{key}: {value}")
    print("####################")
    train_distributed(parsed_args.__dict__)
