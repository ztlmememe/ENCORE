"""
Stage 2 - instruction tuning training script for ESM-LLAMA protein description
generation on Esm2LlamaInstructForCausalLM model.

With LoRA.

DistributedDataParallel training script implemented from scratch.

The script currently supports gradient accumulation, AutoMixedPrecision,
inter-epoch evaluation.

The script currently does not support save/load pretrained, gradient checkpointing
or generation under FSDP.

reference for AMP: https://pytorch.org/tutorials/recipes/recipes/amp_recipe.html

* The script is designed for multi-GPU parallelism on single node.
* On the cluster, print(...) will go to stdout and tqdm(...) will go to stderr.
"""

import argparse
import json
from contextlib import nullcontext
from datetime import datetime
import os
import warnings
from typing import Any, Dict, Optional, Union
from peft import get_peft_model, LoraConfig
from peft.peft_model import PeftModel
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
from transformers import AutoTokenizer
from transformers import EsmModel, LlamaForCausalLM

warnings.filterwarnings("ignore", message=".*pyg-lib.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*torch_geometric.*", category=UserWarning)
from dataset import Prot2TextLightDataset, Prot2TextLightCollater
from models import ModalityAdapter, ModalityAdapterConfig, Esm2LlamaInstructForCausalLM
import scripts.utils_argparse as utils_argparse
import scripts.utils_checkpoint as utils_checkpoint

argParser = argparse.ArgumentParser()
argParser.add_argument("--esm_path", type=str)
argParser.add_argument("--llama_path", type=str)
argParser.add_argument("--root_csv_dir", type=str)
argParser.add_argument("--save_checkpoint_dir", type=str)
argParser.add_argument("--load_model_checkpoint_path", type=str, default="")
argParser.add_argument("--load_adapter_checkpoint_dir", type=str, default="")
argParser.add_argument("--load_esm_adapter_checkpoint_dir", type=str, default="")
argParser.add_argument("--load_optimizer_scheduler_checkpoint_path", type=str, default="")
argParser.add_argument("--resume_dir", type=str, default="")
argParser.add_argument(
    "--load_on_cpu",
    type=utils_argparse.str2bool,
    default=False,
    help="Load base model and checkpoint on CPU first to avoid GPU peak memory.",
)
argParser.add_argument("--torch_dtype", type=utils_argparse.str2dtype)
argParser.add_argument("--batch_size_per_device", type=int)
argParser.add_argument("--num_epochs", type=int)
argParser.add_argument("--save_every_epochs", type=int)
argParser.add_argument("--gradient_accumulation_steps", type=int)
argParser.add_argument("--learning_rate", type=float)
argParser.add_argument("--gradient_clipping", type=float, default=None)
argParser.add_argument(
    "--disable_gradient_checkpointing", type=utils_argparse.str2bool, default=False
)
argParser.add_argument("--warmup_ratio", type=float, default=0.06)
argParser.add_argument("--random_seed", type=int)
argParser.add_argument("--fix_modality_adapter", type=utils_argparse.str2bool)
argParser.add_argument("--lora_rank", type=int)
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
argParser.add_argument("--include_text_fields", type=utils_argparse.str2bool)
argParser.add_argument("--name_dropout", type=float)
argParser.add_argument("--taxonomy_dropout", type=float)
argParser.add_argument("--train_split", type=str)
argParser.add_argument("--eval_split", type=str)
argParser.add_argument("--debug_trim_train_split", type=int, default=None)
argParser.add_argument("--debug_trim_eval_split", type=int, default=None)
argParser.add_argument("--use_wandb", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--wandb_project", type=str, default="Prot2Text-V2")
argParser.add_argument("--wandb_run_name", type=str, default=None)
argParser.add_argument("--wandb_entity", type=str, default=None)
argParser.add_argument(
    "--llama_lora_target", type=str, choices=["self_attn", "self_attn_mlp"], default="self_attn_mlp"
)


def init_wandb(args: Dict[str, Any]):
    if not args.get("use_wandb"):
        return None
    import wandb

    run = wandb.init(
        project=args.get("wandb_project"),
        name=args.get("wandb_run_name"),
        entity=args.get("wandb_entity"),
    )
    return run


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


def load_model(args: Dict[str, Any], rank: int) -> PeftModel:
    """
    Standard API for different models. Used in both `train` and `generate`.
    Load base model of the given name, and load weights from the checkpoint path
    if provided.
    """
    print(f"[Rank {rank}] Entering load_model")
    utils_checkpoint.log_load_plan(args, context=f"[Rank {rank}] Load", rank=rank)
    device_string = f"cuda:{rank}"
    load_on_cpu = bool(args.get("load_on_cpu"))
    device_map = "cpu" if load_on_cpu else {"": rank}
    device_label = "CPU" if load_on_cpu else device_string
    print(f"[Rank {rank}] Loading ESM on {device_label}...")
    esm_encoder = EsmModel.from_pretrained(
        args["esm_path"],
        add_pooling_layer=False,
        torch_dtype=args["torch_dtype"],
        device_map=device_map,
        low_cpu_mem_usage=True,
        local_files_only=False,
    )

    def maybe_wrap_esm_lora(use_load_params: bool) -> None:
        nonlocal esm_encoder
        if hasattr(esm_encoder, "peft_config"):
            return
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
        esm_encoder = get_peft_model(esm_encoder, lora_config)

    load_esm_tuning = args.get("esm_load_tuning", "auto")
    if load_esm_tuning == "auto":
        load_esm_tuning = args.get("esm_tuning")
    if load_esm_tuning == "lora":
        if args.get("load_esm_adapter_checkpoint_dir"):
            print(f"[Rank {rank}] Loading ESM adapter {args['load_esm_adapter_checkpoint_dir']}")
            esm_encoder = PeftModel.from_pretrained(
                esm_encoder,
                args["load_esm_adapter_checkpoint_dir"],
                is_trainable=True,
                device_map=device_map,
            )
        else:
            maybe_wrap_esm_lora(use_load_params=True)
    print(f"[Rank {rank}] Loading Llama on {device_label}...")
    llama_decoder = LlamaForCausalLM.from_pretrained(
        args["llama_path"],
        torch_dtype=args["torch_dtype"],
        device_map=device_map,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
        local_files_only=False,
    )
    print(f"[Rank {rank}] Base models loaded")
    adapter_config = ModalityAdapterConfig(
        input_dim=esm_encoder.config.hidden_size,
        intermediate_dim=2048,
        output_dim=llama_decoder.config.hidden_size,
    )
    adapter = ModalityAdapter(adapter_config)
    adapter.to(args["torch_dtype"])
    if not load_on_cpu:
        adapter = adapter.to(device_string)
    model = Esm2LlamaInstructForCausalLM(
        esm_encoder=esm_encoder, adapter=adapter, llama_decoder=llama_decoder
    )

    def _get_input_embeddings(self):
        return self.llama_decoder.get_input_embeddings()

    def _set_input_embeddings(self, new_embeddings):
        return self.llama_decoder.set_input_embeddings(new_embeddings)

    model.get_input_embeddings = _get_input_embeddings.__get__(model, type(model))
    model.set_input_embeddings = _set_input_embeddings.__get__(model, type(model))

    def enable_grad_checkpointing(module) -> None:
        if not hasattr(module, "gradient_checkpointing_enable"):
            return
        try:
            module.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            module.gradient_checkpointing_enable()

    if args["load_model_checkpoint_path"]:
        print(f"[Rank {rank}] Loading checkpoint {args['load_model_checkpoint_path']}")
        if load_on_cpu:
            model_state_dict = torch.load(
                args["load_model_checkpoint_path"], weights_only=True, map_location="cpu"
            )
        else:
            try:
                model_state_dict = torch.load(
                    args["load_model_checkpoint_path"],
                    weights_only=True,
                    map_location=device_string,
                )
            except Exception as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                print(f"[Rank {rank}] GPU load OOM, retrying on CPU.")
                torch.cuda.empty_cache()
                model_state_dict = torch.load(
                    args["load_model_checkpoint_path"], weights_only=True, map_location="cpu"
                )
        model_state_dict = _strip_state_dict_prefixes(model_state_dict)
        (missing, unexpected) = model.load_state_dict(model_state_dict, strict=False)
        if missing:
            utils_checkpoint.log_missing_keys(missing, context=f"[Rank {rank}]", rank=rank)
        if unexpected:
            print(f"[Rank {rank}] Unexpected keys: {len(unexpected)}")
        del model_state_dict
    if args["load_adapter_checkpoint_dir"]:
        print(f"[Rank {rank}] Loading adapter {args['load_adapter_checkpoint_dir']}")
        model = PeftModel.from_pretrained(
            model,
            args["load_adapter_checkpoint_dir"],
            is_trainable=True,
            device_map="cpu" if load_on_cpu else {"": rank},
        )
    else:
        print(f"[Rank {rank}] Initializing LoRA adapter")
        llama_targets = [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ]
        if args.get("llama_lora_target") == "self_attn_mlp":
            llama_targets.extend(["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"])
        lora_config = LoraConfig(
            r=args["lora_rank"],
            lora_alpha=args["lora_rank"] * 2,
            lora_dropout=0.1,
            bias="none",
            init_lora_weights=True,
            target_modules=llama_targets,
            modules_to_save=["adapter.fc1", "adapter.fc2"]
            if not args["fix_modality_adapter"]
            else None,
        )
        if isinstance(model, PeftModel) or hasattr(model, "peft_config"):
            print(f"[Rank {rank}] PEFT adapter already present, skipping LoRA init.")
        else:
            model = get_peft_model(model, lora_config)
    if hasattr(model, "base_model"):
        if args.get("esm_tuning") == "full":
            model.base_model.esm_encoder.requires_grad_(True)
            enable_grad_checkpointing(model.base_model.esm_encoder)
        elif args.get("esm_tuning") == "lora":
            if not hasattr(model.base_model.esm_encoder, "peft_config"):
                maybe_wrap_esm_lora(use_load_params=False)
                model.base_model.esm_encoder = esm_encoder
            enable_grad_checkpointing(model.base_model.esm_encoder)
        else:
            model.base_model.esm_encoder.requires_grad_(False)
            for param in model.base_model.esm_encoder.parameters():
                param.requires_grad = False
            if hasattr(model.base_model.esm_encoder, "gradient_checkpointing_disable"):
                model.base_model.esm_encoder.gradient_checkpointing_disable()
        enable_grad_checkpointing(model.base_model.llama_decoder)
        if hasattr(model.base_model.llama_decoder, "enable_input_require_grads"):
            model.base_model.llama_decoder.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.base_model.llama_decoder.get_input_embeddings().register_forward_hook(
                make_inputs_require_grad
            )
    else:
        model.esm_encoder.requires_grad_(False)
        enable_grad_checkpointing(model.llama_decoder)
        if hasattr(model.llama_decoder, "enable_input_require_grads"):
            model.llama_decoder.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.llama_decoder.get_input_embeddings().register_forward_hook(
                make_inputs_require_grad
            )
    if args.get("disable_gradient_checkpointing"):
        targets = []
        if hasattr(model, "base_model"):
            targets = [model.base_model.llama_decoder, model.base_model.esm_encoder]
        else:
            targets = [model.llama_decoder, model.esm_encoder]
        for target in targets:
            if hasattr(target, "gradient_checkpointing_disable"):
                target.gradient_checkpointing_disable()
        print(f"[Rank {rank}] gradient checkpointing disabled")
    if args.get("esm_tuning") == "frozen":
        target_model = model
        if hasattr(model, "base_model"):
            target_model = model.base_model
            if hasattr(target_model, "model"):
                target_model = target_model.model
        if hasattr(target_model, "esm_encoder"):
            target_model.esm_encoder.requires_grad_(False)
            for param in target_model.esm_encoder.parameters():
                param.requires_grad = False
    if load_on_cpu:
        model = model.to(device_string)
    model.print_trainable_parameters()
    utils_checkpoint.log_loaded_components(model, args, context=f"[Rank {rank}] Loaded", rank=rank)
    return model


def teacher_forcing_forward_pass(
    rank: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    data_batch: Dict[str, Any],
) -> torch.Tensor:
    """
    Standard API for different models. Used in both `train_epoch` and `eval_epoch`.
    Prepare inputs from dataloader, migrate variable to the same device as the model,
    and execute the forward pass with teacher forcing.

    Returned loss is not scaled with gradient accumulation steps.
    """
    labels = data_batch["labels"].to(rank)
    outputs = model(
        input_ids=data_batch["input_ids"].to(rank),
        attention_mask=data_batch["attention_mask"].to(rank),
        protein_input_ids=data_batch["protein_input_ids"].to(rank),
        protein_attention_mask=data_batch["protein_attention_mask"].to(rank),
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


def setup(rank: int, world_size: int):
    """
    Initialize processes for distributed training before first epoch.
    Fetch from job script or launcher to set the IP address and the port of the
    master node.
    """
    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "9901")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def cleanup():
    """End processes for distributed training after last epoch"""
    dist.destroy_process_group()


def log_model_trainables(model: torch.nn.Module, rank: int) -> None:
    if rank != 0:
        return
    base_model = model.module if isinstance(model, DistributedDataParallel) else model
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


def train_epoch(
    rank: int,
    current_epoch: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    dataloader: DataLoader,
    optimizer: Optimizer,
    scheduler,
    args: Dict[str, Any],
    global_step: int,
    wandb_run,
):
    """Iterate over all batches for one epoch in training with teacher forcing"""
    model.train()
    ddp_loss = torch.zeros(2).to(rank)
    ddp_gradnorm = torch.zeros(2).to(rank)
    optimizer.zero_grad()
    loss_accum = 0.0
    micro_count = 0
    t = tqdm(iter(dataloader))
    for batch_idx, data_batch in enumerate(t):
        loss = teacher_forcing_forward_pass(rank=rank, model=model, data_batch=data_batch)
        loss = loss / args["gradient_accumulation_steps"]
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
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if rank == 0 and wandb_run is not None:
                avg_loss = loss_accum / max(micro_count, 1)
                wandb_run.log(
                    {
                        "train/loss": avg_loss,
                        "train/grad_norm": gradnorm.item()
                        if torch.is_tensor(gradnorm)
                        else gradnorm,
                        "train/lr": optimizer.param_groups[0]["lr"],
                    },
                    step=global_step,
                )
            loss_accum = 0.0
            micro_count = 0
            global_step += 1
    dist.all_reduce(ddp_loss, op=dist.ReduceOp.SUM)
    if rank == 0:
        print(
            f"[epoch={current_epoch}/{args['num_epochs']}, train_loss={ddp_loss[0] / ddp_loss[1]}, epoch_lr={optimizer.param_groups[0]['lr']}, epoch_gradnorm={ddp_gradnorm[0] / ddp_gradnorm[1]}]"
        )
        if ddp_loss[0] != ddp_loss[0]:
            raise ValueError(
                "NaN detected in the training loss of the epoch, training interrupted."
            )
    return global_step


def eval_epoch(
    rank: int,
    current_epoch: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    dataloader: DataLoader,
    args: Dict[str, Any],
    global_step: int,
    wandb_run,
):
    """Iterate over all batches in evaluation with teacher forcing"""
    model.eval()
    ddp_loss = torch.zeros(2).to(rank)
    t = tqdm(iter(dataloader))
    for data_batch in t:
        with torch.no_grad():
            loss = teacher_forcing_forward_pass(rank=rank, model=model, data_batch=data_batch)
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
    """
    Training and evaluation process for each device, including epochs of training
    with teacher forcing.
    """
    setup(rank, world_size)
    esm_tokenizer = AutoTokenizer.from_pretrained(args["esm_path"])
    llama_tokenizer = AutoTokenizer.from_pretrained(
        args["llama_path"], pad_token="<|reserved_special_token_0|>"
    )
    train_dataset = Prot2TextLightDataset(
        csv_path=os.path.join(args["root_csv_dir"], f"{args['train_split']}.csv")
    )
    if args["debug_trim_train_split"]:
        train_dataset.data = train_dataset.data[: args["debug_trim_train_split"]]
    train_sampler = DistributedSampler(
        train_dataset, rank=rank, num_replicas=world_size, shuffle=True
    )
    train_collater = Prot2TextLightCollater(
        sequence_tokenizer=esm_tokenizer,
        description_tokenizer=llama_tokenizer,
        mode="train",
        include_text_fields=args["include_text_fields"],
        name_dropout=args["name_dropout"],
        taxonomy_dropout=args["taxonomy_dropout"],
    )
    drop_last = False
    train_loader = DataLoader(
        train_dataset,
        batch_size=args["batch_size_per_device"],
        sampler=train_sampler,
        collate_fn=train_collater,
        num_workers=8,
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
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args["batch_size_per_device"],
        sampler=eval_sampler,
        collate_fn=train_collater,
        num_workers=8,
        pin_memory=True,
        shuffle=False,
        drop_last=drop_last,
    )
    print(f"Eval dataset loaded on rank:{rank}")
    torch.cuda.set_device(rank)
    model = load_model(args=args, rank=rank)
    print(f"Model loaded on rank:{rank}")
    model = model.to(rank)
    model = DistributedDataParallel(model, device_ids=[rank])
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
            args["load_optimizer_scheduler_checkpoint_path"],
            weights_only=True,
            map_location=f"cuda:{rank}",
        )
        optimizer_state_dict = checkpoint_state_dicts["optimizer_state_dict"]
        scheduler_state_dict = checkpoint_state_dicts["scheduler_state_dict"]
        optimizer.load_state_dict(optimizer_state_dict)
        scheduler.load_state_dict(scheduler_state_dict)
        del checkpoint_state_dicts
        torch.cuda.empty_cache()
    wandb_run = None
    if rank == 0:
        wandb_run = init_wandb(args)
    start_epoch = int(args.get("resume_start_epoch", 1))
    global_step = steps_per_epoch * max(start_epoch - 1, 0)
    for epoch_idx in range(start_epoch, args["num_epochs"] + 1):
        train_sampler.set_epoch(epoch=epoch_idx)
        global_step = train_epoch(
            rank=rank,
            current_epoch=epoch_idx,
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            args=args,
            global_step=global_step,
            wandb_run=wandb_run,
        )
        dist.barrier()
        eval_epoch(
            rank=rank,
            model=model,
            current_epoch=epoch_idx,
            dataloader=eval_loader,
            args=args,
            global_step=global_step,
            wandb_run=wandb_run,
        )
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
                    "stage": "instruct",
                    "saved_at": datetime.now().isoformat(),
                }
                with open(os.path.join(epoch_dir, "checkpoint_meta.json"), "w") as f:
                    json.dump(meta, f, indent=2, default=str)
                model_checkpoint_path = os.path.join(epoch_dir, f"model_checkpoint_{epoch_idx}.pt")
                model_state_dict = model.module.state_dict()
                model_state_dict = _strip_state_dict_prefixes(model_state_dict)
                model_state_dict = _filter_checkpoint_state_dict(
                    model_state_dict, exclude_esm=args.get("esm_tuning") != "full"
                )
                torch.save(model_state_dict, model_checkpoint_path)
                print(f"Saving {model_checkpoint_path}")
                adapter_checkpoint_dir = os.path.join(epoch_dir, "adapter_checkpoint")
                model.module.save_pretrained(adapter_checkpoint_dir)
                print(f"Saving {adapter_checkpoint_dir}")
                base_model = model.module
                if hasattr(base_model, "base_model"):
                    base_model = base_model.base_model
                if hasattr(base_model, "model"):
                    base_model = base_model.model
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
    """
    Core training process across multiple devices with epochs of training and
    inter-epoch evaluation.
    """
    torch.multiprocessing.spawn(
        train_on_device, args=(args["world_size"], args), nprocs=args["world_size"], join=True
    )


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["LOGURU_LEVEL"] = "INFO"
    parsed_args = argParser.parse_args()
    parsed_args.world_size = torch.cuda.device_count()
    torch.manual_seed(parsed_args.random_seed)
    torch.cuda.manual_seed(parsed_args.random_seed)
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
