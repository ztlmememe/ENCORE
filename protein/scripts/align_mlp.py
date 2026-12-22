"""
Stage 1 - contrastive learning training script for ESM-LLAMA modality alignment
on Esm2LlamaInstructForCausalLM model.

Without LoRA.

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
from datetime import datetime
import os
from typing import Any, Dict, Literal, Optional, Union
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW, Optimizer
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedModel
from transformers import EsmModel, LlamaModel, LlamaForCausalLM
from dataset import Prot2TextLightDataset, Prot2TextLightCollater
from models import ModalityAdapter, ModalityAdapterConfig, Esm2LlamaInstructForCausalLM
import scripts.utils_argparse as utils_argparse
import scripts.utils_checkpoint as utils_checkpoint
from scripts.contrast import average_gradients

argParser = argparse.ArgumentParser()
argParser.add_argument("--esm_path", type=str)
argParser.add_argument("--llama_path", type=str)
argParser.add_argument("--root_dataset_dir", type=str, default="")
argParser.add_argument("--root_csv_dir", type=str)
argParser.add_argument("--save_checkpoint_dir", type=str)
argParser.add_argument("--load_model_checkpoint_path", type=str, default="")
argParser.add_argument("--load_optimizer_scheduler_checkpoint_path", type=str, default="")
argParser.add_argument("--load_esm_adapter_checkpoint_dir", type=str, default="")
argParser.add_argument("--resume_dir", type=str, default="")
argParser.add_argument("--torch_dtype", type=utils_argparse.str2dtype)
argParser.add_argument("--batch_size_per_device", type=int)
argParser.add_argument("--num_epochs", type=int)
argParser.add_argument("--save_every_epochs", type=int)
argParser.add_argument("--gradient_accumulation_steps", type=int)
argParser.add_argument("--learning_rate", type=float)
argParser.add_argument("--gradient_clipping", type=float, default=None)
argParser.add_argument(
    "--attn_implementation",
    type=str,
    default="flash_attention_2",
    choices=["flash_attention_2", "sdpa", "eager"],
)
argParser.add_argument("--warmup_ratio", type=float, default=0.06)
argParser.add_argument("--random_seed", type=int)
argParser.add_argument("--contrastive_num_segments", type=int)
argParser.add_argument(
    "--esm_tuning", type=str, choices=["frozen", "lora", "full"], default="frozen"
)
argParser.add_argument("--esm_lora_rank", type=int, default=32)
argParser.add_argument("--esm_lora_alpha", type=int, default=64)
argParser.add_argument("--esm_lora_dropout", type=float, default=0.1)
argParser.add_argument("--train_split", type=str)
argParser.add_argument("--eval_split", type=str)
argParser.add_argument("--max_sequence_length", type=int, default=1021)
argParser.add_argument("--max_description_length", type=int, default=512)
argParser.add_argument("--debug_trim_train_split", type=int, default=None)
argParser.add_argument("--debug_trim_eval_split", type=int, default=None)
argParser.add_argument("--use_wandb", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--wandb_project", type=str, default="Prot2Text-V2")
argParser.add_argument("--wandb_run_name", type=str, default=None)
argParser.add_argument("--wandb_entity", type=str, default=None)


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


class BatchInfoNCELoss(torch.nn.Module):
    """
    Batch version of InfoNCE loss for contrastive learning. Positive and negative
    pairs are picked within every batch.

    $L_{\\text{InfoNCE}} = -\\log \\frac{\\exp(s(x, x^+)/\\tau)}{\\sum_{x'} \\exp(s(x, x')/\\tau)}$

    temperature: float, temperature parameter for the softmax function. The smaller
    the temperature, the sharper the softmax distribution.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, batch_output1: torch.Tensor, batch_output2: torch.Tensor):
        similarity_matrix = torch.mm(batch_output1, batch_output2.t())
        logits = similarity_matrix / self.temperature
        numerator = torch.exp(torch.diag(logits)).unsqueeze(1)
        denominator = torch.sum(torch.exp(logits), dim=1, keepdim=True)
        return -torch.log(numerator / denominator).mean()


class SegmentedBatchInfoNCELoss(torch.nn.Module):
    """Segmented version of BatchInfoNCELoss for contrastive learning."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, segment_output1: torch.Tensor, batch_output2: torch.Tensor, labels: torch.Tensor
    ):
        segment_size = segment_output1.size(0)
        similarity_matrix = torch.mm(segment_output1, batch_output2.t())
        logits = similarity_matrix / self.temperature
        numerator = torch.exp(logits[torch.arange(segment_size), labels]).unsqueeze(1)
        denominator = torch.sum(torch.exp(logits), dim=1, keepdim=True)
        return -torch.log(numerator / denominator).mean()


def load_model(args: Dict[str, Any]) -> PreTrainedModel:
    """
    Standard API for different models. Used in both `train` and `generate`.
    Load base model of the given name, and load weights from the checkpoint path
    if provided.

    Returned model should be on CPU and under default data type.
    A general checkpoint shall contain the model state dict, optimizer state dict,
    and scheduler state dict.
    """
    utils_checkpoint.log_load_plan(args, context="Load")
    esm_encoder = EsmModel.from_pretrained(
        args["esm_path"],
        add_pooling_layer=False,
        torch_dtype=args["torch_dtype"],
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=False,
    )
    attn_impl = args.get("attn_implementation", "flash_attention_2")
    llama_decoder = LlamaForCausalLM.from_pretrained(
        args["llama_path"],
        torch_dtype=args["torch_dtype"],
        device_map="cpu",
        attn_implementation=attn_impl,
        low_cpu_mem_usage=True,
        local_files_only=False,
    )
    adapter_config = ModalityAdapterConfig(
        input_dim=esm_encoder.config.hidden_size,
        intermediate_dim=2048,
        output_dim=llama_decoder.config.hidden_size,
    )
    adapter = ModalityAdapter(adapter_config)
    adapter.to(args["torch_dtype"])
    model = Esm2LlamaInstructForCausalLM(
        esm_encoder=esm_encoder, adapter=adapter, llama_decoder=llama_decoder
    )
    model.llama_decoder.requires_grad_(False)
    if args.get("esm_tuning") == "full":
        model.esm_encoder.requires_grad_(True)
        model.esm_encoder.gradient_checkpointing_enable()
    elif args.get("esm_tuning") == "lora":
        if args.get("load_esm_adapter_checkpoint_dir"):
            from peft import PeftModel

            model.esm_encoder = PeftModel.from_pretrained(
                model.esm_encoder,
                args["load_esm_adapter_checkpoint_dir"],
                is_trainable=True,
                device_map="cpu",
            )
        else:
            from peft import get_peft_model, LoraConfig

            lora_config = LoraConfig(
                r=args["esm_lora_rank"],
                lora_alpha=args["esm_lora_alpha"],
                lora_dropout=args["esm_lora_dropout"],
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
        model.esm_encoder.gradient_checkpointing_enable()
    else:
        model.esm_encoder.requires_grad_(False)
    if args["load_model_checkpoint_path"]:
        print(f"Loading {args['load_model_checkpoint_path']}")
        model_state_dict = torch.load(
            args["load_model_checkpoint_path"], weights_only=True, map_location="cpu"
        )
        model_state_dict = _strip_state_dict_prefixes(model_state_dict)
        (missing, unexpected) = model.load_state_dict(model_state_dict, strict=False)
        if missing:
            utils_checkpoint.log_missing_keys(missing, context="")
        if unexpected:
            print(f"Unexpected keys: {len(unexpected)}")
    utils_checkpoint.log_loaded_components(model, args, context="Load")
    return model


def readout_embeddings(
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
    readout_fn: Literal["last", "mean", "std", "mix"],
) -> torch.Tensor:
    """
    Perform a readout operation on the output sequence embeddings of the forward
    pass, given the attention mask.
    """
    if readout_fn == "last":
        last_token_indices = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(attention_mask.size(0), device=attention_mask.device)
        return embeddings[batch_indices, last_token_indices, :]
    elif readout_fn == "mean":
        masked_embeddings = embeddings * attention_mask.unsqueeze(-1)
        sum_embeddings = masked_embeddings.sum(dim=1)
        count_attn_mask = attention_mask.sum(dim=1, keepdim=True)
        return sum_embeddings / count_attn_mask
    elif readout_fn == "std":
        mean_embeddings = readout_embeddings(
            embeddings=embeddings, attention_mask=attention_mask, readout_fn="mean"
        )
        diff_embeddings = embeddings - mean_embeddings.unsqueeze(1)
        diff_embeddings_2 = diff_embeddings.pow(2)
        masked_diff_embeddings_2 = diff_embeddings_2 * attention_mask.unsqueeze(-1)
        sum_diff_embeddings_2 = masked_diff_embeddings_2.sum(dim=1)
        count_attn_mask = attention_mask.sum(dim=1, keepdim=True)
        var = (sum_diff_embeddings_2 / count_attn_mask).clamp_min(1e-06)
        return var.sqrt()
    elif readout_fn == "mix":
        mean_embeddings = readout_embeddings(
            embeddings=embeddings, attention_mask=attention_mask, readout_fn="mean"
        )
        std_embeddings = readout_embeddings(
            embeddings=embeddings, attention_mask=attention_mask, readout_fn="std"
        )
        return torch.cat([mean_embeddings, std_embeddings], dim=1)


def readout_mean_std(embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mean_embeddings = readout_embeddings(
        embeddings=embeddings, attention_mask=attention_mask, readout_fn="mean"
    )
    std_embeddings = readout_embeddings(
        embeddings=embeddings, attention_mask=attention_mask, readout_fn="std"
    )
    return (mean_embeddings, std_embeddings)


def get_sequence_embeddings(
    model: Esm2LlamaInstructForCausalLM,
    sequence_input_ids: torch.Tensor,
    sequence_attention_mask: torch.Tensor,
    esm_tuning: str,
) -> torch.Tensor:
    """
    Take mean pooling and the std pooling of the adapter outputs for each valid
    token in the sequence as the sequence embedding for contrastive learning.

    sequence_input_ids: (bsz, max_seq_len)
    sequence_attention_mask: (bsz, max_seq_len)
    return: (bsz, decoder_hidden_size)
    """
    grad_ctx = nullcontext() if esm_tuning != "frozen" else torch.no_grad()
    with grad_ctx:
        encoder_output = model.forward(
            protein_input_ids=sequence_input_ids,
            protein_attention_mask=sequence_attention_mask,
            return_encoder_outputs=True,
        )
    adapter_output = model.adapter(encoder_output[0])
    protein_attention_mask = sequence_attention_mask
    return readout_mean_std(embeddings=adapter_output, attention_mask=protein_attention_mask)


def get_description_embeddings(
    model: Esm2LlamaInstructForCausalLM,
    description_input_ids: torch.Tensor,
    description_attention_mask: torch.Tensor,
    output_llama_layer: int = 16,
) -> torch.Tensor:
    """Take output corresponding to eot_token in the description."""
    llama_model: LlamaModel = model.llama_decoder.model
    hidden_states = llama_model(
        input_ids=description_input_ids,
        attention_mask=description_attention_mask,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=True,
        return_dict=False,
    )[1]
    return readout_mean_std(
        embeddings=hidden_states[output_llama_layer], attention_mask=description_attention_mask
    )


def teacher_forcing_forward_pass(
    rank: int,
    model: Union[DistributedDataParallel, FullyShardedDataParallel],
    data_batch: Dict[str, Any],
    contrastive_num_segments: int,
    args: Dict[str, Any],
) -> torch.Tensor:
    """
    Standard API for different models. Used in both `train_epoch` and `eval_epoch`.
    Prepare inputs from dataloader, migrate variable to the same device as the model,
    and execute the forward pass with teacher forcing.

    Returned loss is not scaled with gradient accumulation steps.

    Due to the memory limit on GPUs, the similarity matrix will be computed in
    segments, and the loss will be averaged over the segments.
    """
    protein_input_ids = data_batch["protein_input_ids"].to(rank)
    protein_attention_mask = data_batch["protein_attention_mask"].to(rank)
    description_input_ids = data_batch["description_input_ids"].to(rank)
    description_attention_mask = data_batch["description_attention_mask"].to(rank)
    base_model = model
    if isinstance(model, DistributedDataParallel):
        base_model = model.module
    batch_size = protein_input_ids.size(0)
    segment_size = batch_size // contrastive_num_segments
    if segment_size * contrastive_num_segments != batch_size:
        print(
            "WARNING: Given batch size is not divisible by the number of segments for contrastive learning."
        )
    acc_loss = torch.zeros([]).to(rank)
    acc_l_mean = torch.zeros([], device=rank)
    acc_l_std = torch.zeros([], device=rank)
    loss_fn = SegmentedBatchInfoNCELoss()
    with torch.no_grad():
        (desc_mean, desc_std) = get_description_embeddings(
            base_model, description_input_ids, description_attention_mask
        )
        desc_mean = F.normalize(desc_mean, p=2, dim=-1)
        desc_std = F.normalize(desc_std, p=2, dim=-1)
    for segment_id in range(contrastive_num_segments):
        segment_protein_input_ids = protein_input_ids[
            segment_id * segment_size : (segment_id + 1) * segment_size
        ]
        segment_protein_attention_mask = protein_attention_mask[
            segment_id * segment_size : (segment_id + 1) * segment_size
        ]
        (segment_mean, segment_std) = get_sequence_embeddings(
            base_model,
            segment_protein_input_ids,
            segment_protein_attention_mask,
            args["esm_tuning"],
        )
        segment_mean = F.normalize(segment_mean, p=2, dim=-1)
        segment_std = F.normalize(segment_std, p=2, dim=-1)
        labels = torch.arange(
            segment_id * segment_size, (segment_id + 1) * segment_size, device=rank
        )
        loss_mean = loss_fn(segment_output1=segment_mean, batch_output2=desc_mean, labels=labels)
        loss_std = loss_fn(segment_output1=segment_std, batch_output2=desc_std, labels=labels)
        acc_loss += 0.7 * loss_mean + 0.3 * loss_std
        acc_l_mean += loss_mean.detach()
        acc_l_std += loss_std.detach()
    num_seg = args["contrastive_num_segments"]
    return (acc_loss / num_seg, acc_l_mean / num_seg, acc_l_std / num_seg)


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
    ddp_loss = torch.zeros(4).to(rank)
    ddp_gradnorm = torch.zeros(2).to(rank)
    optimizer.zero_grad()
    loss_accum = 0.0
    loss_mean_accum = 0.0
    loss_std_accum = 0.0
    micro_count = 0
    t = tqdm(iter(dataloader))
    for batch_idx, data_batch in enumerate(t):
        (loss, loss_mean, loss_std) = teacher_forcing_forward_pass(
            rank=rank,
            model=model,
            data_batch=data_batch,
            contrastive_num_segments=args["contrastive_num_segments"],
            args=args,
        )
        loss_to_back = loss / args["gradient_accumulation_steps"]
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
        loss_to_back.backward()
        if (batch_idx + 1) % args["gradient_accumulation_steps"] == 0:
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
                wandb_run.log(
                    {
                        "train/loss": avg_loss,
                        "train/loss_mean": avg_loss_mean,
                        "train/loss_std": avg_loss_std,
                        "train/grad_norm": gradnorm.item()
                        if torch.is_tensor(gradnorm)
                        else gradnorm,
                        "train/lr": optimizer.param_groups[0]["lr"],
                    },
                    step=global_step,
                )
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
    ddp_loss = torch.zeros(4).to(rank)
    t = tqdm(iter(dataloader))
    for data_batch in t:
        with torch.no_grad():
            (loss, loss_mean, loss_std) = teacher_forcing_forward_pass(
                rank=rank,
                model=model,
                data_batch=data_batch,
                contrastive_num_segments=args["contrastive_num_segments"],
                args=args,
            )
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
        include_text_fields=True,
        name_dropout=0.0,
        taxonomy_dropout=0.0,
        max_sequence_length=args["max_sequence_length"],
        max_description_length=args["max_description_length"],
        sequence_truncate_strategy="head",
    )
    drop_last = True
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
    eval_collater = Prot2TextLightCollater(
        sequence_tokenizer=esm_tokenizer,
        description_tokenizer=llama_tokenizer,
        mode="train",
        include_text_fields=True,
        name_dropout=0.0,
        taxonomy_dropout=0.0,
        max_sequence_length=args["max_sequence_length"],
        max_description_length=args["max_description_length"],
        sequence_truncate_strategy="head",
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
    model = load_model(args=args)
    model = model.to(rank)
    model = DistributedDataParallel(model, find_unused_parameters=True)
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
        optimizer_state_dict = checkpoint_state_dicts["optimizer_state_dict"]
        scheduler_state_dict = checkpoint_state_dicts["scheduler_state_dict"]
        optimizer.load_state_dict(optimizer_state_dict)
        scheduler.load_state_dict(scheduler_state_dict)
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
            model_state_dict = model.module.state_dict()
            model_state_dict = _strip_state_dict_prefixes(model_state_dict)
            model_state_dict = _filter_checkpoint_state_dict(
                model_state_dict, exclude_esm=args.get("esm_tuning") != "full"
            )
            if rank == 0:
                epoch_dir = os.path.join(args["save_checkpoint_dir"], f"epoch_{epoch_idx}")
                os.makedirs(epoch_dir, exist_ok=True)
                with open(os.path.join(epoch_dir, "train_args.json"), "w") as f:
                    json.dump(args, f, indent=2, default=str)
                meta = {
                    "epoch_idx": epoch_idx,
                    "global_step": global_step,
                    "stage": "contrast",
                    "saved_at": datetime.now().isoformat(),
                }
                with open(os.path.join(epoch_dir, "checkpoint_meta.json"), "w") as f:
                    json.dump(meta, f, indent=2, default=str)
                model_checkpoint_path = os.path.join(epoch_dir, f"model_checkpoint_{epoch_idx}.pt")
                torch.save(model_state_dict, model_checkpoint_path)
                print(f"Saving {model_checkpoint_path}")
                base_model = model.module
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
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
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
