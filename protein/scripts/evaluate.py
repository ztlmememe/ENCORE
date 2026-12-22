from safetensors.torch import load_file

"\nSingle-process evaluation script for HF-hosted Prot2Text-V2 instruct models.\nGenerates predictions with Prot2TextLightDataset and optionally computes metrics.\n"
import argparse
from datetime import datetime
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import AutoTokenizer, EsmModel, LlamaForCausalLM

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from dataset import Prot2TextLightDataset, Prot2TextLightCollater, Prot2TextEncoreCollater
from models import (
    Esm2LlamaInstructForCausalLM,
    ModalityAdapter,
    ModalityAdapterConfig,
    EncoreFusion_NoAdapter,
    EncoreProtein_Exit,
    QFormer,
    QFormerForCausalLM,
)
import scripts.utils_argparse as utils_argparse
import scripts.utils_checkpoint as utils_checkpoint
from scripts import benchmark as benchmark_mod

argParser = argparse.ArgumentParser()
argParser.add_argument("--model_type", choices=["encore_exit", "hf", "qformer"], required=True)
argParser.add_argument("--ckpt_path", type=str, default="")
argParser.add_argument("--esm_path", type=str, default="facebook/esm2_t36_3B_UR50D")
argParser.add_argument("--llama_path", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
argParser.add_argument("--root_csv_dir", type=str, default=None)
argParser.add_argument("--generate_split", type=str, default="test")
argParser.add_argument("--save_generation_dir", type=str, required=True)
argParser.add_argument("--save_generation_postfix_identifier", type=str, default=None)
argParser.add_argument("--system_message", type=str, default=None)
argParser.add_argument(
    "--torch_dtype", type=utils_argparse.str2dtype, default=utils_argparse.str2dtype("float16")
)
argParser.add_argument("--device", type=str, default="cuda")
argParser.add_argument("--device_map", type=str, default="")
argParser.add_argument("--batch_size", type=int, default=1)
argParser.add_argument("--num_workers", type=int, default=2)
argParser.add_argument("--random_seed", type=int, default=42)
argParser.add_argument("--debug_trim_generate_split", type=int, default=None)
argParser.add_argument("--random_sample_n", type=int, default=None)
argParser.add_argument("--num_prompt_decode", type=int, default=2)
argParser.add_argument("--include_text_fields", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--name_dropout", type=float, default=0.0)
argParser.add_argument("--taxonomy_dropout", type=float, default=0.0)
argParser.add_argument("--max_sequence_length", type=int, default=1021)
argParser.add_argument("--max_description_length", type=int, default=1021)
argParser.add_argument("--max_generation_length", type=int, default=512)
argParser.add_argument("--max_aa_tokens", type=int, default=None)
argParser.add_argument("--esm_layer", type=int, default=-1)
argParser.add_argument(
    "--compression_type", type=str, choices=["segment_pool", "fps"], default="segment_pool"
)
argParser.add_argument("--pooling_type", type=str, choices=["mean", "max"], default="mean")
argParser.add_argument("--num_protein_tokens", type=int, default=0)
argParser.add_argument("--fusion_layer", type=int, default=0)
argParser.add_argument("--fusion_layers", type=str, default="")
argParser.add_argument("--share_fusion_across_layers", type=utils_argparse.str2bool, default=None)
argParser.add_argument("--enable_fusion", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--gamma_init", type=float, default=0.0)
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
argParser.add_argument("--qformer_layers", type=int, default=2)
argParser.add_argument("--qformer_mlp_ratio", type=float, default=4.0)
argParser.add_argument("--qformer_output_scale", type=float, default=0.1)
argParser.add_argument("--ckpt_strict", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--num_beams", type=int, default=1)
argParser.add_argument("--length_penalty", type=float, default=1.0)
argParser.add_argument("--temperature", type=float, default=1.0)
argParser.add_argument("--do_sample", type=utils_argparse.str2bool, default=False)
argParser.add_argument("--top_p", type=float, default=1.0)
argParser.add_argument("--top_k", type=int, default=50)
argParser.add_argument("--run_benchmark", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--evaluate_exact_match", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--evaluate_bleu", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--evaluate_rouge", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--evaluate_bert_score", type=utils_argparse.str2bool, default=True)
argParser.add_argument("--verbose", type=utils_argparse.str2bool, default=True)


def _load_generate_dataset(args):
    return Prot2TextLightDataset(
        csv_path=os.path.join(args["root_csv_dir"], args["generate_split"] + ".csv")
    )


def _apply_subset(
    dataset: Dataset, trim: Optional[int], sample_n: Optional[int], random_seed: int
) -> Dataset:
    if trim is not None:
        trim = max(0, int(trim))
        dataset = Subset(dataset, list(range(min(trim, len(dataset)))))
    if sample_n is not None:
        if sample_n <= 0:
            raise ValueError("--random_sample_n must be > 0")
        sample_n = min(sample_n, len(dataset))
        rng = random.Random(random_seed)
        indices = rng.sample(range(len(dataset)), sample_n)
        dataset = Subset(dataset, indices)
    return dataset


def _find_latest_checkpoint(checkpoint_dir: str, prefix: str, suffix: str) -> Optional[str]:
    if prefix == "model_checkpoint_" and os.path.isfile(
        os.path.join(checkpoint_dir, "connector.safetensors")
    ):
        return os.path.join(checkpoint_dir, "connector.safetensors")
    best_idx = -1
    best_path = ""
    if not os.path.isdir(checkpoint_dir):
        return None
    for name in os.listdir(checkpoint_dir):
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        mid = name[len(prefix) : -len(suffix)]
        if not mid.isdigit():
            continue
        idx = int(mid)
        if idx > best_idx:
            best_idx = idx
            best_path = os.path.join(checkpoint_dir, name)
    return best_path or None


def _strip_state_dict_prefixes(
    state_dict: Dict[str, torch.Tensor], prefixes
) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    return cleaned


def _normalize_peft_modules_to_save(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if ".original_module." in key:
            continue
        new_key = key.replace(".modules_to_save.default.", ".")
        cleaned[new_key] = value
    return cleaned


def _load_peft_weights_from_dir(adapter_dir: str) -> Dict[str, torch.Tensor]:
    safetensors_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    bin_path = os.path.join(adapter_dir, "adapter_model.bin")
    if os.path.isfile(safetensors_path):
        try:
            from safetensors import safe_open

            tensors: Dict[str, torch.Tensor] = {}
            with safe_open(safetensors_path, framework="pt") as f:
                for key in f.keys():
                    tensors[key] = f.get_tensor(key)
            return tensors
        except Exception:
            pass
    if os.path.isfile(bin_path):
        return torch.load(bin_path, map_location="cpu")
    return {}


def _normalize_peft_state_dict_prefix(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    prefix = "base_model.model.base_model.model."
    if any((k.startswith(prefix) for k in state_dict.keys())):
        fixed: Dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.startswith(prefix):
                new_key = "base_model.model." + key[len(prefix) :]
            else:
                new_key = key
            fixed[new_key] = value
        return fixed
    return state_dict


def _split_missing_keys(missing):
    if not missing:
        return ([], [])
    ignore_prefixes = ("llama_decoder.", "esm_encoder.")
    ignored = []
    remain = []
    for key in missing:
        if key.startswith(ignore_prefixes):
            ignored.append(key)
        else:
            remain.append(key)
    return (remain, ignored)


def _build_hf_model_from_base(args: Dict[str, Any]) -> torch.nn.Module:
    esm_encoder = EsmModel.from_pretrained(
        args["esm_path"],
        add_pooling_layer=False,
        torch_dtype=args["torch_dtype"],
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=False,
    )
    llama_decoder = LlamaForCausalLM.from_pretrained(
        args["llama_path"],
        torch_dtype=args["torch_dtype"],
        device_map="cpu",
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

    def _get_input_embeddings(self):
        return self.llama_decoder.get_input_embeddings()

    def _set_input_embeddings(self, new_embeddings):
        return self.llama_decoder.set_input_embeddings(new_embeddings)

    model.get_input_embeddings = _get_input_embeddings.__get__(model, type(model))
    model.set_input_embeddings = _set_input_embeddings.__get__(model, type(model))
    return model


def _remap_encore_route_state_dict_keys(
    model: torch.nn.Module, state_dict: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    if not hasattr(model, "encore_route_blocks") and "encore" not in type(model).__name__.lower():
        return state_dict
    if any(
        (
            key.startswith("encore_route_blocks.") or key.startswith("encore_route_gates.")
            for key in state_dict
        )
    ):
        return state_dict
    remapped: Dict[str, torch.Tensor] = {}
    changed = False
    for key, value in state_dict.items():
        new_key = key
        if key.startswith("recovery_route_blocks."):
            new_key = "encore_route_blocks." + key[len("recovery_route_blocks.") :]
        elif key.startswith("recovery_route_gates."):
            new_key = "encore_route_gates." + key[len("recovery_route_gates.") :]
        if new_key != key:
            changed = True
        remapped[new_key] = value
    return remapped if changed else state_dict


def _load_state_dict_with_prefix_fix(model: torch.nn.Module, ckpt_path: str, strict: bool) -> None:
    state_dict = (
        load_file(ckpt_path)
        if ckpt_path.endswith(".safetensors")
        else torch.load(ckpt_path, map_location="cpu", weights_only=True)
    )
    state_dict = _strip_state_dict_prefixes(
        state_dict, ("base_model.model.", "base_model.", "model.", "module.")
    )
    state_dict = _normalize_peft_modules_to_save(state_dict)
    state_dict = _remap_encore_route_state_dict_keys(model, state_dict)
    (missing, unexpected) = model.load_state_dict(state_dict, strict=strict)
    if missing:
        (remain, ignored) = _split_missing_keys(missing)
        if ignored:
            print(f"Missing keys (base ignored): {len(ignored)}")
        if remain:
            print(f"Missing keys (non-base): {len(remain)}")
    if unexpected:
        print(f"Unexpected keys: {len(unexpected)}")


def verify_release(model, epoch_dir):
    """Check effective parameters inside the decoder and encoder after PEFT wrapping."""
    from safetensors.torch import load_file

    state = {k.replace(".default.", "."): t for k, t in model.state_dict().items()}
    prefix = "base_model.model."
    for path, root, count in [
        ("connector.safetensors", prefix, 38),
        ("adapter_checkpoint/adapter_model.safetensors", "", 256),
        ("esm_adapter_checkpoint/adapter_model.safetensors", prefix + "esm_encoder.", 264),
    ]:
        tensors = load_file(os.path.join(epoch_dir, path))
        if not root:
            tensors = {k: v for k, v in tensors.items() if k.startswith(prefix + "llama_decoder.")}
        if len(tensors) != count:
            raise ValueError(f"{path} expected {count} tensors, got {len(tensors)}")
        for name, expected in tensors.items():
            actual = state[root + name]
            if not torch.equal(actual.cpu(), expected.to(actual.dtype)):
                raise ValueError(f"Weight mismatch in {path} at {name}")
        print(f"Verified {count} tensors in {path}")


def _load_epoch_checkpoint_with_adapters(
    model: torch.nn.Module,
    epoch_dir: str,
    strict: bool,
    device_map: Optional[str],
    is_qformer: bool = False,
) -> torch.nn.Module:
    model_ckpt = _find_latest_checkpoint(epoch_dir, "model_checkpoint_", ".pt")
    if model_ckpt:
        _load_state_dict_with_prefix_fix(model, model_ckpt, strict)
    adapter_dir = os.path.join(epoch_dir, "adapter_checkpoint")
    if os.path.isdir(adapter_dir):
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, adapter_dir, is_trainable=False, device_map=device_map or "cpu"
        )
        if hasattr(model, "set_adapter"):
            try:
                model.set_adapter("default")
            except Exception:
                pass
    backbone = model.get_base_model() if hasattr(model, "get_base_model") else model
    esm_adapter_dir = os.path.join(epoch_dir, "esm_adapter_checkpoint")
    if os.path.isdir(esm_adapter_dir):
        esm_encoder = getattr(backbone, "esm_encoder", None)
        if esm_encoder is None:
            print("Warning: esm_adapter_checkpoint found but model has no esm_encoder.")
        else:
            if is_qformer:
                try:
                    from peft import PeftConfig, get_peft_model
                    from peft.utils.save_and_load import set_peft_model_state_dict

                    peft_cfg = PeftConfig.from_pretrained(esm_adapter_dir)
                    backbone.esm_encoder = get_peft_model(esm_encoder, peft_cfg)
                    peft_state = _load_peft_weights_from_dir(esm_adapter_dir)
                    peft_state = _normalize_peft_state_dict_prefix(peft_state)
                    if peft_state:
                        set_peft_model_state_dict(
                            backbone.esm_encoder, peft_state, adapter_name="default"
                        )
                except Exception:
                    from peft import PeftModel

                    backbone.esm_encoder = PeftModel.from_pretrained(
                        esm_encoder,
                        esm_adapter_dir,
                        is_trainable=False,
                        device_map=device_map or "cpu",
                    )
            else:
                from peft import PeftModel

                backbone.esm_encoder = PeftModel.from_pretrained(
                    esm_encoder, esm_adapter_dir, is_trainable=False, device_map=device_map or "cpu"
                )
            if hasattr(backbone.esm_encoder, "set_adapter"):
                try:
                    backbone.esm_encoder.set_adapter("default")
                except Exception:
                    pass
    if model_ckpt and model_ckpt.endswith(".safetensors"):
        verify_release(model, epoch_dir)
    return model


def load_model(args):
    directory = args["ckpt_path"]
    if not _find_latest_checkpoint(directory, "model_checkpoint_", ".pt"):
        raise FileNotFoundError(f"No connector checkpoint in {directory}")
    kind = args["model_type"]
    if kind == "hf":
        model = _build_hf_model_from_base(args)
    else:
        esm_encoder = EsmModel.from_pretrained(
            args["esm_path"],
            add_pooling_layer=False,
            torch_dtype=args["torch_dtype"],
            device_map="cpu",
            low_cpu_mem_usage=True,
            local_files_only=False,
        )
        llama_decoder = LlamaForCausalLM.from_pretrained(
            args["llama_path"],
            torch_dtype=args["torch_dtype"],
            device_map="cpu",
            low_cpu_mem_usage=True,
            local_files_only=False,
        )
        if kind == "qformer":
            qformer = QFormer(
                num_queries=int(args["num_protein_tokens"]),
                hidden_size=llama_decoder.config.hidden_size,
                num_heads=llama_decoder.config.num_attention_heads,
                num_layers=int(args["qformer_layers"]),
                mlp_ratio=float(args["qformer_mlp_ratio"]),
                kv_input_dim=esm_encoder.config.hidden_size,
            )
            model = QFormerForCausalLM(
                esm_encoder=esm_encoder,
                qformer=qformer,
                llama_decoder=llama_decoder,
                fusion_layer=int(args["fusion_layer"]),
            )
        else:
            fusion_class = EncoreFusion_NoAdapter
            model_class = EncoreProtein_Exit
            fusion = fusion_class(
                llama_hidden_size=llama_decoder.config.hidden_size,
                esm_hidden_size=esm_encoder.config.hidden_size,
                num_heads=llama_decoder.config.num_attention_heads,
                gamma_init=float(args["gamma_init"]),
            )
            fusion.to(args["torch_dtype"])
            model_kwargs = {
                "esm_encoder": esm_encoder,
                "llama_decoder": llama_decoder,
                "fusion": fusion,
                "fusion_layer": int(args["fusion_layer"]),
                "enable_fusion": bool(args["enable_fusion"]),
            }
            model_kwargs["num_protein_tokens"] = int(args["num_protein_tokens"])
            model_kwargs.update(
                encore_embed_fusion=bool(args.get("encore_embed_fusion", True)),
                encore_use_self_attn=bool(args.get("encore_use_self_attn", False)),
                encore_dropout=float(args.get("encore_dropout", 0.1)),
                compressor_query_inject_type=str(
                    args.get("compressor_query_inject_type", "low_rank")
                ),
                compressor_embed_use_ffn=bool(args.get("compressor_embed_use_ffn", True)),
                compressor_embed_ffn_ratio=float(args.get("compressor_embed_ffn_ratio", 4.0)),
                compressor_embed_num_heads=args.get("compressor_embed_num_heads"),
                compressor_gate_init=float(args.get("compressor_gate_init", -4.0)),
                compressor_gate_channelwise=bool(args.get("compressor_gate_channelwise", True)),
                compressor_low_rank=int(args.get("compressor_low_rank", 32)),
                encore_route_layers=str(args.get("encore_route_layers", "15")),
                encore_route_gate_init=float(args.get("encore_route_gate_init", 0.001)),
                encore_route_num_heads=args.get("encore_route_num_heads"),
                encore_route_attn_dropout=float(args.get("encore_route_attn_dropout", 0.0)),
                encore_route_inject_target=str(args.get("encore_route_inject_target", "text")),
                encore_route_gate_mode=str(args.get("encore_route_gate_mode", "scalar")),
                encore_gate_tau=float(args.get("encore_gate_tau", 0.18)),
                encore_gate_slope=float(args.get("encore_gate_slope", 8.0)),
                encore_gamma_max=float(args.get("encore_gamma_max", 0.1)),
                encore_gate_gamma_min=float(args.get("encore_gate_gamma_min", 0.0)),
                encore_gate_use_zscore=bool(args.get("encore_gate_use_zscore", False)),
                encore_gate_sigma_default=float(args.get("encore_gate_sigma_default", 0.001)),
                encore_gate_sigma_floor=float(args.get("encore_gate_sigma_floor", 0.0001)),
                encore_gate_entropy_ema=bool(args.get("encore_gate_entropy_ema", False)),
                encore_gate_entropy_ema_decay=float(args.get("encore_gate_entropy_ema_decay", 0.9)),
                encore_gate_warmup_steps=int(args.get("encore_gate_warmup_steps", 1200)),
                encore_norm_cap_eps=float(args.get("encore_norm_cap_eps", 0.1)),
                encore_delta_orth=bool(args.get("encore_delta_orth", False)),
            )
            model = model_class(**model_kwargs)
    model = _load_epoch_checkpoint_with_adapters(
        model,
        directory,
        args["ckpt_strict"],
        args.get("device_map") or None,
        is_qformer=kind == "qformer",
    )
    return model


def decode_prompt_tokens(
    tokenizer: AutoTokenizer,
    input_ids: torch.Tensor,
    pad_token_id: int,
    placeholder_id: int,
    emb_label: str = "[EMB]",
) -> str:
    special_ids = set(tokenizer.all_special_ids or [])
    pieces: List[str] = []
    token_ids = input_ids.tolist()
    i = 0
    while i < len(token_ids):
        token_id = token_ids[i]
        if token_id == pad_token_id:
            i += 1
            continue
        if placeholder_id is not None and token_id == placeholder_id:
            count = 1
            j = i + 1
            while j < len(token_ids) and token_ids[j] == placeholder_id:
                count += 1
                j += 1
            pieces.append(f"{emb_label} * {count}")
            i = j
            continue
        if token_id in special_ids:
            pieces.append(tokenizer.convert_ids_to_tokens(token_id))
        else:
            pieces.append(
                tokenizer.decode(
                    [token_id], skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
            )
        i += 1
    return "".join(pieces)


def run_generation(args: Dict[str, Any]) -> Dict[str, List[str]]:
    esm_tokenizer = AutoTokenizer.from_pretrained(args["esm_path"])
    llama_tokenizer = AutoTokenizer.from_pretrained(
        args["llama_path"], pad_token="<|reserved_special_token_0|>"
    )
    generate_dataset = _load_generate_dataset(args)
    generate_dataset = _apply_subset(
        generate_dataset,
        trim=args.get("debug_trim_generate_split"),
        sample_n=args.get("random_sample_n"),
        random_seed=int(args.get("random_seed", 42)),
    )
    model_type = args["model_type"]
    system_message = (
        args.get("system_message")
        or "You are a scientific assistant specialized in protein function predictions. Follow the instruction and respond clearly and concisely."
    )
    if model_type == "hf":
        generate_collater = Prot2TextLightCollater(
            sequence_tokenizer=esm_tokenizer,
            description_tokenizer=llama_tokenizer,
            mode="inference",
            include_text_fields=args["include_text_fields"],
            name_dropout=args["name_dropout"],
            taxonomy_dropout=args["taxonomy_dropout"],
            max_sequence_length=args["max_sequence_length"],
            max_description_length=args["max_description_length"],
            system_message=system_message,
        )
    else:
        protein_token_count = (
            int(args["num_protein_tokens"]) if int(args["num_protein_tokens"]) > 0 else None
        )
        placeholder_token = "<|reserved_special_token_1|>"
        generate_collater = Prot2TextEncoreCollater(
            sequence_tokenizer=esm_tokenizer,
            description_tokenizer=llama_tokenizer,
            mode="inference",
            include_text_fields=args["include_text_fields"],
            name_dropout=args["name_dropout"],
            taxonomy_dropout=args["taxonomy_dropout"],
            max_sequence_length=args["max_sequence_length"],
            max_description_length=args["max_description_length"],
            max_aa_tokens=args["max_aa_tokens"],
            protein_token_count=protein_token_count,
            sequence_truncate_strategy="head",
            system_message=system_message,
            placeholder_token=placeholder_token,
        )
    generate_loader = DataLoader(
        generate_dataset,
        batch_size=args["batch_size"],
        num_workers=args["num_workers"],
        pin_memory=True,
        shuffle=False,
        drop_last=False,
        collate_fn=generate_collater,
    )
    model = load_model(args)
    model = model.bfloat16()
    model = model.to(args["device"])
    model.eval()
    device = model.device
    eos_token_id = (
        llama_tokenizer.eos_token_id if llama_tokenizer.eos_token_id is not None else 128009
    )
    pad_token_id = (
        llama_tokenizer.pad_token_id if llama_tokenizer.pad_token_id is not None else 128002
    )
    placeholder_token = "<|reserved_special_token_1|>"
    placeholder_id = llama_tokenizer.convert_tokens_to_ids(placeholder_token)
    if placeholder_id is None or placeholder_id == llama_tokenizer.unk_token_id:
        placeholder_id = None
    local_names: List[str] = []
    local_predictions: List[str] = []
    local_labels: List[str] = []
    local_prompt_decodes: List[str] = []
    prompts_remaining = max(0, args["num_prompt_decode"] or 0)
    t = tqdm(iter(generate_loader))
    for data_batch in t:
        decode_indices: List[int] = []
        if prompts_remaining > 0:
            for i in range(len(data_batch["name"])):
                if prompts_remaining <= 0:
                    break
                decode_indices.append(i)
                prompts_remaining -= 1
        generation_kwargs = {
            "attention_mask": data_batch["attention_mask"].to(device),
            "protein_input_ids": data_batch["protein_input_ids"].to(device),
            "protein_attention_mask": data_batch["protein_attention_mask"].to(device),
            "max_new_tokens": args["max_generation_length"],
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "return_dict_in_generate": False,
            "num_beams": args["num_beams"],
            "length_penalty": args["length_penalty"],
            "temperature": args["temperature"],
            "do_sample": args["do_sample"],
            "top_p": args["top_p"],
            "top_k": args["top_k"],
        }
        if model_type == "hf":
            generation_kwargs["inputs"] = data_batch["input_ids"].to(device)
        else:
            generation_kwargs["input_ids"] = data_batch["input_ids"].to(device)
        if model_type == "encore_exit":
            generation_kwargs["aa_input_ids"] = data_batch["aa_input_ids"].to(device)
            generation_kwargs["aa_attention_mask"] = data_batch["aa_attention_mask"].to(device)
            generation_kwargs["esm_layer"] = int(args["esm_layer"])
        elif model_type == "qformer":
            generation_kwargs["esm_layer"] = int(args["esm_layer"])
        with torch.no_grad():
            output = model.generate(**generation_kwargs)
        local_names.extend(data_batch["name"])
        output = output.cpu()
        predicted_texts = []
        prompt_len = 0 if model_type == "hf" else int(data_batch["input_ids"].size(1))
        for i in range(output.size(0)):
            gen_ids = output[i, prompt_len:]
            predicted_texts.append(llama_tokenizer.decode(gen_ids, skip_special_tokens=True))
        local_predictions.extend(predicted_texts)
        label_texts = llama_tokenizer.batch_decode(
            data_batch["description_input_ids"], skip_special_tokens=True
        )
        local_labels.extend(label_texts)
        if decode_indices:
            batch_ids = data_batch["input_ids"]
            for i in decode_indices:
                decoded_prompt = decode_prompt_tokens(
                    llama_tokenizer,
                    batch_ids[i],
                    pad_token_id=pad_token_id,
                    placeholder_id=placeholder_id,
                )
                local_prompt_decodes.append(
                    f"[Prompt decode] name={data_batch['name'][i]}:\n{decoded_prompt}\n\n[Model response] name={data_batch['name'][i]}:\n{predicted_texts[i]}\n\n[Label] name={data_batch['name'][i]}:\n{label_texts[i]}"
                )
        t.set_postfix({"mode": "inference", "batch_maxlen_gen": output.shape[1]})
    return {
        "names": local_names,
        "predictions": local_predictions,
        "labels": local_labels,
        "prompt_decodes": local_prompt_decodes,
    }


def save_generation(args: Dict[str, Any], results: Dict[str, List[str]]) -> str:
    if not os.path.exists(args["save_generation_dir"]):
        os.makedirs(args["save_generation_dir"])
    start_timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    if args["save_generation_postfix_identifier"]:
        run_dir_name = f"{start_timestamp}_[{args['save_generation_postfix_identifier']}]"
    else:
        run_dir_name = start_timestamp
    run_dir = os.path.join(args["save_generation_dir"], run_dir_name)
    os.makedirs(run_dir, exist_ok=True)
    args["save_generation_run_dir"] = run_dir
    json_path = os.path.join(run_dir, "generation_rank0.json")
    with open(json_path, "w") as file:
        json_dict = {
            name: {"true": label, "pred": prediction}
            for (name, label, prediction) in zip(
                results["names"], results["labels"], results["predictions"]
            )
        }
        json.dump(json_dict, file, indent=4)
        print(f"Saving {json_path}")
    return json_path


def run_benchmark(
    args: Dict[str, Any], predictions: List[str], labels: List[str], postfix: str
) -> None:
    metrics = benchmark_mod.compute_metrics(predictions=predictions, references=labels, args=args)
    run_dir = args.get("save_generation_run_dir") or args["save_generation_dir"]
    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)
    print(f"Saving {metrics_path}")


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["LOGURU_LEVEL"] = "INFO"
    parsed_args = argParser.parse_args()
    torch.manual_seed(parsed_args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(parsed_args.random_seed)
    print("####################")
    for key, value in parsed_args.__dict__.items():
        print(f"{key}: {value}")
    print("####################")
    generation = run_generation(parsed_args.__dict__)
    generation_path = save_generation(parsed_args.__dict__, generation)
    if generation.get("prompt_decodes"):
        run_dir = (
            parsed_args.__dict__.get("save_generation_run_dir") or parsed_args.save_generation_dir
        )
        prompt_path = os.path.join(run_dir, "prompt_decode.txt")
        with open(prompt_path, "w") as file:
            separator = "\n\n" + "=" * 80 + "\n\n"
            file.write(separator.join(generation["prompt_decodes"]))
        print(f"Saving {prompt_path}")
    if parsed_args.run_benchmark:
        run_benchmark(
            parsed_args.__dict__,
            predictions=generation["predictions"],
            labels=generation["labels"],
            postfix="",
        )
