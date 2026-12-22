"""Checkpoint utilities shared across training/eval scripts."""

from __future__ import annotations
import os
from typing import Dict, Iterable, Optional, Sequence, Tuple


def log_load_plan(args: Dict[str, object], context: str = "", rank: Optional[int] = None) -> None:
    if rank is not None and rank != 0:
        return
    parts = []
    model_path = args.get("load_model_checkpoint_path") or ""
    if model_path:
        parts.append(f"model_checkpoint={model_path}")
    adapter_dir = args.get("load_adapter_checkpoint_dir") or ""
    if adapter_dir:
        parts.append(f"llm_lora_dir={adapter_dir}")
    esm_adapter_dir = args.get("load_esm_adapter_checkpoint_dir") or ""
    if esm_adapter_dir:
        parts.append(f"esm_lora_dir={esm_adapter_dir}")
    optim_path = args.get("load_optimizer_scheduler_checkpoint_path") or ""
    if optim_path:
        parts.append(f"optimizer_scheduler={optim_path}")
    if not parts:
        msg = "(none)"
    else:
        msg = "; ".join(parts)
    prefix = f"{context} " if context else ""
    print(f"{prefix}load plan: {msg}")


def _unwrap_model_for_status(model) -> object:
    base = model
    if hasattr(base, "module"):
        base = base.module
    if hasattr(base, "base_model"):
        base = base.base_model
    if hasattr(base, "model"):
        base = base.model
    return base


def _has_peft_adapter(obj) -> bool:
    if obj is None:
        return False
    if hasattr(obj, "peft_config"):
        return True
    name = obj.__class__.__name__
    return "PeftModel" in name


def log_loaded_components(
    model, args: Dict[str, object], context: str = "", rank: Optional[int] = None
) -> None:
    if rank is not None and rank != 0:
        return
    base = _unwrap_model_for_status(model)
    esm_encoder = getattr(base, "esm_encoder", None)
    llm_has_lora = _has_peft_adapter(model)
    esm_has_lora = _has_peft_adapter(esm_encoder)
    expect_llm = bool(args.get("load_adapter_checkpoint_dir"))
    expect_esm = bool(args.get("load_esm_adapter_checkpoint_dir"))
    model_ckpt = bool(args.get("load_model_checkpoint_path"))
    parts = [
        f"model_ckpt={('yes' if model_ckpt else 'no')}",
        f"llm_lora={('yes' if llm_has_lora else 'no')}",
        f"esm_lora={('yes' if esm_has_lora else 'no')}",
    ]
    prefix = f"{context} " if context else ""
    print(f"{prefix}loaded components: {', '.join(parts)}")
    if expect_llm and (not llm_has_lora):
        print(f"{prefix}warning: expected LLM LoRA but not detected")
    if expect_esm and (not esm_has_lora):
        print(f"{prefix}warning: expected ESM LoRA but not detected")


def split_missing_keys(missing: Iterable[str]) -> Tuple[list[str], list[str]]:
    base_prefixes = ("llama_decoder.", "esm_encoder.")
    base_missing = []
    non_base_missing = []
    for key in missing:
        if key.startswith(base_prefixes):
            base_missing.append(key)
        else:
            non_base_missing.append(key)
    return (base_missing, non_base_missing)


def log_missing_keys(missing: Iterable[str], context: str = "", rank: Optional[int] = None) -> None:
    if rank is not None and rank != 0:
        return
    missing_list = list(missing)
    if not missing_list:
        return
    (base_missing, non_base_missing) = split_missing_keys(missing_list)
    prefix = f"{context} " if context else ""
    if base_missing:
        print(f"{prefix}Missing keys (base ignored): {len(base_missing)}")
    if non_base_missing:
        print(f"{prefix}Missing keys (non-base): {len(non_base_missing)}")


DEFAULT_PREFIXES = ("module.", "base_model.model.", "base_model.", "model.")


def strip_state_dict_prefixes(
    state_dict: Dict[str, object], prefixes: Sequence[str] = DEFAULT_PREFIXES
) -> Dict[str, object]:
    if not state_dict:
        return state_dict
    cleaned: Dict[str, object] = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    return cleaned


def filter_non_base_state_dict(
    state_dict: Dict[str, object], *, exclude_llm: bool = True, exclude_esm: bool = True
) -> Dict[str, object]:
    if not state_dict:
        return state_dict
    filtered: Dict[str, object] = {}
    for key, value in state_dict.items():
        if exclude_llm and "llama_decoder" in key:
            continue
        if exclude_esm and "esm_encoder" in key:
            continue
        filtered[key] = value
    return filtered


def _parse_checkpoint_index(name: str, prefix: str, suffix: str) -> Optional[int]:
    if not (name.startswith(prefix) and name.endswith(suffix)):
        return None
    mid = name[len(prefix) : -len(suffix)]
    if mid.isdigit():
        return int(mid)
    parts = mid.split("_")
    if parts and parts[-1].isdigit():
        return int(parts[-1])
    return None


def find_latest_checkpoint(
    checkpoint_dir: str, prefix: str, suffix: str, alt_prefixes: Optional[Sequence[str]] = None
) -> Optional[str]:
    if not os.path.isdir(checkpoint_dir):
        return None
    prefixes = (prefix,)
    if alt_prefixes:
        prefixes = tuple(prefixes) + tuple(alt_prefixes)
    best_idx = -1
    best_path = ""
    for name in os.listdir(checkpoint_dir):
        for pfx in prefixes:
            idx = _parse_checkpoint_index(name, pfx, suffix)
            if idx is None:
                continue
            if idx > best_idx:
                best_idx = idx
                best_path = os.path.join(checkpoint_dir, name)
    return best_path or None


def find_latest_epoch_dir(checkpoint_dir: str) -> Optional[str]:
    if not os.path.isdir(checkpoint_dir):
        return None
    best_idx = -1
    best_path = ""
    for name in os.listdir(checkpoint_dir):
        if not name.startswith("epoch_"):
            continue
        suffix = name[len("epoch_") :]
        if not suffix.isdigit():
            continue
        idx = int(suffix)
        if idx > best_idx:
            best_idx = idx
            best_path = os.path.join(checkpoint_dir, name)
    return best_path or None


def _infer_epoch_from_path(path: str) -> Optional[int]:
    base = os.path.basename(path)
    if base.startswith("epoch_") and base[len("epoch_") :].isdigit():
        return int(base[len("epoch_") :])
    parts = base.split("_")
    if parts and parts[-1].split(".")[0].isdigit():
        return int(parts[-1].split(".")[0])
    return None


def _is_epoch_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    base = os.path.basename(path)
    if base.startswith("epoch_") and base[len("epoch_") :].isdigit():
        return True
    if os.path.isfile(os.path.join(path, "train_args.json")):
        return True
    if os.path.isfile(os.path.join(path, "checkpoint_meta.json")):
        return True
    return False


def resolve_resume_paths(
    resume_dir: str,
    *,
    model_prefix: str = "model_checkpoint_",
    optimizer_prefix: str = "optimizer_scheduler_checkpoint_",
    model_alt_prefixes: Optional[Sequence[str]] = None,
    optimizer_alt_prefixes: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    if not resume_dir:
        raise ValueError("resume_dir is empty")
    resume_dir = os.path.abspath(resume_dir)
    if not os.path.isdir(resume_dir):
        raise ValueError(f"resume_dir not found: {resume_dir}")
    epoch_dir = resume_dir if _is_epoch_dir(resume_dir) else ""
    save_root = os.path.dirname(resume_dir) if epoch_dir else resume_dir
    if not epoch_dir:
        epoch_dir = find_latest_epoch_dir(resume_dir) or ""
    model_path = find_latest_checkpoint(
        resume_dir, model_prefix, ".pt", alt_prefixes=model_alt_prefixes
    )
    optim_path = find_latest_checkpoint(
        resume_dir, optimizer_prefix, ".pt", alt_prefixes=optimizer_alt_prefixes
    )
    if (model_path is None or optim_path is None) and epoch_dir:
        model_path = find_latest_checkpoint(
            epoch_dir, model_prefix, ".pt", alt_prefixes=model_alt_prefixes
        )
        optim_path = find_latest_checkpoint(
            epoch_dir, optimizer_prefix, ".pt", alt_prefixes=optimizer_alt_prefixes
        )
    if model_path is None or optim_path is None:
        raise ValueError(f"resume_dir missing checkpoints: {resume_dir}")
    model_idx = _infer_epoch_from_path(model_path)
    optim_idx = _infer_epoch_from_path(optim_path)
    resume_idx = None
    if model_idx is not None and optim_idx is not None:
        if model_idx != optim_idx:
            print(f"Warning: checkpoint index mismatch: model={model_idx}, optimizer={optim_idx}")
        resume_idx = min(model_idx, optim_idx)
    elif model_idx is not None:
        resume_idx = model_idx
    elif optim_idx is not None:
        resume_idx = optim_idx
    if resume_idx is None and epoch_dir:
        resume_idx = _infer_epoch_from_path(epoch_dir)
    return {
        "resume_root": save_root,
        "epoch_dir": epoch_dir,
        "model_path": model_path,
        "optim_path": optim_path,
        "resume_idx": resume_idx,
        "model_idx": model_idx,
        "optim_idx": optim_idx,
    }
