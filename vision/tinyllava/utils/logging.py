import logging
import os
import sys
import torch.distributed as dist

root_logger = None


def print_rank0(*args):
    local_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if local_rank == 0:
        print(*args)


def logger_setting(save_dir=None):
    global root_logger
    if root_logger is not None:
        return root_logger
    else:
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        ch = logging.StreamHandler(stream=sys.stdout)
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s | %(levelname)s: %(message)s")
        ch.setFormatter(formatter)
        root_logger.addHandler(ch)
        if save_dir:
            if not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
            save_file = os.path.join(save_dir, "log.txt")
            if not os.path.exists(save_file):
                os.system(f"touch {save_file}")
            fh = logging.FileHandler(save_file, mode="a")
            fh.setLevel(logging.INFO)
            fh.setFormatter(formatter)
            root_logger.addHandler(fh)
            return root_logger


def log(*args):
    global root_logger
    local_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if local_rank == 0:
        root_logger.info(*args)


def _param_numel(param):
    if hasattr(param, "ds_numel"):
        return int(param.ds_numel)
    return int(param.numel())


def log_trainable_params(model):
    total_params = sum((_param_numel(p) for p in model.parameters()))
    total_trainable_params = sum((_param_numel(p) for p in model.parameters() if p.requires_grad))
    log(f"Total Parameters: {total_params}, Total Trainable Parameters: {total_trainable_params}")
    log(f"Trainable Parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print_rank0(f"{name}: {param.numel()} parameters")


def log_trainable_param_ratios(model):
    total_params = sum((_param_numel(p) for p in model.parameters()))
    trainable_params = sum((_param_numel(p) for p in model.parameters() if p.requires_grad))
    if total_params == 0:
        return
    log(f"Trainable Ratio (overall): {trainable_params / total_params:.4%}")
    module_totals = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        root = name.split(".", 1)[0]
        module_totals[root] = module_totals.get(root, 0) + _param_numel(param)
    if module_totals:
        log("Trainable Ratio by module (trainable / total_params):")
        for root, count in sorted(module_totals.items()):
            log(f"  {root}: {count / total_params:.4%} ({count})")
