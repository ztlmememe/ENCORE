"""Synchronize contrastive gradients computed outside DDP.forward."""

import torch
import torch.distributed as dist


@torch.no_grad()
def average_gradients(model):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    # Each rank computes embeddings through the underlying encoder and decoder.
    # Match collective calls even if a parameter has no local contribution.
    params = [p for p in model.parameters() if p.requires_grad]
    used = torch.tensor(
        [p.grad is not None for p in params], device=params[0].device, dtype=torch.int
    )
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    for p, active in zip(params, used.tolist()):
        if active:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad)
            p.grad.div_(dist.get_world_size())
