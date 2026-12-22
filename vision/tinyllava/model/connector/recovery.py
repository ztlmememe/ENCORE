import os
from typing import List, Optional
import torch
import torch.nn as nn
from . import register_connector
from .compressor import CompressorConnector, _resolve_num_heads


def _parse_layer_list(raw_value, num_layers: int, default_layer: int = 12) -> List[int]:
    if num_layers <= 0:
        return []
    if raw_value is None:
        return [min(max(int(default_layer), 0), num_layers - 1)]
    if isinstance(raw_value, (list, tuple)):
        values = list(raw_value)
    else:
        text = str(raw_value).strip().lower()
        if text in ("", "none", "null", "off"):
            return []
        if text == "auto":
            return [min(max(int(default_layer), 0), num_layers - 1)]
        values = [v.strip() for v in str(raw_value).split(",")]
    parsed = []
    for item in values:
        if item is None or str(item).strip() == "":
            continue
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if idx < 0:
            idx = num_layers + idx
        idx = min(max(idx, 0), num_layers - 1)
        parsed.append(idx)
    if not parsed:
        return [min(max(int(default_layer), 0), num_layers - 1)]
    return sorted(set(parsed))


def _parse_gate_mode(raw_value) -> str:
    mode = str(raw_value or "scalar").strip().lower()
    if mode in ("scalar", "s", "token"):
        return "scalar"
    if mode in ("per_channel", "channel", "c", "vector"):
        return "per_channel"
    if mode in ("per_head", "head", "h"):
        return "per_head"
    return "scalar"


class _RecoveryVisRouteBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, attn_dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_size)
        self.norm_kv = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=float(attn_dropout),
            batch_first=True,
        )

    def forward(self, text_tokens: torch.Tensor, vision_tokens: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(text_tokens)
        kv = self.norm_kv(vision_tokens)
        (z, _) = self.cross_attn(q, kv, kv, need_weights=False)
        return z


@register_connector("recovery")
class RecoveryConnector(CompressorConnector):
    """
    recovery = compressor embed extractor + Vis-Route at selected LLM layers.
    The recovery gate supports these modes:
      - scalar
      - per_channel
      - per_head
    """

    def __init__(self, config):
        super().__init__(config)
        self.recovery_gate_init = float(getattr(config, "recovery_gate_init", 0.001) or 0.001)
        self.recovery_attn_dropout = float(getattr(config, "recovery_attn_dropout", 0.0) or 0.0)
        self.recovery_gate_mode = _parse_gate_mode(getattr(config, "recovery_gate_mode", "scalar"))
        self.recovery_share_route_params = bool(
            getattr(config, "recovery_share_route_params", False)
        )
        zero_touch_env = os.environ.get("RECOVERY_ZERO_TOUCH", "")
        if zero_touch_env == "":
            self.recovery_enable_zero_touch = bool(
                getattr(config, "recovery_enable_zero_touch", False)
            )
        else:
            self.recovery_enable_zero_touch = str(zero_touch_env).strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        self._inject_layers_raw = getattr(config, "recovery_route_layers", "12")
        text_heads = getattr(getattr(config, "text_config", None), "num_attention_heads", None)
        route_heads_cfg = getattr(config, "recovery_num_heads", None)
        self.recovery_num_heads = _resolve_num_heads(
            self.hidden_size, route_heads_cfg, fallback=text_heads if text_heads is not None else 8
        )
        self.layer_route_blocks = nn.ModuleDict()
        self.layer_gate_alpha = nn.ParameterDict()
        self.inject_layers: List[int] = []
        self._inject_layer_set = set()
        self._num_model_layers = int(
            getattr(getattr(config, "text_config", None), "num_hidden_layers", 0) or 0
        )
        self.supports_layer_fusion = True
        self.supports_pre_mlp_layer_fusion = True
        self.resolve_inject_layers_for_model(self._num_model_layers)

    def _build_text_mask(
        self,
        hidden_states: torch.Tensor,
        image_token_mask: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        text_mask = ~image_token_mask[batch_idx].to(device=hidden_states.device, dtype=torch.bool)
        if attention_mask is not None and attention_mask.shape[:2] == hidden_states.shape[:2]:
            text_mask = text_mask & attention_mask[batch_idx].to(
                device=hidden_states.device, dtype=torch.bool
            )
        return text_mask

    def _new_gate_param(self) -> nn.Parameter:
        init = float(self.recovery_gate_init)
        if self.recovery_gate_mode == "per_channel":
            return nn.Parameter(torch.full((self.hidden_size,), init))
        if self.recovery_gate_mode == "per_head":
            return nn.Parameter(torch.full((self.recovery_num_heads,), init))
        return nn.Parameter(torch.tensor(init))

    def _gate_tensor(
        self, gate_param: torch.Tensor, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        g = gate_param.to(device=device, dtype=dtype)
        if self.recovery_gate_mode == "per_channel":
            return g.view(1, 1, self.hidden_size)
        if self.recovery_gate_mode == "per_head":
            head_dim = self.hidden_size // self.recovery_num_heads
            g = g.view(self.recovery_num_heads, 1).repeat(1, head_dim).reshape(self.hidden_size)
            return g.view(1, 1, self.hidden_size)
        return g.view(1, 1, 1)

    def resolve_inject_layers_for_model(self, num_layers: int):
        self._num_model_layers = int(num_layers or 0)
        self.inject_layers = _parse_layer_list(
            self._inject_layers_raw, self._num_model_layers, default_layer=12
        )
        self._inject_layer_set = set((int(v) for v in self.inject_layers))
        rebuilt_blocks = nn.ModuleDict()
        rebuilt_alphas = nn.ParameterDict()
        if self.inject_layers:
            if self.recovery_share_route_params:
                key = "shared"
                src_block_key = (
                    key if key in self.layer_route_blocks else str(int(self.inject_layers[0]))
                )
                src_gate_key = (
                    key if key in self.layer_gate_alpha else str(int(self.inject_layers[0]))
                )
                if src_block_key in self.layer_route_blocks:
                    rebuilt_blocks[key] = self.layer_route_blocks[src_block_key]
                else:
                    rebuilt_blocks[key] = _RecoveryVisRouteBlock(
                        hidden_size=self.hidden_size,
                        num_heads=self.recovery_num_heads,
                        attn_dropout=self.recovery_attn_dropout,
                    )
                if src_gate_key in self.layer_gate_alpha:
                    rebuilt_alphas[key] = self.layer_gate_alpha[src_gate_key]
                else:
                    rebuilt_alphas[key] = self._new_gate_param()
            else:
                for idx in self.inject_layers:
                    key = str(int(idx))
                    if key in self.layer_route_blocks:
                        rebuilt_blocks[key] = self.layer_route_blocks[key]
                    else:
                        rebuilt_blocks[key] = _RecoveryVisRouteBlock(
                            hidden_size=self.hidden_size,
                            num_heads=self.recovery_num_heads,
                            attn_dropout=self.recovery_attn_dropout,
                        )
                    if key in self.layer_gate_alpha:
                        rebuilt_alphas[key] = self.layer_gate_alpha[key]
                    else:
                        rebuilt_alphas[key] = self._new_gate_param()
        self.layer_route_blocks = rebuilt_blocks
        self.layer_gate_alpha = rebuilt_alphas
        self.supports_layer_fusion = bool(self.inject_layers)
        if self.inject_layers:
            print(
                f"[recovery] route layers = {self.inject_layers}, gate_mode = {self.recovery_gate_mode}, share_route_params = {self.recovery_share_route_params}, zero_touch = {self.recovery_enable_zero_touch}"
            )

    def load_model(self, **kwargs):
        pretrained_connector_path = kwargs.get("pretrained_connector_path", None)
        if pretrained_connector_path is not None:
            import os

            weight_path = os.path.join(pretrained_connector_path, "pytorch_model.bin")
            state_dict = torch.load(weight_path, map_location="cpu")
            if any((k.startswith("connector.") for k in state_dict.keys())):
                state_dict = {k[len("connector.") :]: v for (k, v) in state_dict.items()}
            if any((k.startswith("_connector.") for k in state_dict.keys())):
                state_dict = {k[len("_connector.") :]: v for (k, v) in state_dict.items()}
            model_state = self.state_dict()
            filtered = {}
            shape_mismatch = []
            for k, v in state_dict.items():
                if k not in model_state:
                    continue
                if tuple(v.shape) != tuple(model_state[k].shape):
                    shape_mismatch.append((k, tuple(v.shape), tuple(model_state[k].shape)))
                    continue
                filtered[k] = v
            (missing, unexpected) = self.load_state_dict(filtered, strict=False)
            route_missing = [
                k
                for k in missing
                if k.startswith("layer_route_blocks.") or k.startswith("layer_gate_alpha.")
            ]
            normal_missing = [k for k in missing if k not in route_missing]
            if normal_missing:
                print(f"Missing keys when loading recovery connector: {len(normal_missing)}")
            if route_missing:
                print(
                    f"Expected missing keys for recovery-new route modules under warm-start: {len(route_missing)}"
                )
            if unexpected:
                print(f"Unexpected keys when loading recovery connector: {len(unexpected)}")
            if shape_mismatch:
                print(f"Skipped shape-mismatch keys when loading recovery: {len(shape_mismatch)}")
                for k, s_ckpt, s_model in shape_mismatch[:10]:
                    print(f"  {k}: ckpt{s_ckpt} vs model{s_model}")
            print(f"Loading recovery connector from {weight_path}")
        for p in self.parameters():
            p.requires_grad = False

    def apply_layer_fusion(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        image_token_mask: Optional[torch.Tensor],
        vision_features: Optional[torch.Tensor],
        image_counts: Optional[List[int]],
        attention_mask: Optional[torch.Tensor] = None,
        null_image_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if int(layer_idx) not in self._inject_layer_set:
            return hidden_states
        if hidden_states.dim() != 3:
            return hidden_states
        if image_token_mask is None or image_counts is None or vision_features is None:
            self.last_metrics[f"encore/recovery_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        if image_token_mask.shape[:2] != hidden_states.shape[:2]:
            self.last_metrics[f"encore/recovery_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        key = "shared" if self.recovery_share_route_params else str(int(layer_idx))
        if key not in self.layer_route_blocks or key not in self.layer_gate_alpha:
            self.last_metrics[f"encore/recovery_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        if null_image_mask is not None:
            null_image_mask = torch.as_tensor(
                null_image_mask, device=hidden_states.device, dtype=torch.bool
            )
        updated = hidden_states.clone()
        route_strength_vals = []
        global_img_offset = 0
        route_block = self.layer_route_blocks[key]
        for b in range(hidden_states.size(0)):
            num_images = int(image_counts[b]) if b < len(image_counts) else 0
            mem_chunks = []
            if num_images > 0:
                for i in range(num_images):
                    img_idx = global_img_offset + i
                    if img_idx >= int(vision_features.size(0)):
                        continue
                    if null_image_mask is not None and img_idx < null_image_mask.numel():
                        if bool(null_image_mask[img_idx].item()):
                            continue
                    mem_chunks.append(vision_features[img_idx])
                global_img_offset += num_images
            text_mask = self._build_text_mask(hidden_states, image_token_mask, attention_mask, b)
            text_idx = torch.nonzero(text_mask, as_tuple=False).squeeze(1)
            has_text = bool(text_idx.numel() > 0)
            if has_text:
                q_idx = text_idx
            else:
                if not self.recovery_enable_zero_touch:
                    continue
                q_idx = torch.zeros((1,), dtype=torch.long, device=hidden_states.device)
            has_valid_mem = bool(len(mem_chunks) > 0)
            if has_valid_mem:
                vision_mem = (
                    torch.cat(mem_chunks, dim=0).unsqueeze(0).to(device=hidden_states.device)
                )
                if vision_mem.size(-1) != self.hidden_size:
                    if vision_mem.size(-1) == self.vision_hidden_size:
                        vision_mem = self.embed_extractor.out_proj(
                            self.embed_extractor.out_norm(vision_mem.to(dtype=hidden_states.dtype))
                        )
                    else:
                        if not self.recovery_enable_zero_touch:
                            self.last_metrics[
                                f"encore/recovery_route_strength_layer_{int(layer_idx)}"
                            ] = 0.0
                            continue
                        has_valid_mem = False
            if not has_valid_mem and (not self.recovery_enable_zero_touch):
                continue
            q = updated[b, q_idx, :].unsqueeze(0)
            if has_valid_mem:
                kv_mem = vision_mem.to(dtype=hidden_states.dtype)
            else:
                kv_mem = q
            z = route_block(q, kv_mem)
            gate = self._gate_tensor(self.layer_gate_alpha[key], dtype=q.dtype, device=q.device)
            sample_gate = q.new_tensor(1.0 if has_text and has_valid_mem else 0.0)
            routed = q + gate * z * sample_gate
            updated[b, q_idx, :] = routed.squeeze(0)
            if bool(sample_gate.item() > 0):
                route_strength_vals.append(
                    float((gate * z).float().norm(dim=-1).mean().detach().item())
                )
        route_strength = float(sum(route_strength_vals) / max(len(route_strength_vals), 1))
        self.last_metrics[f"encore/recovery_route_strength_layer_{int(layer_idx)}"] = route_strength
        return updated

    def get_encore_metrics(self):
        metrics = dict(self.last_metrics)
        metrics["encore/recovery_num_route_layers"] = float(len(self.inject_layers))
        vals = []
        for idx in self.inject_layers:
            key = f"encore/recovery_route_strength_layer_{int(idx)}"
            if key in metrics:
                vals.append(float(metrics[key]))
        if vals:
            t = torch.tensor(vals, dtype=torch.float32)
            metrics["encore/recovery_route_strength"] = float(t.mean().item())
        else:
            metrics["encore/recovery_route_strength"] = 0.0
        if len(self.inject_layers) > 1:
            if vals:
                t = torch.tensor(vals, dtype=torch.float32)
                metrics["encore/recovery_route_strength_mean_selected"] = float(t.mean().item())
                metrics["encore/recovery_route_strength_std_selected"] = float(
                    t.std(unbiased=False).item()
                )
                metrics["encore/recovery_route_strength_max_selected"] = float(t.max().item())
                metrics["encore/recovery_route_strength_min_selected"] = float(t.min().item())
        return metrics
