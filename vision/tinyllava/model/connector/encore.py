import math
import torch
import torch.nn as nn
from . import register_connector
from .recovery import RecoveryConnector, _parse_layer_list


def _safe_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _to_bool(value, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


class _EncoreVisRouteBlock(nn.Module):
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

    def forward(
        self, text_tokens: torch.Tensor, vision_tokens: torch.Tensor, return_attn: bool = False
    ):
        q = self.norm_q(text_tokens)
        kv = self.norm_kv(vision_tokens)
        (z, attn) = self.cross_attn(q, kv, kv, need_weights=bool(return_attn))
        if return_attn:
            return (z, attn)
        return z


@register_connector("encore")
class EncoreConnector(RecoveryConnector):
    """
    ENCORE bounds the recovery update during inference:
      1) entropy gate (tau/slope/gamma_max)
      2) norm cap on route delta
      3) optional delta orthogonalization (default off)
    """

    def __init__(self, config):
        self.encore_gate_tau_default = _safe_float(
            getattr(config, "encore_gate_tau", getattr(config, "conditioning_gate_tau", 0.18)), 0.18
        )
        self.encore_gate_slope = _safe_float(
            getattr(config, "encore_gate_slope", getattr(config, "conditioning_gate_slope", 8.0)),
            8.0,
        )
        self.encore_gamma_max = _safe_float(
            getattr(config, "encore_gamma_max", getattr(config, "conditioning_gamma_max", 0.05)),
            0.05,
        )
        self.encore_gamma_min = _safe_float(
            getattr(
                config, "encore_gate_gamma_min", getattr(config, "conditioning_gate_gamma_min", 0.0)
            ),
            0.0,
        )
        self.encore_gate_use_zscore = _to_bool(
            getattr(
                config,
                "encore_gate_use_zscore",
                getattr(config, "conditioning_gate_use_zscore", False),
            ),
            False,
        )
        self.encore_gate_sigma_default = _safe_float(
            getattr(
                config,
                "encore_gate_sigma_default",
                getattr(config, "conditioning_gate_sigma_default", 0.001),
            ),
            0.001,
        )
        self.encore_gate_sigma_floor = _safe_float(
            getattr(
                config,
                "encore_gate_sigma_floor",
                getattr(config, "conditioning_gate_sigma_floor", 0.0001),
            ),
            0.0001,
        )
        self.encore_gate_entropy_ema = _to_bool(
            getattr(
                config,
                "encore_gate_entropy_ema",
                getattr(config, "conditioning_gate_entropy_ema", False),
            ),
            False,
        )
        self.encore_gate_entropy_ema_decay = float(
            min(
                max(
                    _safe_float(
                        getattr(
                            config,
                            "encore_gate_entropy_ema_decay",
                            getattr(config, "conditioning_gate_entropy_ema_decay", 0.9),
                        ),
                        0.9,
                    ),
                    0.0,
                ),
                0.9999,
            )
        )
        self.encore_gate_warmup_steps = max(
            int(
                getattr(
                    config,
                    "encore_gate_warmup_steps",
                    getattr(config, "conditioning_gate_warmup_steps", 1200),
                )
                or 1200
            ),
            0,
        )
        self.encore_norm_cap_eps = _safe_float(
            getattr(
                config, "encore_norm_cap_eps", getattr(config, "conditioning_norm_cap_eps", 0.1)
            ),
            0.1,
        )
        self.encore_delta_orth = _to_bool(getattr(config, "encore_delta_orth", False), False)
        self.encore_use_channel_gate = _to_bool(
            getattr(config, "encore_use_channel_gate", True), True
        )
        super().__init__(config)
        self._encore_train_step = 0
        self._encore_entropy_ema_state = {}
        self._encore_entropy_batch_obs = {}
        self.supports_attention_entropy = True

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
                    rebuilt_blocks[key] = _EncoreVisRouteBlock(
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
                        rebuilt_blocks[key] = _EncoreVisRouteBlock(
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
                f"[encore] route layers = {self.inject_layers}, gate_mode = {self.recovery_gate_mode}, use_channel_gate = {self.encore_use_channel_gate}, share_route_params = {self.recovery_share_route_params}, entropy(tau={self.encore_gate_tau_default}, slope={self.encore_gate_slope}, max={self.encore_gamma_max}), norm_cap_eps = {self.encore_norm_cap_eps}, delta_orth = {self.encore_delta_orth}"
            )

    def clear_runtime_cache(self):
        self._commit_entropy_ema()
        self._encore_entropy_batch_obs = {}

    def _gate_max(self) -> float:
        if not self.training or self.encore_gate_warmup_steps <= 0:
            return float(self.encore_gamma_max)
        ratio = float(self._encore_train_step) / float(self.encore_gate_warmup_steps)
        ratio = min(max(ratio, 0.0), 1.0)
        return float(self.encore_gamma_max) * ratio

    def _layer_tau(self, layer_idx: int) -> float:
        return float(self.encore_gate_tau_default)

    def _layer_sigma(self, layer_idx: int) -> float:
        default_sigma = max(
            float(self.encore_gate_sigma_default), float(self.encore_gate_sigma_floor)
        )
        return float(default_sigma)

    def _entropy_for_gate(self, layer_idx: int, entropy_norm: float) -> float:
        if not self.encore_gate_entropy_ema:
            return float(entropy_norm)
        prev = self._encore_entropy_ema_state.get(int(layer_idx), self._layer_tau(layer_idx))
        decay = float(self.encore_gate_entropy_ema_decay)
        blended = decay * float(prev) + (1.0 - decay) * float(entropy_norm)
        return float(min(max(blended, 0.0), 1.0))

    def _entropy_gate(self, layer_idx: int, entropy_norm: float, device, dtype):
        tau = self._layer_tau(layer_idx)
        sigma = self._layer_sigma(layer_idx)
        entropy_for_gate = self._entropy_for_gate(layer_idx, entropy_norm)
        gate_max = self._gate_max()
        if gate_max <= 0:
            return (torch.tensor(0.0, device=device, dtype=dtype), float(entropy_for_gate))
        gamma_floor = min(max(float(self.encore_gamma_min), 0.0), gate_max)
        centered = float(entropy_for_gate) - float(tau)
        if self.encore_gate_use_zscore:
            centered = centered / max(float(sigma), float(self.encore_gate_sigma_floor))
        x = float(self.encore_gate_slope) * centered
        x = max(min(x, 30.0), -30.0)
        gate = 1.0 / (1.0 + math.exp(-x))
        gamma = gamma_floor + (gate_max - gamma_floor) * gate
        gamma = float(min(max(gamma, 0.0), gate_max))
        return (torch.tensor(gamma, device=device, dtype=dtype), float(entropy_for_gate))

    def _commit_entropy_ema(self):
        if not self.training:
            return
        if not self.encore_gate_entropy_ema or not self._encore_entropy_batch_obs:
            return
        decay = float(self.encore_gate_entropy_ema_decay)
        for layer_idx, vals in self._encore_entropy_batch_obs.items():
            if not vals:
                continue
            cur = float(sum(vals) / max(len(vals), 1))
            prev = self._encore_entropy_ema_state.get(int(layer_idx), self._layer_tau(layer_idx))
            ema = decay * float(prev) + (1.0 - decay) * cur
            ema = float(min(max(ema, 0.0), 1.0))
            self._encore_entropy_ema_state[int(layer_idx)] = ema

    @staticmethod
    def _entropy_norm_from_attn(attn: torch.Tensor) -> float:
        if not torch.is_tensor(attn) or attn.dim() < 3:
            return 1.0
        mem_len = int(attn.size(-1))
        if mem_len <= 1:
            return 0.0
        probs = attn.float().clamp_min(1e-12)
        entropy = -(probs * probs.log()).sum(dim=-1).mean()
        entropy_norm = entropy / math.log(float(mem_len))
        out = float(entropy_norm.detach().item())
        if not math.isfinite(out):
            return 1.0
        return float(min(max(out, 0.0), 1.0))

    def _apply_norm_cap(self, base_tokens: torch.Tensor, delta_tokens: torch.Tensor):
        if float(self.encore_norm_cap_eps) <= 0:
            return (
                delta_tokens,
                torch.tensor(1.0, device=delta_tokens.device, dtype=delta_tokens.dtype),
            )
        base_norm = base_tokens.float().norm(dim=-1).mean()
        delta_norm = delta_tokens.float().norm(dim=-1).mean()
        max_norm = float(self.encore_norm_cap_eps) * base_norm
        scale = (max_norm / (delta_norm + 1e-06)).clamp(max=1.0)
        return (
            delta_tokens * scale.to(dtype=delta_tokens.dtype),
            scale.to(dtype=delta_tokens.dtype),
        )

    def _project_memory(self, vision_mem: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Project pre-compression memory (vision dim) into the LLM hidden dim.

        Factored out so a subclass that swaps the compressor for a different projector can
        supply its own memory projection. Behaviour for encore itself is unchanged.
        """
        return self.embed_extractor.out_proj(
            self.embed_extractor.out_norm(vision_mem.to(dtype=dtype))
        )

    @staticmethod
    def _orthogonalize_delta(base_tokens: torch.Tensor, delta_tokens: torch.Tensor) -> torch.Tensor:
        base_f = base_tokens.float()
        delta_f = delta_tokens.float()
        denom = (base_f * base_f).sum(dim=-1, keepdim=True).clamp_min(1e-06)
        proj = (delta_f * base_f).sum(dim=-1, keepdim=True) / denom
        orth = delta_f - proj * base_f
        return orth.to(dtype=delta_tokens.dtype)

    def forward(self, x):
        if self.training:
            self._encore_train_step += 1
        self._encore_entropy_batch_obs = {}
        out = super().forward(x)
        self.last_metrics["encore/encore_gamma_max"] = float(self._gate_max())
        self.last_metrics["encore/encore_delta_orth_enabled"] = (
            1.0 if self.encore_delta_orth else 0.0
        )
        return out

    def apply_layer_fusion(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        image_token_mask: torch.Tensor,
        vision_features: torch.Tensor,
        image_counts,
        attention_mask=None,
        null_image_mask=None,
        **kwargs,
    ) -> torch.Tensor:
        if int(layer_idx) not in self._inject_layer_set:
            return hidden_states
        if hidden_states.dim() != 3:
            return hidden_states
        if image_token_mask is None or image_counts is None or vision_features is None:
            self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        if image_token_mask.shape[:2] != hidden_states.shape[:2]:
            self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        key = "shared" if self.recovery_share_route_params else str(int(layer_idx))
        if key not in self.layer_route_blocks or key not in self.layer_gate_alpha:
            self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        if null_image_mask is not None:
            null_image_mask = torch.as_tensor(
                null_image_mask, device=hidden_states.device, dtype=torch.bool
            )
        updated = hidden_states.clone()
        route_strength_vals = []
        entropy_vals = []
        entropy_gate_vals = []
        gamma_vals = []
        cap_vals = []
        cap_hit_vals = []
        hidden_norm_vals = []
        delta_raw_norm_vals = []
        delta_norm_vals = []
        shift_vals = []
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
                        vision_mem = self._project_memory(vision_mem, hidden_states.dtype)
                    else:
                        if not self.recovery_enable_zero_touch:
                            continue
                        has_valid_mem = False
            if not has_valid_mem and (not self.recovery_enable_zero_touch):
                continue
            q = updated[b, q_idx, :].unsqueeze(0)
            if has_valid_mem:
                kv_mem = vision_mem.to(dtype=hidden_states.dtype)
            else:
                kv_mem = q
            (z, attn) = route_block(q, kv_mem, return_attn=True)
            if self.encore_use_channel_gate:
                gate = self._gate_tensor(self.layer_gate_alpha[key], dtype=q.dtype, device=q.device)
                delta_raw = gate * z
            else:
                delta_raw = z
            if self.encore_delta_orth:
                delta_raw = self._orthogonalize_delta(q, delta_raw)
            (delta_capped, cap_scale) = self._apply_norm_cap(q, delta_raw)
            entropy_norm = self._entropy_norm_from_attn(attn)
            (gamma_t, entropy_for_gate) = self._entropy_gate(
                layer_idx, entropy_norm, q.device, q.dtype
            )
            sample_gate = q.new_tensor(1.0 if has_text and has_valid_mem else 0.0).view(1, 1, 1)
            gamma = gamma_t.view(1, 1, 1) * sample_gate
            delta = gamma * delta_capped
            routed = q + delta
            updated[b, q_idx, :] = routed.squeeze(0)
            if bool(sample_gate.item() > 0):
                q_norm = q.float().norm(dim=-1).mean()
                raw_norm = delta_raw.float().norm(dim=-1).mean()
                d_norm = delta.float().norm(dim=-1).mean()
                shift = d_norm / (q_norm + 1e-06)
                cap_scale_f = float(cap_scale.detach().float().item())
                route_strength_vals.append(float(d_norm.detach().float().item()))
                entropy_vals.append(float(entropy_norm))
                entropy_gate_vals.append(float(entropy_for_gate))
                gamma_vals.append(float(gamma.detach().float().mean().item()))
                cap_vals.append(cap_scale_f)
                cap_hit_vals.append(1.0 if cap_scale_f < 1.0 - 1e-06 else 0.0)
                hidden_norm_vals.append(float(q_norm.detach().float().item()))
                delta_raw_norm_vals.append(float(raw_norm.detach().float().item()))
                delta_norm_vals.append(float(d_norm.detach().float().item()))
                shift_vals.append(float(shift.detach().float().item()))
                self._encore_entropy_batch_obs.setdefault(int(layer_idx), []).append(
                    float(entropy_norm)
                )
        route_strength = float(sum(route_strength_vals) / max(len(route_strength_vals), 1))
        self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = route_strength
        self.last_metrics[f"encore/recovery_route_strength_layer_{int(layer_idx)}"] = route_strength
        self.last_metrics[f"encore/encore_entropy_norm_layer_{int(layer_idx)}"] = float(
            sum(entropy_vals) / max(len(entropy_vals), 1)
        )
        self.last_metrics[f"encore/encore_entropy_gate_layer_{int(layer_idx)}"] = float(
            sum(entropy_gate_vals) / max(len(entropy_gate_vals), 1)
        )
        self.last_metrics[f"encore/encore_gamma_layer_{int(layer_idx)}"] = float(
            sum(gamma_vals) / max(len(gamma_vals), 1)
        )
        self.last_metrics[f"encore/encore_cap_scale_layer_{int(layer_idx)}"] = float(
            sum(cap_vals) / max(len(cap_vals), 1)
        )
        self.last_metrics[f"encore/encore_cap_hit_ratio_layer_{int(layer_idx)}"] = float(
            sum(cap_hit_vals) / max(len(cap_hit_vals), 1)
        )
        self.last_metrics[f"encore/encore_hidden_norm_layer_{int(layer_idx)}"] = float(
            sum(hidden_norm_vals) / max(len(hidden_norm_vals), 1)
        )
        self.last_metrics[f"encore/encore_delta_raw_norm_layer_{int(layer_idx)}"] = float(
            sum(delta_raw_norm_vals) / max(len(delta_raw_norm_vals), 1)
        )
        self.last_metrics[f"encore/encore_delta_norm_layer_{int(layer_idx)}"] = float(
            sum(delta_norm_vals) / max(len(delta_norm_vals), 1)
        )
        self.last_metrics[f"encore/encore_shift_layer_{int(layer_idx)}"] = float(
            sum(shift_vals) / max(len(shift_vals), 1)
        )
        if self.encore_gate_entropy_ema:
            self.last_metrics[f"encore/encore_entropy_ema_layer_{int(layer_idx)}"] = float(
                self._encore_entropy_ema_state.get(int(layer_idx), self._layer_tau(layer_idx))
            )
        return updated

    def get_encore_metrics(self):
        metrics = dict(self.last_metrics)
        metrics["encore/encore_num_route_layers"] = float(len(self.inject_layers))
        metrics["encore/encore_use_channel_gate"] = 1.0 if self.encore_use_channel_gate else 0.0
        vals = []
        for idx in self.inject_layers:
            key = f"encore/encore_route_strength_layer_{int(idx)}"
            if key in metrics:
                vals.append(float(metrics[key]))
        if vals:
            t = torch.tensor(vals, dtype=torch.float32)
            metrics["encore/encore_route_strength"] = float(t.mean().item())
            metrics["encore/recovery_route_strength"] = float(t.mean().item())
        else:
            metrics["encore/encore_route_strength"] = 0.0
            metrics["encore/recovery_route_strength"] = 0.0
        if len(self.inject_layers) > 1 and vals:
            t = torch.tensor(vals, dtype=torch.float32)
            metrics["encore/encore_route_strength_mean_selected"] = float(t.mean().item())
            metrics["encore/encore_route_strength_std_selected"] = float(
                t.std(unbiased=False).item()
            )
            metrics["encore/encore_route_strength_max_selected"] = float(t.max().item())
            metrics["encore/encore_route_strength_min_selected"] = float(t.min().item())
        return metrics
