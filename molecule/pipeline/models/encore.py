import math
from typing import List, Optional
import torch
import torch.nn as nn


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _resolve_num_heads(hidden_size: int, requested_heads: Optional[int], fallback: int = 8) -> int:
    candidates = []
    if requested_heads is not None:
        try:
            candidates.append(int(requested_heads))
        except (TypeError, ValueError):
            pass
    candidates.extend([int(fallback), 16, 12, 8, 6, 4, 3, 2, 1])
    for heads in candidates:
        if heads > 0 and hidden_size % heads == 0:
            return heads
    return 1


def _parse_layer_list(raw_value, num_layers: int, default_layer: int) -> List[int]:
    if num_layers <= 0:
        return []
    default_layer = min(max(int(default_layer), 0), num_layers - 1)
    if raw_value is None:
        return [default_layer]
    if isinstance(raw_value, (list, tuple)):
        values = list(raw_value)
    else:
        text = str(raw_value).strip().lower()
        if text in ("", "none", "null", "off"):
            return []
        if text == "auto":
            return [default_layer]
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
        return [default_layer]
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


class CompressorEmbedExtractor(nn.Module):
    def __init__(
        self,
        vision_hidden_size: int,
        llama_hidden_size: int,
        text_hidden_size: int,
        num_queries: int,
        num_heads: int,
        inject_type: str = "gated",
        dropout: float = 0.1,
        use_query_self_attn: bool = True,
        use_ffn: bool = True,
        ffn_ratio: float = 4.0,
        gate_init: float = -4.0,
        gate_channelwise: bool = True,
        low_rank: int = 32,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.inject_type = str(inject_type).lower()
        self.use_query_self_attn = bool(use_query_self_attn)
        self.use_ffn = bool(use_ffn)
        self.low_rank = max(int(low_rank), 1)
        self.base_queries = nn.Parameter(
            torch.randn(1, self.num_queries, vision_hidden_size) * 0.02
        )
        self.norm_q = nn.LayerNorm(vision_hidden_size)
        self.norm_kv = nn.LayerNorm(vision_hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=vision_hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_self_q = nn.LayerNorm(vision_hidden_size)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=vision_hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        if not self.use_query_self_attn:
            self.norm_self_q.requires_grad_(False)
            self.self_attn.requires_grad_(False)
        if self.inject_type == "gated":
            self.instruction_proj = nn.Sequential(
                nn.LayerNorm(text_hidden_size),
                nn.Linear(text_hidden_size, vision_hidden_size),
                nn.GELU(),
                nn.Linear(vision_hidden_size, vision_hidden_size),
            )
            gate_shape = (1, 1, vision_hidden_size) if bool(gate_channelwise) else (1, 1, 1)
            self.gate_logit = nn.Parameter(torch.full(gate_shape, float(gate_init)))
        elif self.inject_type == "film":
            hidden = max(vision_hidden_size, text_hidden_size)
            self.film_gamma = nn.Sequential(
                nn.LayerNorm(text_hidden_size),
                nn.Linear(text_hidden_size, hidden),
                nn.GELU(),
                nn.Linear(hidden, vision_hidden_size),
            )
            self.film_beta = nn.Sequential(
                nn.LayerNorm(text_hidden_size),
                nn.Linear(text_hidden_size, hidden),
                nn.GELU(),
                nn.Linear(hidden, vision_hidden_size),
            )
        elif self.inject_type in ("low_rank", "lowrank", "lora"):
            self.low_rank_A = nn.Parameter(torch.randn(text_hidden_size, self.low_rank) * 0.02)
            self.low_rank_B = nn.Parameter(torch.randn(self.low_rank, vision_hidden_size) * 0.02)
            self.low_rank_scale = nn.Parameter(torch.tensor(1.0))
        elif self.inject_type in ("linear", "full_linear", "full"):
            self.linear_proj = nn.Sequential(
                nn.LayerNorm(text_hidden_size), nn.Linear(text_hidden_size, vision_hidden_size)
            )
            self.linear_scale = nn.Parameter(torch.tensor(1.0))
        else:
            raise ValueError(
                f"Unsupported compressor inject type: {self.inject_type}. Expected one of gated|film|low_rank|linear."
            )
        if self.use_ffn:
            self.norm_ffn = nn.LayerNorm(vision_hidden_size)
            self.ffn = nn.Sequential(
                nn.Linear(vision_hidden_size, int(vision_hidden_size * ffn_ratio)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(vision_hidden_size * ffn_ratio), vision_hidden_size),
                nn.Dropout(dropout),
            )
        self.out_norm = nn.LayerNorm(vision_hidden_size)
        self.out_proj = nn.Linear(vision_hidden_size, llama_hidden_size)
        self.last_metrics = {}

    def _build_instruction_delta(
        self, instruction_embedding: Optional[torch.Tensor], batch_size: int, device, dtype
    ):
        if instruction_embedding is None:
            return (None, None)
        e = instruction_embedding.to(device=device, dtype=dtype)
        if e.dim() != 2:
            raise ValueError(
                f"compressor expects instruction embedding with shape [B, D], got {tuple(e.shape)}"
            )
        if e.size(0) != batch_size:
            raise ValueError(
                f"compressor instruction embedding batch mismatch: got {e.size(0)}, expected {batch_size}"
            )
        if self.inject_type == "gated":
            delta = self.instruction_proj(e).unsqueeze(1)
            gate = torch.sigmoid(self.gate_logit.to(device=device, dtype=dtype))
            return (gate * delta, gate)
        if self.inject_type == "film":
            gamma = 1.0 + 0.1 * torch.tanh(self.film_gamma(e))
            beta = self.film_beta(e)
            return ((gamma.unsqueeze(1), beta.unsqueeze(1)), None)
        if self.inject_type in ("linear", "full_linear", "full"):
            delta = self.linear_proj(e)
            scale = self.linear_scale.to(device=device, dtype=dtype)
            return (scale * delta.unsqueeze(1), scale)
        coeff = e @ self.low_rank_A.to(device=device, dtype=dtype)
        delta = coeff @ self.low_rank_B.to(device=device, dtype=dtype)
        scale = self.low_rank_scale.to(device=device, dtype=dtype) / math.sqrt(float(self.low_rank))
        return (scale * delta.unsqueeze(1), scale)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        instruction_embedding: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        gate_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = vision_tokens.size(0)
        queries = self.base_queries.expand(batch_size, -1, -1).to(
            device=vision_tokens.device, dtype=vision_tokens.dtype
        )
        (instr_obj, aux) = self._build_instruction_delta(
            instruction_embedding,
            batch_size=batch_size,
            device=vision_tokens.device,
            dtype=vision_tokens.dtype,
        )
        if self.inject_type == "film":
            if instr_obj is not None:
                (gamma, beta) = instr_obj
                queries = gamma * queries + beta
        elif instr_obj is not None:
            queries = queries + instr_obj
        self_attn_out = None
        if self.use_query_self_attn:
            self_q = self.norm_self_q(queries)
            (self_attn_out, _) = self.self_attn(
                query=self_q, key=self_q, value=self_q, need_weights=False
            )
            if gate_scale is not None:
                self_attn_out = self_attn_out * gate_scale
            queries = queries + self_attn_out
        q_norm = self.norm_q(queries)
        kv_norm = self.norm_kv(vision_tokens)
        (attn_out, _) = self.cross_attn(
            query=q_norm,
            key=kv_norm,
            value=kv_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        if gate_scale is not None:
            attn_out = attn_out * gate_scale
        x = queries + attn_out
        ffn_out = x.new_zeros(x.shape)
        if self.use_ffn:
            ffn_out = self.ffn(self.norm_ffn(x))
            if gate_scale is not None:
                ffn_out = ffn_out * gate_scale
            x = x + ffn_out
        out = self.out_proj(self.out_norm(x))
        with torch.no_grad():
            q_norm_mean = queries.float().norm(dim=-1).mean().detach()
            dx_norm = (x - queries).float().norm(dim=-1).mean().detach()
            rel = dx_norm / (q_norm_mean + 1e-06)
            metrics = {"delta_norm": float(dx_norm.item()), "rel_strength": float(rel.item())}
            if (
                self.inject_type in ("low_rank", "lowrank", "lora", "linear", "full_linear", "full")
                and aux is not None
            ):
                metrics["inject_scale"] = float(aux.float().detach().item())
            self.last_metrics = metrics
        return out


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


class EncoreAdapter(nn.Module):
    def __init__(
        self,
        vision_hidden_size: int,
        llama_hidden_size: int,
        text_hidden_size: int,
        num_hidden_layers: int,
        num_queries: int = 128,
        encore_dropout: float = 0.1,
        encore_embed_fusion: bool = True,
        encore_use_self_attn: bool = True,
        compressor_query_inject_type: str = "low_rank",
        compressor_embed_use_ffn: bool = True,
        compressor_embed_ffn_ratio: float = 4.0,
        compressor_gate_init: float = -4.0,
        compressor_gate_channelwise: bool = True,
        compressor_low_rank: int = 64,
        recovery_route_layers: str = "16",
        recovery_gate_init: float = 0.001,
        recovery_num_heads: Optional[int] = 8,
        recovery_attn_dropout: float = 0.0,
        recovery_gate_mode: str = "per_channel",
        encore_gate_tau: float = 0.18,
        encore_gate_slope: float = 8.0,
        encore_gamma_max: float = 0.1,
        encore_gate_gamma_min: float = 0.0,
        encore_gate_use_zscore: bool = False,
        encore_gate_sigma_default: float = 0.001,
        encore_gate_sigma_floor: float = 0.0001,
        encore_gate_entropy_ema: bool = False,
        encore_gate_entropy_ema_decay: float = 0.9,
        encore_gate_warmup_steps: int = 1200,
        encore_norm_cap_eps: float = 0.1,
        encore_delta_orth: bool = False,
    ):
        super().__init__()
        self.hidden_size = int(llama_hidden_size)
        self.vision_hidden_size = int(vision_hidden_size)
        self.text_hidden_size = int(text_hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.embed_fusion_enabled = _as_bool(encore_embed_fusion, True)
        self.embed_extractor = CompressorEmbedExtractor(
            vision_hidden_size=self.vision_hidden_size,
            llama_hidden_size=self.hidden_size,
            text_hidden_size=self.text_hidden_size,
            num_queries=int(num_queries),
            num_heads=_resolve_num_heads(
                self.vision_hidden_size, requested_heads=recovery_num_heads, fallback=8
            ),
            inject_type=str(compressor_query_inject_type or "low_rank").lower(),
            dropout=float(encore_dropout),
            use_query_self_attn=_as_bool(encore_use_self_attn, True),
            use_ffn=_as_bool(compressor_embed_use_ffn, True),
            ffn_ratio=float(compressor_embed_ffn_ratio),
            gate_init=float(compressor_gate_init),
            gate_channelwise=_as_bool(compressor_gate_channelwise, True),
            low_rank=int(compressor_low_rank),
        )
        self.recovery_gate_init = float(recovery_gate_init)
        self.recovery_attn_dropout = float(recovery_attn_dropout)
        self.recovery_gate_mode = _parse_gate_mode(recovery_gate_mode)
        self.recovery_num_heads = _resolve_num_heads(
            self.hidden_size, recovery_num_heads, fallback=8
        )
        self._inject_layers_raw = recovery_route_layers
        self.encore_gate_tau_default = _safe_float(encore_gate_tau, 0.18)
        self.encore_gate_slope = _safe_float(encore_gate_slope, 8.0)
        self.encore_gamma_max = _safe_float(encore_gamma_max, 0.1)
        self.encore_gamma_min = _safe_float(encore_gate_gamma_min, 0.0)
        self.encore_gate_use_zscore = _as_bool(encore_gate_use_zscore, False)
        self.encore_gate_sigma_default = _safe_float(encore_gate_sigma_default, 0.001)
        self.encore_gate_sigma_floor = _safe_float(encore_gate_sigma_floor, 0.0001)
        self.encore_gate_entropy_ema = _as_bool(encore_gate_entropy_ema, False)
        self.encore_gate_entropy_ema_decay = float(
            min(max(_safe_float(encore_gate_entropy_ema_decay, 0.9), 0.0), 0.9999)
        )
        self.encore_gate_warmup_steps = max(int(encore_gate_warmup_steps or 0), 0)
        self.encore_norm_cap_eps = _safe_float(encore_norm_cap_eps, 0.1)
        self.encore_delta_orth = _as_bool(encore_delta_orth, False)
        self.layer_route_blocks = nn.ModuleDict()
        self.layer_gate_alpha = nn.ParameterDict()
        self.inject_layers: List[int] = []
        self._inject_layer_set = set()
        self.last_metrics = {}
        self._train_step = 0
        self._entropy_ema_state = {}
        self._entropy_batch_obs = {}
        self.resolve_inject_layers_for_model(self.num_hidden_layers)

    def resolve_inject_layers_for_model(self, num_layers: int):
        num_layers = int(num_layers or 0)
        default_layer = max(min(num_layers // 2, num_layers - 1), 0) if num_layers > 0 else 0
        self.inject_layers = _parse_layer_list(
            self._inject_layers_raw, num_layers, default_layer=default_layer
        )
        self._inject_layer_set = set((int(v) for v in self.inject_layers))
        rebuilt_blocks = nn.ModuleDict()
        rebuilt_alphas = nn.ParameterDict()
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

    def begin_forward(self):
        self._entropy_batch_obs = {}

    def end_forward(self):
        self._commit_entropy_ema()

    def _gate_max(self) -> float:
        if not self.training or self.encore_gate_warmup_steps <= 0:
            return float(self.encore_gamma_max)
        ratio = float(self._train_step) / float(self.encore_gate_warmup_steps)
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
        prev = self._entropy_ema_state.get(int(layer_idx), self._layer_tau(layer_idx))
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
        if not self.encore_gate_entropy_ema or not self._entropy_batch_obs:
            return
        decay = float(self.encore_gate_entropy_ema_decay)
        for layer_idx, vals in self._entropy_batch_obs.items():
            if not vals:
                continue
            cur = float(sum(vals) / max(len(vals), 1))
            prev = self._entropy_ema_state.get(int(layer_idx), self._layer_tau(layer_idx))
            ema = decay * float(prev) + (1.0 - decay) * cur
            ema = float(min(max(ema, 0.0), 1.0))
            self._entropy_ema_state[int(layer_idx)] = ema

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

    @staticmethod
    def _orthogonalize_delta(base_tokens: torch.Tensor, delta_tokens: torch.Tensor) -> torch.Tensor:
        base_f = base_tokens.float()
        delta_f = delta_tokens.float()
        denom = (base_f * base_f).sum(dim=-1, keepdim=True).clamp_min(1e-06)
        proj = (delta_f * base_f).sum(dim=-1, keepdim=True) / denom
        orth = delta_f - proj * base_f
        return orth.to(dtype=delta_tokens.dtype)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        instruction_embedding: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.training:
            self._train_step += 1
        if vision_tokens is None:
            raise ValueError("EncoreAdapter expects vision tokens as input.")
        if vision_tokens.dim() == 2:
            vision_tokens = vision_tokens.unsqueeze(1)
        if vision_tokens.dim() != 3:
            raise ValueError(f"vision_tokens must be [B, N, D], got {tuple(vision_tokens.shape)}")
        self.begin_forward()
        if self.embed_fusion_enabled:
            out = self.embed_extractor(
                vision_tokens,
                instruction_embedding=instruction_embedding,
                key_padding_mask=key_padding_mask,
                gate_scale=None,
            )
        else:
            out = self.embed_extractor.out_proj(
                self.embed_extractor.out_norm(
                    self.embed_extractor.base_queries.expand(vision_tokens.size(0), -1, -1).to(
                        device=vision_tokens.device, dtype=vision_tokens.dtype
                    )
                )
            )
        embed_metrics = getattr(self.embed_extractor, "last_metrics", {}) or {}
        self.last_metrics = {
            "encore/fusion_strength_embed": embed_metrics.get("delta_norm", 0.0),
            "encore/rel_strength_embed": embed_metrics.get("rel_strength", 0.0),
        }
        if "inject_scale" in embed_metrics:
            self.last_metrics["encore/embed_inject_scale"] = embed_metrics["inject_scale"]
        return out

    def apply_layer_fusion(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        image_token_mask: Optional[torch.Tensor],
        vision_features: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if int(layer_idx) not in self._inject_layer_set:
            return hidden_states
        if hidden_states.dim() != 3:
            return hidden_states
        if image_token_mask is None or vision_features is None:
            self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        if image_token_mask.shape[:2] != hidden_states.shape[:2]:
            self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        if vision_features.dim() != 3 or vision_features.size(0) != hidden_states.size(0):
            self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        key = str(int(layer_idx))
        if key not in self.layer_route_blocks or key not in self.layer_gate_alpha:
            self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = 0.0
            return hidden_states
        updated = hidden_states.clone()
        route_strength_vals = []
        route_block = self.layer_route_blocks[key]
        image_token_mask = image_token_mask.to(device=hidden_states.device, dtype=torch.bool)
        attn_2d = None
        if attention_mask is not None and attention_mask.dim() == 2:
            attn_2d = attention_mask.to(device=hidden_states.device, dtype=torch.bool)
        for b in range(hidden_states.size(0)):
            mem = vision_features[b]
            if mem.numel() == 0:
                continue
            text_mask = ~image_token_mask[b]
            if attn_2d is not None and attn_2d.shape == image_token_mask.shape:
                text_mask = text_mask & attn_2d[b]
            text_idx = torch.nonzero(text_mask, as_tuple=False).squeeze(1)
            if text_idx.numel() == 0:
                continue
            q = updated[b, text_idx, :].unsqueeze(0)
            kv = mem.unsqueeze(0).to(device=hidden_states.device, dtype=hidden_states.dtype)
            (z, attn) = route_block(q, kv, return_attn=True)
            gate = self._gate_tensor(self.layer_gate_alpha[key], dtype=q.dtype, device=q.device)
            delta_raw = gate * z
            if self.encore_delta_orth:
                delta_raw = self._orthogonalize_delta(q, delta_raw)
            (delta_capped, _) = self._apply_norm_cap(q, delta_raw)
            entropy_norm = self._entropy_norm_from_attn(attn)
            (gamma_t, _) = self._entropy_gate(layer_idx, entropy_norm, q.device, q.dtype)
            gamma = gamma_t.view(1, 1, 1)
            delta = gamma * delta_capped
            routed = q + delta
            updated[b, text_idx, :] = routed.squeeze(0)
            d_norm = delta.float().norm(dim=-1).mean()
            route_strength_vals.append(float(d_norm.detach().float().item()))
            if self.encore_gate_entropy_ema:
                self._entropy_batch_obs.setdefault(int(layer_idx), []).append(float(entropy_norm))
        route_strength = float(sum(route_strength_vals) / max(len(route_strength_vals), 1))
        self.last_metrics[f"encore/encore_route_strength_layer_{int(layer_idx)}"] = route_strength
        return updated

    def get_encore_metrics(self):
        return dict(self.last_metrics)
