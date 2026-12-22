from typing import Optional
import math
import torch
import torch.nn as nn
from . import register_connector
from .base import Connector


def _bool_default_true(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "off")
    return bool(value)


def _bool_default_false(value) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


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


def _cfg_with_legacy(config, compressor_key: str, legacy_key: str, default=None):
    value = getattr(config, compressor_key, None)
    if value is None:
        value = getattr(config, legacy_key, None)
    if value is None:
        value = default
    return value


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
        queries_base = queries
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
            inject_delta_norm = (queries - queries_base).float().norm(dim=-1).mean().detach()
            inject_delta_rel = inject_delta_norm / (
                queries_base.float().norm(dim=-1).mean().detach() + 1e-06
            )
            q_norm_mean = queries.float().norm(dim=-1).mean().detach()
            dx_norm = (x - queries).float().norm(dim=-1).mean().detach()
            rel = dx_norm / (q_norm_mean + 1e-06)
            metrics = {
                "inject_delta_norm": float(inject_delta_norm.item()),
                "inject_delta_rel": float(inject_delta_rel.item()),
                "attn_norm": float(attn_out.float().norm(dim=-1).mean().detach().item()),
                "ffn_norm": float(ffn_out.float().norm(dim=-1).mean().detach().item()),
                "delta_norm": float(dx_norm.item()),
                "rel_strength": float(rel.item()),
            }
            if self_attn_out is not None:
                metrics["self_attn_norm"] = float(
                    self_attn_out.float().norm(dim=-1).mean().detach().item()
                )
            if self.inject_type == "gated" and aux is not None:
                metrics["inject_gate_mean"] = float(aux.float().mean().detach().item())
            if self.inject_type == "low_rank" and aux is not None:
                metrics["inject_scale"] = float(aux.float().detach().item())
                metrics["lowrank_out_norm"] = float(inject_delta_norm.item())
                metrics["lowrank_out_rel"] = float(inject_delta_rel.item())
            if self.inject_type in ("linear", "full_linear", "full") and aux is not None:
                metrics["inject_scale"] = float(aux.float().detach().item())
                metrics["linear_out_norm"] = float(inject_delta_norm.item())
                metrics["linear_out_rel"] = float(inject_delta_rel.item())
            self.last_metrics = metrics
        return out


@register_connector("compressor")
class CompressorConnector(Connector):
    def __init__(self, config):
        super().__init__()
        num_queries = getattr(config, "num_queries", None) or 32
        if num_queries <= 0:
            raise ValueError("num_queries must be > 0 for compressor.")
        self.num_queries = int(num_queries)
        self.hidden_size = int(config.hidden_size)
        self.vision_hidden_size = int(getattr(config, "vision_hidden_size", config.hidden_size))
        self.text_hidden_size = int(getattr(config, "hidden_size", self.hidden_size))
        vision_heads = getattr(getattr(config, "vision_config", None), "num_attention_heads", None)
        text_heads = getattr(getattr(config, "text_config", None), "num_attention_heads", None)
        embed_heads_cfg = _cfg_with_legacy(
            config, "compressor_embed_num_heads", "extractor_embed_num_heads", None
        )
        embed_num_heads = _resolve_num_heads(
            self.vision_hidden_size,
            embed_heads_cfg,
            fallback=vision_heads
            if vision_heads is not None
            else text_heads
            if text_heads is not None
            else 8,
        )
        self.embed_fusion_enabled = _bool_default_true(getattr(config, "encore_embed_fusion", True))
        use_query_self_attn = _bool_default_true(getattr(config, "encore_use_self_attn", True))
        inject_type = str(
            _cfg_with_legacy(
                config, "compressor_query_inject_type", "extractor_query_inject_type", "gated"
            )
            or "gated"
        ).lower()
        self.embed_extractor = CompressorEmbedExtractor(
            vision_hidden_size=self.vision_hidden_size,
            llama_hidden_size=self.hidden_size,
            text_hidden_size=self.text_hidden_size,
            num_queries=self.num_queries,
            num_heads=embed_num_heads,
            inject_type=inject_type,
            dropout=float(getattr(config, "encore_dropout", 0.1) or 0.1),
            use_query_self_attn=use_query_self_attn,
            use_ffn=_bool_default_true(
                _cfg_with_legacy(
                    config, "compressor_embed_use_ffn", "extractor_embed_use_ffn", True
                )
            ),
            ffn_ratio=float(
                _cfg_with_legacy(
                    config, "compressor_embed_ffn_ratio", "extractor_embed_ffn_ratio", 4.0
                )
                or 4.0
            ),
            gate_init=float(
                _cfg_with_legacy(config, "compressor_gate_init", "extractor_gate_init", -4.0)
                or -4.0
            ),
            gate_channelwise=_bool_default_true(
                _cfg_with_legacy(
                    config, "compressor_gate_channelwise", "extractor_gate_channelwise", True
                )
            ),
            low_rank=int(
                _cfg_with_legacy(config, "compressor_low_rank", "extractor_low_rank", 32) or 32
            ),
        )
        self._connector = nn.Identity()
        self.last_metrics = {}
        self.supports_instruction_embedding = True

    def load_model(self, **kwargs):
        pretrained_connector_path = kwargs.get("pretrained_connector_path", None)
        if pretrained_connector_path is not None:
            import os
            import torch

            pretrained_connector_path = os.path.join(pretrained_connector_path, "pytorch_model.bin")
            state_dict = torch.load(pretrained_connector_path, map_location="cpu")
            if any((k.startswith("connector.") for k in state_dict.keys())):
                state_dict = {k[len("connector.") :]: v for (k, v) in state_dict.items()}
            if any((k.startswith("_connector.") for k in state_dict.keys())):
                state_dict = {k[len("_connector.") :]: v for (k, v) in state_dict.items()}
            (missing, unexpected) = self.load_state_dict(state_dict, strict=False)
            if missing:
                print(f"Missing keys when loading compressor connector: {len(missing)}")
            if unexpected:
                print(f"Unexpected keys when loading compressor connector: {len(unexpected)}")
            print(f"Loading connector from {pretrained_connector_path}...")
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        if x is None:
            raise ValueError("compressor requires vision features as input.")
        self.last_metrics = {}
        gate_scale = None
        null_mask = getattr(self, "_encore_null_image_mask", None)
        if null_mask is not None:
            null_mask = torch.as_tensor(null_mask, device=x.device, dtype=torch.bool)
            if null_mask.numel() == x.size(0):
                gate_scale = (~null_mask).to(dtype=x.dtype).view(-1, 1, 1)
        instruction_embedding = getattr(self, "_encore_instruction_embedding", None)
        if instruction_embedding is not None:
            instruction_embedding = instruction_embedding.to(device=x.device, dtype=x.dtype)
        if self.embed_fusion_enabled:
            out = self.embed_extractor(
                x,
                instruction_embedding=instruction_embedding,
                key_padding_mask=None,
                gate_scale=gate_scale,
            )
        else:
            out = self.embed_extractor.out_proj(
                self.embed_extractor.out_norm(
                    self.embed_extractor.base_queries.expand(x.size(0), -1, -1).to(
                        device=x.device, dtype=x.dtype
                    )
                )
            )
        embed_metrics = getattr(self.embed_extractor, "last_metrics", {}) or {}
        self.last_metrics.update(
            {
                "encore/fusion_strength_embed": embed_metrics.get("delta_norm", 0.0),
                "encore/rel_strength_embed": embed_metrics.get("rel_strength", 0.0),
                "encore/embed_attn_norm": embed_metrics.get("attn_norm", 0.0),
            }
        )
        if "self_attn_norm" in embed_metrics:
            self.last_metrics["encore/embed_self_attn_norm"] = embed_metrics["self_attn_norm"]
        if "inject_gate_mean" in embed_metrics:
            self.last_metrics["encore/embed_inject_gate_mean"] = embed_metrics["inject_gate_mean"]
        if "inject_scale" in embed_metrics:
            self.last_metrics["encore/embed_inject_scale"] = embed_metrics["inject_scale"]
        if "lowrank_out_norm" in embed_metrics:
            self.last_metrics["encore/embed_lora_out_strength"] = embed_metrics["lowrank_out_norm"]
        if "lowrank_out_rel" in embed_metrics:
            self.last_metrics["encore/embed_lora_out_rel"] = embed_metrics["lowrank_out_rel"]
        return out

    def get_encore_metrics(self):
        return dict(self.last_metrics)
