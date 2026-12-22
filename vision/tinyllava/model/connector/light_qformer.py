from typing import Optional
import torch
import torch.nn as nn
from . import register_connector
from .base import Connector


class LightQFormerLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        res_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm_kv = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        self.res_scale = float(res_scale)

    def forward(
        self,
        query_tokens: torch.Tensor,
        key_value_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        q = self.norm1(query_tokens)
        (attn_out, _) = self.self_attn(q, q, q, need_weights=False)
        query_tokens = query_tokens + self.res_scale * attn_out
        q = self.norm2(query_tokens)
        kv = self.norm_kv(key_value_tokens)
        (cross_out, _) = self.cross_attn(
            query=q, key=kv, value=kv, key_padding_mask=key_padding_mask, need_weights=False
        )
        query_tokens = query_tokens + self.res_scale * cross_out
        x = self.norm3(query_tokens)
        query_tokens = query_tokens + self.res_scale * self.mlp(x)
        return query_tokens


class LightQFormer(nn.Module):
    def __init__(
        self,
        num_queries: int,
        hidden_size: int,
        num_heads: int,
        num_layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        kv_input_dim: Optional[int] = None,
        res_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.hidden_size = hidden_size
        self.query_tokens = nn.Parameter(torch.zeros(1, self.num_queries, hidden_size))
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        self.kv_proj = None
        if kv_input_dim is not None and kv_input_dim != hidden_size:
            self.kv_proj = nn.Linear(kv_input_dim, hidden_size)
        self.layers = nn.ModuleList(
            [
                LightQFormerLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    res_scale=res_scale,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, key_value_tokens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.kv_proj is not None:
            key_value_tokens = self.kv_proj(key_value_tokens)
        key_padding_mask = None
        if attention_mask is not None:
            attn = attention_mask.bool()
            if (attn.sum(dim=1) == 0).any():
                raise ValueError("Found sample with all-padding attention_mask.")
            key_padding_mask = ~attn
        query_tokens = self.query_tokens.expand(key_value_tokens.size(0), -1, -1)
        for layer in self.layers:
            query_tokens = layer(query_tokens, key_value_tokens, key_padding_mask)
        return query_tokens


@register_connector("light_qformer")
class LightQFormerConnector(Connector):
    def __init__(self, config):
        super().__init__()
        num_queries = getattr(config, "num_queries", None) or 64
        num_heads = getattr(getattr(config, "text_config", None), "num_attention_heads", None)
        num_layers = int(getattr(config, "num_resampler_layers", 2) or 2)
        if num_heads is None:
            num_heads = 8
        self._connector = LightQFormer(
            num_queries=num_queries,
            hidden_size=config.hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            mlp_ratio=4.0,
            dropout=0.1,
            kv_input_dim=getattr(config, "vision_hidden_size", None),
            res_scale=0.5,
        )
