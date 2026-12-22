from typing import Optional
import torch
import torch.nn as nn


def _resolve_num_heads(hidden_size: int, requested_heads: Optional[int], fallback: int = 8) -> int:
    candidates = []
    if requested_heads is not None:
        try:
            candidates.append(int(requested_heads))
        except (TypeError, ValueError):
            pass
    candidates.extend([int(fallback), 32, 16, 12, 8, 6, 4, 2, 1])
    for heads in candidates:
        if heads > 0 and hidden_size % heads == 0:
            return heads
    return 1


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
        num_heads: Optional[int] = None,
        num_layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        kv_input_dim: Optional[int] = None,
        res_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.hidden_size = int(hidden_size)
        resolved_heads = _resolve_num_heads(self.hidden_size, num_heads, fallback=8)
        self.query_tokens = nn.Parameter(torch.zeros(1, self.num_queries, self.hidden_size))
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        self.kv_proj = None
        if kv_input_dim is not None and int(kv_input_dim) != self.hidden_size:
            self.kv_proj = nn.Linear(int(kv_input_dim), self.hidden_size)
        self.layers = nn.ModuleList(
            [
                LightQFormerLayer(
                    hidden_size=self.hidden_size,
                    num_heads=resolved_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    res_scale=res_scale,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(
        self, key_value_tokens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if key_value_tokens.dim() != 3:
            raise ValueError(
                f"LightQFormer expects [B, N, D] key_value_tokens, got {tuple(key_value_tokens.shape)}"
            )
        if self.kv_proj is not None:
            key_value_tokens = self.kv_proj(key_value_tokens)
        key_padding_mask = None
        if attention_mask is not None:
            attn = attention_mask.to(device=key_value_tokens.device, dtype=torch.bool)
            if (attn.sum(dim=1) == 0).any():
                raise ValueError("Found sample with all-padding attention_mask in LightQFormer.")
            key_padding_mask = ~attn
        query_tokens = self.query_tokens.expand(key_value_tokens.size(0), -1, -1)
        for layer in self.layers:
            query_tokens = layer(query_tokens, key_value_tokens, key_padding_mask)
        return query_tokens
