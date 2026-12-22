"""Encore modules: compression, fusion, and Q-Former baselines."""

from contextlib import nullcontext
import copy
import math
from typing import List, Optional, Tuple, Sequence, Dict
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel, GenerationMixin, EsmModel, LlamaForCausalLM
from torch.utils.checkpoint import checkpoint
from .configuration_esm2llama_instruct import Esm2LlamaInstructConfig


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


def _bool_default_true(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "off")
    return bool(value)


class EncoreFusion_NoAdapter(nn.Module):
    """
    Fusion module that projects ESM tokens internally (no external adapter).
    """

    def __init__(
        self,
        llama_hidden_size: int,
        esm_hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        gamma_init: float = 0.0001,
        dropout: float = 0.1,
        use_self_attn: bool = True,
    ) -> None:
        super().__init__()
        self.use_self_attn = use_self_attn
        self.hidden_size = llama_hidden_size
        if esm_hidden_size != llama_hidden_size:
            self.esm_proj = nn.Linear(esm_hidden_size, llama_hidden_size)
        else:
            self.esm_proj = nn.Identity()
        if self.use_self_attn:
            self.norm_sa = nn.LayerNorm(llama_hidden_size)
            self.self_attn = nn.MultiheadAttention(
                embed_dim=llama_hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
            )
        self.norm_ca = nn.LayerNorm(llama_hidden_size)
        self.norm_kv = nn.LayerNorm(llama_hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=llama_hidden_size, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_mlp = nn.LayerNorm(llama_hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(llama_hidden_size, int(llama_hidden_size * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(llama_hidden_size * mlp_ratio), llama_hidden_size),
            nn.Dropout(dropout),
        )
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(
        self,
        query_tokens: torch.Tensor,
        key_value_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kv_projected = self.esm_proj(key_value_tokens)
        z_in = query_tokens
        x = z_in
        if self.use_self_attn:
            residual = x
            x = self.norm_sa(x)
            (attn_out, _) = self.self_attn(query=x, key=x, value=x, need_weights=False)
            x = residual + attn_out
        residual = x
        x_norm = self.norm_ca(x)
        kv_norm = self.norm_kv(kv_projected)
        (attn_out, _) = self.cross_attn(
            query=x_norm,
            key=kv_norm,
            value=kv_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = residual + attn_out
        residual = x
        x_norm = self.norm_mlp(x)
        mlp_out = self.mlp(x_norm)
        injection_signal = x + mlp_out
        delta = injection_signal - z_in
        fused = z_in + self.gamma * delta
        return (fused, delta)


class LatentProtein_Exit(PreTrainedModel, GenerationMixin):
    """Esm + Encore fusion with global tokens and partial forward support."""

    config_class = Esm2LlamaInstructConfig
    _no_split_modules = ["EsmEncoderLayer", "LlamaDecoderLayer"]

    def __init__(
        self,
        config: Optional[Esm2LlamaInstructConfig] = None,
        esm_encoder: Optional[nn.Module] = None,
        llama_decoder: Optional[nn.Module] = None,
        fusion: Optional[EncoreFusion_NoAdapter] = None,
        fusion_layer: int = 0,
        enable_fusion: bool = True,
        num_protein_tokens: int = 0,
        global_token_init_std: float = 0.02,
        **kwargs,
    ) -> None:
        if config is None:
            if esm_encoder is None or llama_decoder is None:
                raise ValueError("Must provide config or all components")
            config = Esm2LlamaInstructConfig(
                esm_config=esm_encoder.config,
                adapter_config=None,
                llama_config=llama_decoder.config,
                **kwargs,
            )
        super().__init__(config)
        self.esm_encoder = esm_encoder or nn.Identity()
        self.llama_decoder = llama_decoder or nn.Identity()
        self.fusion = fusion
        self.fusion_layer = int(fusion_layer)
        self.enable_fusion = enable_fusion
        self.num_protein_tokens = int(num_protein_tokens)
        if self.num_protein_tokens <= 0:
            raise ValueError("num_protein_tokens must be > 0 for global tokens")
        self.global_tokens = nn.Parameter(
            torch.randn(1, self.num_protein_tokens, self.llama_decoder.config.hidden_size)
            * float(global_token_init_std)
        )
        self._fusion_state: Optional[dict] = None
        self._fusion_metrics: dict = {}
        self._fusion_hook_handle = None
        self._register_fusion_hook()

    def get_input_embeddings(self):
        return self.llama_decoder.get_input_embeddings()

    def set_input_embeddings(self, new_embeddings):
        return self.llama_decoder.set_input_embeddings(new_embeddings)

    def get_output_embeddings(self):
        return self.llama_decoder.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        return self.llama_decoder.set_output_embeddings(new_embeddings)

    def get_decoder(self):
        return self.llama_decoder

    def set_decoder(self, decoder):
        self.llama_decoder = decoder

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            return {
                "input_ids": input_ids[:, -1:],
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "position_ids": kwargs.get("position_ids", None),
                "attention_mask": attention_mask,
            }
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "position_ids": kwargs.get("position_ids", None),
            "attention_mask": attention_mask,
            "protein_input_ids": kwargs.get("protein_input_ids"),
            "protein_attention_mask": kwargs.get("protein_attention_mask"),
            "aa_input_ids": kwargs.get("aa_input_ids"),
            "aa_attention_mask": kwargs.get("aa_attention_mask"),
            "esm_layer": kwargs.get("esm_layer", -1),
        }

    def set_fusion_cache(
        self, esm_hidden_states: torch.Tensor, esm_attention_mask: torch.Tensor, num_tokens: int
    ):
        self._fusion_cache = {
            "esm_hidden_states": esm_hidden_states,
            "esm_attention_mask": esm_attention_mask,
            "num_tokens": num_tokens,
        }

    def clear_fusion_cache(self):
        self._fusion_cache = None

    def _register_fusion_hook(self) -> None:
        if not hasattr(self.llama_decoder, "model"):
            return
        layers = getattr(self.llama_decoder.model, "layers", None)
        if layers is None:
            return
        if self.fusion_layer < 0 or self.fusion_layer >= len(layers):
            raise ValueError(f"fusion_layer out of range: {self.fusion_layer}")
        if self._fusion_hook_handle is not None:
            self._fusion_hook_handle.remove()
        self._fusion_hook_handle = layers[self.fusion_layer].register_forward_hook(
            self._fusion_hook
        )

    def _fusion_hook(self, module, inputs, output):
        if not self.enable_fusion or self.fusion is None:
            return output
        hidden_states = output[0] if isinstance(output, tuple) else output
        state = self._fusion_state
        if state is None:
            state = getattr(self, "_fusion_cache", None)
        if state is None:
            return output
        esm_hidden_states = state.get("esm_hidden_states")
        esm_attention_mask = state.get("esm_attention_mask")
        placeholder_mask = state.get("placeholder_mask")
        (bsz, seq_len, hidden_dim) = hidden_states.size()
        num_tokens = int(state.get("num_tokens", 0))
        if placeholder_mask is None:
            if seq_len != num_tokens:
                return output
            z_in = hidden_states.view(bsz, num_tokens, hidden_dim)
            placeholder_mask = torch.ones(
                (bsz, num_tokens), dtype=torch.bool, device=hidden_states.device
            )
        else:
            counts = placeholder_mask.sum(dim=1)
            if not torch.all(counts == num_tokens):
                return output
            z_in = hidden_states[placeholder_mask].view(bsz, num_tokens, hidden_dim)
        key_padding_mask = None
        if esm_attention_mask is not None:
            key_padding_mask = ~esm_attention_mask.bool()
        (z_out, delta) = self.fusion(z_in, esm_hidden_states, key_padding_mask=key_padding_mask)
        updated = hidden_states.clone()
        if placeholder_mask.shape == updated.shape[:2]:
            updated[placeholder_mask] = z_out.reshape(-1, hidden_dim)
        else:
            updated = z_out
        z_in_norm = z_in.float().norm(dim=-1).mean()
        delta_scaled = (delta * self.fusion.gamma).float()
        delta_norm = delta_scaled.norm(dim=-1).mean()
        rel_strength = delta_norm / (z_in_norm + 1e-06)
        gamma_tensor = self.fusion.gamma.detach().float()
        self._fusion_metrics = {
            "gamma": gamma_tensor.mean().item(),
            "gamma_mean": gamma_tensor.mean().item(),
            "gamma_max": gamma_tensor.max().item(),
            "gamma_min": gamma_tensor.min().item(),
            "gamma_std": gamma_tensor.std().item(),
            "z_in_norm": z_in_norm.detach().float().item(),
            "delta_norm": delta_norm.detach().float().item(),
            "rel_strength": rel_strength.detach().float().item(),
        }
        if isinstance(output, tuple):
            return (updated,) + output[1:]
        return updated

    def get_fusion_metrics(self) -> dict:
        return dict(self._fusion_metrics)

    def compute_global_tokens(self, batch_size: int) -> torch.Tensor:
        return self.global_tokens.expand(batch_size, -1, -1)

    def compute_compressed_tokens(
        self, aa_input_ids: torch.Tensor, aa_attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = aa_input_ids.size(0)
        return self.compute_global_tokens(batch_size)

    def compute_esm_tokens(
        self,
        protein_input_ids: torch.Tensor,
        protein_attention_mask: torch.Tensor,
        esm_layer: int = -1,
        train_esm: Optional[bool] = None,
    ) -> torch.Tensor:
        output_hidden_states = True if esm_layer >= 0 else False
        if train_esm is None:
            train_esm = bool(getattr(self, "train_esm", False))
        grad_ctx = nullcontext() if train_esm else torch.no_grad()
        with grad_ctx:
            encoder_output = self.esm_encoder(
                input_ids=protein_input_ids,
                attention_mask=protein_attention_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=output_hidden_states,
                return_dict=False,
            )
        if esm_layer >= 0:
            hidden_states = encoder_output[1]
            encoder_hidden_states = hidden_states[esm_layer]
        else:
            encoder_hidden_states = encoder_output[0]
        return encoder_hidden_states

    def forward_features_partial(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        target_layer_idx: int = -1,
        use_cache: bool = False,
    ):
        llama_model = self.llama_decoder.model
        if inputs_embeds is None:
            inputs_embeds = llama_model.embed_tokens(input_ids)
        if input_ids is not None and getattr(self, "_fusion_cache", None) is not None:
            placeholder_id = int(getattr(self.config, "placeholder_id"))
            self._fusion_cache["placeholder_mask"] = input_ids == placeholder_id
        (batch_size, seq_length, _) = inputs_embeds.shape
        device = inputs_embeds.device
        past_key_values_length = 0
        if position_ids is None:
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        cache_position = torch.arange(
            past_key_values_length, past_key_values_length + seq_length, device=device
        )
        if hasattr(llama_model, "_update_causal_mask"):
            try:
                causal_mask = llama_model._update_causal_mask(
                    attention_mask, inputs_embeds, cache_position, None, False
                )
            except TypeError:
                try:
                    causal_mask = llama_model._update_causal_mask(
                        attention_mask, inputs_embeds, None, False
                    )
                except TypeError:
                    causal_mask = llama_model._prepare_decoder_attention_mask(
                        attention_mask, (batch_size, seq_length), inputs_embeds, 0
                    )
        else:
            from transformers.models.llama.modeling_llama import _prepare_4d_causal_attention_mask

            causal_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )
        total_layers = len(llama_model.layers)
        if target_layer_idx < 0:
            target_layer_idx = total_layers + target_layer_idx
        target_layer_idx = min(target_layer_idx, total_layers - 1)
        hidden_states = inputs_embeds
        gc_enabled = getattr(self.llama_decoder, "is_gradient_checkpointing", None)
        if gc_enabled is None:
            gc_enabled = getattr(self.llama_decoder, "gradient_checkpointing", None)
        if gc_enabled is None:
            gc_enabled = getattr(self.llama_decoder.config, "gradient_checkpointing", False)
        use_checkpointing = bool(gc_enabled) and self.training
        for idx, decoder_layer in enumerate(llama_model.layers):
            if idx > target_layer_idx:
                break
            if use_checkpointing:
                hidden_states = checkpoint(
                    decoder_layer,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    None,
                    None,
                    use_cache,
                    False,
                    False,
                )[0]
            else:
                hidden_states = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=use_cache,
                )[0]
        hidden_states = llama_model.norm(hidden_states)
        return hidden_states

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        protein_input_ids: Optional[torch.Tensor] = None,
        protein_attention_mask: Optional[torch.Tensor] = None,
        aa_input_ids: Optional[torch.Tensor] = None,
        aa_attention_mask: Optional[torch.Tensor] = None,
        esm_layer: int = -1,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        if past_key_values is not None:
            return self.llama_decoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        if input_ids is None or protein_input_ids is None or aa_input_ids is None:
            raise ValueError("input_ids, protein_input_ids, and aa_input_ids are required")
        esm_tokens = self.compute_esm_tokens(
            protein_input_ids=protein_input_ids,
            protein_attention_mask=protein_attention_mask,
            esm_layer=esm_layer,
        )
        global_tokens = self.compute_compressed_tokens(aa_input_ids, aa_attention_mask)
        embed_tokens = self.llama_decoder.get_input_embeddings()
        inputs_embeds = embed_tokens(input_ids)
        (inputs_embeds, placeholder_mask) = replace_placeholder_embeddings(
            input_ids, inputs_embeds, self.config.placeholder_id, global_tokens
        )
        if self.enable_fusion and self.fusion is not None:
            self._fusion_state = {
                "placeholder_mask": placeholder_mask,
                "esm_hidden_states": esm_tokens,
                "esm_attention_mask": protein_attention_mask,
                "num_tokens": global_tokens.size(1),
            }
        else:
            self._fusion_metrics = {
                "gamma": 0.0,
                "gamma_mean": 0.0,
                "gamma_max": 0.0,
                "gamma_min": 0.0,
                "gamma_std": 0.0,
                "z_in_norm": 0.0,
                "delta_norm": 0.0,
                "rel_strength": 0.0,
            }
        outputs = self.llama_decoder(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        self._fusion_state = None
        return outputs


class PoolingProtein_Exit(LatentProtein_Exit):
    """multi-layer fusion injection with per-layer fusion modules."""

    def __init__(
        self,
        *args,
        fusion_layers: Optional[Sequence[int]] = None,
        share_fusion_across_layers: bool = False,
        **kwargs,
    ) -> None:
        self._fusion_hook_handles: List = []
        self._fusion_metrics_by_layer: Dict[int, dict] = {}
        super().__init__(*args, **kwargs)
        base_fusion = self.fusion
        if self._fusion_hook_handle is not None:
            self._fusion_hook_handle.remove()
            self._fusion_hook_handle = None
        if base_fusion is None:
            self.fusion_layers = []
            self.config.fusion_layers = []
            self.share_fusion_across_layers = bool(share_fusion_across_layers)
            self.config.share_fusion_across_layers = self.share_fusion_across_layers
            self.fusion_layer = -1
            self._update_fusion_metrics_summary()
            if self.enable_fusion:
                raise ValueError(
                    "fusion module is required when enable_fusion=true for pooling/extractor/recovery."
                )
            return
        if not fusion_layers:
            config_layers = getattr(self.config, "fusion_layers", None)
            if config_layers:
                fusion_layers = list(config_layers)
            else:
                fusion_layers = [int(getattr(self, "fusion_layer", 0))]
        self.fusion_layers = self._normalize_fusion_layers(fusion_layers)
        if not self.fusion_layers:
            raise ValueError("fusion_layers must contain at least one valid layer index.")
        self.config.fusion_layers = list(self.fusion_layers)
        self.share_fusion_across_layers = bool(share_fusion_across_layers)
        self.config.share_fusion_across_layers = self.share_fusion_across_layers
        if self.share_fusion_across_layers:
            self.fusion = base_fusion
        else:
            if isinstance(base_fusion, nn.ModuleList):
                fusion_modules = base_fusion
            else:
                fusion_modules = nn.ModuleList(
                    [base_fusion]
                    + [copy.deepcopy(base_fusion) for _ in range(1, len(self.fusion_layers))]
                )
            if len(fusion_modules) != len(self.fusion_layers):
                raise ValueError(
                    f"fusion_modules ({len(fusion_modules)}) does not match fusion_layers ({len(self.fusion_layers)})."
                )
            self.fusion = fusion_modules
        self.fusion_layer = int(min(self.fusion_layers))
        self._register_fusion_hooks()

    def _normalize_fusion_layers(self, layers: Sequence[int]) -> List[int]:
        if not hasattr(self.llama_decoder, "model"):
            return []
        model_layers = getattr(self.llama_decoder.model, "layers", None)
        if model_layers is None:
            return []
        total_layers = len(model_layers)
        normalized: List[int] = []
        for layer in layers:
            idx = int(layer)
            if idx < 0:
                idx = total_layers + idx
            if idx < 0 or idx >= total_layers:
                raise ValueError(f"fusion_layer out of range: {layer}")
            normalized.append(idx)
        seen = set()
        unique = []
        for idx in normalized:
            if idx in seen:
                continue
            seen.add(idx)
            unique.append(idx)
        return unique

    def _register_fusion_hooks(self) -> None:
        if not hasattr(self.llama_decoder, "model"):
            return
        layers = getattr(self.llama_decoder.model, "layers", None)
        if layers is None:
            return
        for handle in self._fusion_hook_handles:
            handle.remove()
        self._fusion_hook_handles = []
        for fusion_idx, layer_idx in enumerate(self.fusion_layers):
            if layer_idx < 0 or layer_idx >= len(layers):
                raise ValueError(f"fusion_layer out of range: {layer_idx}")
            handle = layers[layer_idx].register_forward_hook(
                self._make_fusion_hook(fusion_idx, layer_idx)
            )
            self._fusion_hook_handles.append(handle)

    def _make_fusion_hook(self, fusion_idx: int, layer_idx: int):

        def hook(module, inputs, output):
            return self._fusion_hook_multi(module, inputs, output, fusion_idx, layer_idx)

        return hook

    def _fusion_hook_multi(self, module, inputs, output, fusion_idx: int, layer_idx: int):
        if not self.enable_fusion or self.fusion is None:
            return output
        hidden_states = output[0] if isinstance(output, tuple) else output
        state = self._fusion_state
        if state is None:
            state = getattr(self, "_fusion_cache", None)
        if state is None:
            return output
        esm_hidden_states = state.get("esm_hidden_states")
        esm_attention_mask = state.get("esm_attention_mask")
        placeholder_mask = state.get("placeholder_mask")
        (bsz, seq_len, hidden_dim) = hidden_states.size()
        num_tokens = int(state.get("num_tokens", 0))
        if placeholder_mask is None:
            if seq_len != num_tokens:
                return output
            z_in = hidden_states.view(bsz, num_tokens, hidden_dim)
            placeholder_mask = torch.ones(
                (bsz, num_tokens), dtype=torch.bool, device=hidden_states.device
            )
        else:
            counts = placeholder_mask.sum(dim=1)
            if not torch.all(counts == num_tokens):
                return output
            z_in = hidden_states[placeholder_mask].view(bsz, num_tokens, hidden_dim)
        key_padding_mask = None
        if esm_attention_mask is not None:
            key_padding_mask = ~esm_attention_mask.bool()
        fusion_module = self.fusion
        if isinstance(self.fusion, nn.ModuleList):
            fusion_module = self.fusion[fusion_idx]
        (z_out, delta) = fusion_module(z_in, esm_hidden_states, key_padding_mask=key_padding_mask)
        updated = hidden_states.clone()
        if placeholder_mask.shape == updated.shape[:2]:
            updated[placeholder_mask] = z_out.reshape(-1, hidden_dim)
        else:
            updated = z_out
        delta_scaled = (z_out - z_in).float()
        z_in_norm = z_in.float().norm(dim=-1).mean()
        delta_norm = delta_scaled.norm(dim=-1).mean()
        rel_strength = delta_norm / (z_in_norm + 1e-06)
        gamma_tensor = getattr(fusion_module, "gamma", None)
        if gamma_tensor is not None:
            gamma_tensor = gamma_tensor.detach().float()
            gamma_mean = gamma_tensor.mean().item()
            gamma_max = gamma_tensor.max().item()
            gamma_min = gamma_tensor.min().item()
            gamma_std = gamma_tensor.std().item()
        else:
            gamma_mean = gamma_max = gamma_min = gamma_std = 0.0
        self._fusion_metrics_by_layer[layer_idx] = {
            "gamma": gamma_mean,
            "gamma_mean": gamma_mean,
            "gamma_max": gamma_max,
            "gamma_min": gamma_min,
            "gamma_std": gamma_std,
            "z_in_norm": z_in_norm.detach().float().item(),
            "delta_norm": delta_norm.detach().float().item(),
            "rel_strength": rel_strength.detach().float().item(),
        }
        self._update_fusion_metrics_summary()
        if isinstance(output, tuple):
            return (updated,) + output[1:]
        return updated

    def _update_fusion_metrics_summary(self) -> None:
        if not self._fusion_metrics_by_layer:
            self._fusion_metrics = {
                "gamma": 0.0,
                "gamma_mean": 0.0,
                "gamma_max": 0.0,
                "gamma_min": 0.0,
                "gamma_std": 0.0,
                "z_in_norm": 0.0,
                "delta_norm": 0.0,
                "rel_strength": 0.0,
                "gamma_by_layer": {},
            }
            return
        gamma_means = []
        gamma_maxs = []
        gamma_mins = []
        gamma_stds = []
        z_in_vals = []
        delta_vals = []
        rel_vals = []
        gamma_by_layer: Dict[int, float] = {}
        for layer_idx, metrics in self._fusion_metrics_by_layer.items():
            gamma_means.append(metrics.get("gamma_mean", 0.0))
            gamma_maxs.append(metrics.get("gamma_max", 0.0))
            gamma_mins.append(metrics.get("gamma_min", 0.0))
            gamma_stds.append(metrics.get("gamma_std", 0.0))
            z_in_vals.append(metrics.get("z_in_norm", 0.0))
            delta_vals.append(metrics.get("delta_norm", 0.0))
            rel_vals.append(metrics.get("rel_strength", 0.0))
            gamma_by_layer[layer_idx] = metrics.get("gamma_mean", 0.0)

        def _avg(values: List[float]) -> float:
            return float(sum(values) / max(len(values), 1))

        self._fusion_metrics = {
            "gamma": _avg(gamma_means),
            "gamma_mean": _avg(gamma_means),
            "gamma_max": max(gamma_maxs) if gamma_maxs else 0.0,
            "gamma_min": min(gamma_mins) if gamma_mins else 0.0,
            "gamma_std": _avg(gamma_stds),
            "z_in_norm": _avg(z_in_vals),
            "delta_norm": _avg(delta_vals),
            "rel_strength": _avg(rel_vals),
            "gamma_by_layer": gamma_by_layer,
        }

    def get_fusion_metrics(self) -> dict:
        return dict(self._fusion_metrics)

    def set_fusion_cache(
        self, esm_hidden_states: torch.Tensor, esm_attention_mask: torch.Tensor, num_tokens: int
    ):
        self._fusion_metrics_by_layer = {}
        self._update_fusion_metrics_summary()
        super().set_fusion_cache(
            esm_hidden_states=esm_hidden_states,
            esm_attention_mask=esm_attention_mask,
            num_tokens=num_tokens,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        protein_input_ids: Optional[torch.Tensor] = None,
        protein_attention_mask: Optional[torch.Tensor] = None,
        aa_input_ids: Optional[torch.Tensor] = None,
        aa_attention_mask: Optional[torch.Tensor] = None,
        esm_layer: int = -1,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        self._fusion_metrics_by_layer = {}
        self._update_fusion_metrics_summary()
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            labels=labels,
            protein_input_ids=protein_input_ids,
            protein_attention_mask=protein_attention_mask,
            aa_input_ids=aa_input_ids,
            aa_attention_mask=aa_attention_mask,
            esm_layer=esm_layer,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )


class ExtractorEmbedExtractor(nn.Module):
    """Query extractor with instruction-conditioned injection (TinyLLaVA extractor style)."""

    def __init__(
        self,
        kv_hidden_size: int,
        llama_hidden_size: int,
        text_hidden_size: int,
        num_queries: int,
        num_heads: int,
        inject_type: str = "gated",
        dropout: float = 0.1,
        use_query_self_attn: bool = False,
        use_ffn: bool = True,
        ffn_ratio: float = 4.0,
        gate_init: float = -4.0,
        gate_channelwise: bool = True,
        low_rank: int = 32,
        query_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        if self.num_queries <= 0:
            raise ValueError("num_queries must be > 0 for ExtractorEmbedExtractor.")
        self.inject_type = str(inject_type).lower()
        if self.inject_type in ("lowrank", "lora"):
            self.inject_type = "low_rank"
        self.use_query_self_attn = bool(use_query_self_attn)
        self.use_ffn = bool(use_ffn)
        self.low_rank = max(int(low_rank), 1)
        self.base_queries = nn.Parameter(
            torch.randn(1, self.num_queries, kv_hidden_size) * float(query_init_std)
        )
        self.norm_q = nn.LayerNorm(kv_hidden_size)
        self.norm_kv = nn.LayerNorm(kv_hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=kv_hidden_size,
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.norm_self_q = nn.LayerNorm(kv_hidden_size)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=kv_hidden_size,
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        if not self.use_query_self_attn:
            self.norm_self_q.requires_grad_(False)
            self.self_attn.requires_grad_(False)
        if self.inject_type == "gated":
            self.instruction_proj = nn.Sequential(
                nn.LayerNorm(text_hidden_size),
                nn.Linear(text_hidden_size, kv_hidden_size),
                nn.GELU(),
                nn.Linear(kv_hidden_size, kv_hidden_size),
            )
            gate_shape = (1, 1, kv_hidden_size) if bool(gate_channelwise) else (1, 1, 1)
            self.gate_logit = nn.Parameter(torch.full(gate_shape, float(gate_init)))
        elif self.inject_type == "film":
            hidden = max(kv_hidden_size, text_hidden_size)
            self.film_gamma = nn.Sequential(
                nn.LayerNorm(text_hidden_size),
                nn.Linear(text_hidden_size, hidden),
                nn.GELU(),
                nn.Linear(hidden, kv_hidden_size),
            )
            self.film_beta = nn.Sequential(
                nn.LayerNorm(text_hidden_size),
                nn.Linear(text_hidden_size, hidden),
                nn.GELU(),
                nn.Linear(hidden, kv_hidden_size),
            )
        elif self.inject_type == "low_rank":
            self.low_rank_A = nn.Parameter(torch.randn(text_hidden_size, self.low_rank) * 0.02)
            self.low_rank_B = nn.Parameter(torch.randn(self.low_rank, kv_hidden_size) * 0.02)
            self.low_rank_scale = nn.Parameter(torch.tensor(1.0))
        else:
            raise ValueError(
                f"Unsupported extractor inject type: {self.inject_type}. Expected one of gated|film|low_rank."
            )
        if self.use_ffn:
            self.norm_ffn = nn.LayerNorm(kv_hidden_size)
            self.ffn = nn.Sequential(
                nn.Linear(kv_hidden_size, int(kv_hidden_size * float(ffn_ratio))),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(kv_hidden_size * float(ffn_ratio)), kv_hidden_size),
                nn.Dropout(float(dropout)),
            )
        self.out_norm = nn.LayerNorm(kv_hidden_size)
        self.out_proj = nn.Linear(kv_hidden_size, llama_hidden_size)
        self.last_metrics: Dict[str, float] = {}

    def _build_instruction_delta(
        self, instruction_embedding: Optional[torch.Tensor], batch_size: int, device, dtype
    ):
        if instruction_embedding is None:
            return (None, None)
        e = instruction_embedding.to(device=device, dtype=dtype)
        if e.dim() != 2:
            raise ValueError(
                f"extractor expects instruction embedding with shape [B, D], got {tuple(e.shape)}"
            )
        if e.size(0) != batch_size:
            raise ValueError(
                f"extractor instruction embedding batch mismatch: got {e.size(0)}, expected {batch_size}"
            )
        if self.inject_type == "gated":
            delta = self.instruction_proj(e).unsqueeze(1)
            gate = torch.sigmoid(self.gate_logit.to(device=device, dtype=dtype))
            return ((gate * delta).to(dtype=dtype), gate)
        if self.inject_type == "film":
            gamma = (1.0 + 0.1 * torch.tanh(self.film_gamma(e))).to(dtype=dtype)
            beta = self.film_beta(e).to(dtype=dtype)
            return ((gamma.unsqueeze(1), beta.unsqueeze(1)), None)
        coeff = e @ self.low_rank_A.to(device=device, dtype=dtype)
        delta = coeff @ self.low_rank_B.to(device=device, dtype=dtype)
        scale = self.low_rank_scale.to(device=device, dtype=dtype) / math.sqrt(float(self.low_rank))
        return ((scale * delta.unsqueeze(1)).to(dtype=dtype), scale.to(dtype=dtype))

    def _base_query_tokens(self, batch_size: int, device, dtype) -> torch.Tensor:
        queries = self.base_queries.expand(batch_size, -1, -1).to(device=device, dtype=dtype)
        return self.out_proj(self.out_norm(queries))

    def forward(
        self,
        key_value_tokens: torch.Tensor,
        instruction_embedding: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        gate_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = key_value_tokens.size(0)
        queries = self.base_queries.expand(batch_size, -1, -1).to(
            device=key_value_tokens.device, dtype=key_value_tokens.dtype
        )
        queries_base = queries
        (instr_obj, aux) = self._build_instruction_delta(
            instruction_embedding,
            batch_size=batch_size,
            device=key_value_tokens.device,
            dtype=key_value_tokens.dtype,
        )
        if self.inject_type == "film":
            if instr_obj is not None:
                (gamma, beta) = instr_obj
                queries = gamma * queries + beta
        elif instr_obj is not None:
            queries = queries + instr_obj
        queries = queries.to(dtype=key_value_tokens.dtype)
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
        kv_norm = self.norm_kv(key_value_tokens)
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
            self.last_metrics = metrics
        return out


class ExtractorProtein_Exit(PoolingProtein_Exit):
    """extractor: instruction-conditioned embed extractor + optional multi-layer fusion."""

    def __init__(
        self,
        *args,
        extractor_embed_fusion: Optional[bool] = None,
        encore_embed_fusion: Optional[bool] = None,
        encore_use_self_attn: Optional[bool] = None,
        extractor_query_inject_type: Optional[str] = None,
        compressor_query_inject_type: Optional[str] = None,
        extractor_embed_use_ffn: Optional[bool] = None,
        compressor_embed_use_ffn: Optional[bool] = None,
        extractor_embed_ffn_ratio: Optional[float] = None,
        compressor_embed_ffn_ratio: Optional[float] = None,
        extractor_embed_num_heads: Optional[int] = None,
        compressor_embed_num_heads: Optional[int] = None,
        extractor_gate_init: Optional[float] = None,
        compressor_gate_init: Optional[float] = None,
        extractor_gate_channelwise: Optional[bool] = None,
        compressor_gate_channelwise: Optional[bool] = None,
        extractor_low_rank: Optional[int] = None,
        compressor_low_rank: Optional[int] = None,
        encore_dropout: Optional[float] = None,
        extractor_query_init_std: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if hasattr(self, "global_tokens"):
            self.global_tokens.requires_grad_(False)

        def _resolve_cfg_value(name: str, explicit, default):
            if explicit is not None:
                return explicit
            return getattr(self.config, name, default)

        def _resolve_cfg_alias(
            primary_name: str, primary_explicit, alias_name: Optional[str], alias_explicit, default
        ):
            if primary_explicit is not None:
                return primary_explicit
            if alias_explicit is not None:
                return alias_explicit
            value = getattr(self.config, primary_name, None)
            if value is not None:
                return value
            if alias_name is not None:
                alias_val = getattr(self.config, alias_name, None)
                if alias_val is not None:
                    return alias_val
            return default

        def _as_bool(value, default: bool) -> bool:
            if value is None:
                return bool(default)
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "y", "on")
            return bool(value)

        extractor_embed_fusion = _as_bool(
            _resolve_cfg_alias(
                "extractor_embed_fusion",
                extractor_embed_fusion,
                "encore_embed_fusion",
                encore_embed_fusion,
                True,
            ),
            True,
        )
        use_query_self_attn = _as_bool(
            _resolve_cfg_alias("encore_use_self_attn", encore_use_self_attn, None, None, False),
            False,
        )
        inject_type = str(
            _resolve_cfg_alias(
                "extractor_query_inject_type",
                extractor_query_inject_type,
                "compressor_query_inject_type",
                compressor_query_inject_type,
                "gated",
            )
            or "gated"
        ).lower()
        if inject_type in ("lowrank", "lora"):
            inject_type = "low_rank"
        embed_use_ffn = _as_bool(
            _resolve_cfg_alias(
                "extractor_embed_use_ffn",
                extractor_embed_use_ffn,
                "compressor_embed_use_ffn",
                compressor_embed_use_ffn,
                True,
            ),
            True,
        )
        embed_ffn_ratio = float(
            _resolve_cfg_alias(
                "extractor_embed_ffn_ratio",
                extractor_embed_ffn_ratio,
                "compressor_embed_ffn_ratio",
                compressor_embed_ffn_ratio,
                4.0,
            )
        )
        gate_init = float(
            _resolve_cfg_alias(
                "extractor_gate_init",
                extractor_gate_init,
                "compressor_gate_init",
                compressor_gate_init,
                -4.0,
            )
        )
        gate_channelwise = _as_bool(
            _resolve_cfg_alias(
                "extractor_gate_channelwise",
                extractor_gate_channelwise,
                "compressor_gate_channelwise",
                compressor_gate_channelwise,
                True,
            ),
            True,
        )
        low_rank = int(
            _resolve_cfg_alias(
                "extractor_low_rank",
                extractor_low_rank,
                "compressor_low_rank",
                compressor_low_rank,
                32,
            )
        )
        dropout = float(_resolve_cfg_value("encore_dropout", encore_dropout, 0.1))
        query_init_std = float(
            _resolve_cfg_value("extractor_query_init_std", extractor_query_init_std, 0.02)
        )
        esm_hidden_size = int(self.esm_encoder.config.hidden_size)
        llama_hidden_size = int(self.llama_decoder.config.hidden_size)
        llama_heads = int(getattr(self.llama_decoder.config, "num_attention_heads", 8))
        embed_num_heads = _resolve_num_heads(
            esm_hidden_size,
            _resolve_cfg_alias(
                "extractor_embed_num_heads",
                extractor_embed_num_heads,
                "compressor_embed_num_heads",
                compressor_embed_num_heads,
                None,
            ),
            fallback=llama_heads,
        )
        self.extractor_embed_fusion = bool(extractor_embed_fusion)
        self.embed_extractor = ExtractorEmbedExtractor(
            kv_hidden_size=esm_hidden_size,
            llama_hidden_size=llama_hidden_size,
            text_hidden_size=llama_hidden_size,
            num_queries=int(self.num_protein_tokens),
            num_heads=embed_num_heads,
            inject_type=inject_type,
            dropout=dropout,
            use_query_self_attn=use_query_self_attn,
            use_ffn=embed_use_ffn,
            ffn_ratio=embed_ffn_ratio,
            gate_init=gate_init,
            gate_channelwise=gate_channelwise,
            low_rank=low_rank,
            query_init_std=query_init_std,
        )
        embed_dtype = self.llama_decoder.get_input_embeddings().weight.dtype
        self.embed_extractor.to(dtype=embed_dtype)
        self._encore_instruction_embedding: Optional[torch.Tensor] = None
        self._extractor_esm_tokens: Optional[torch.Tensor] = None
        self._extractor_esm_attention_mask: Optional[torch.Tensor] = None
        self._extractor_embed_metrics: Dict[str, float] = {}
        self.config.encore_version = "extractor_exit"
        self.config.extractor_embed_fusion = self.extractor_embed_fusion
        self.config.extractor_query_inject_type = inject_type
        self.config.extractor_embed_use_ffn = bool(embed_use_ffn)
        self.config.extractor_embed_ffn_ratio = float(embed_ffn_ratio)
        self.config.extractor_embed_num_heads = int(embed_num_heads)
        self.config.extractor_gate_init = float(gate_init)
        self.config.extractor_gate_channelwise = bool(gate_channelwise)
        self.config.extractor_low_rank = int(low_rank)
        self.config.extractor_query_init_std = float(query_init_std)
        self.config.encore_dropout = float(dropout)
        self.config.encore_embed_fusion = bool(extractor_embed_fusion)
        self.config.encore_use_self_attn = bool(use_query_self_attn)
        self.config.compressor_query_inject_type = str(inject_type)
        self.config.compressor_embed_use_ffn = bool(embed_use_ffn)
        self.config.compressor_embed_ffn_ratio = float(embed_ffn_ratio)
        self.config.compressor_embed_num_heads = int(embed_num_heads)
        self.config.compressor_gate_init = float(gate_init)
        self.config.compressor_gate_channelwise = bool(gate_channelwise)
        self.config.compressor_low_rank = int(low_rank)

    def _clear_extractor_caches(self) -> None:
        self._encore_instruction_embedding = None
        self._extractor_esm_tokens = None
        self._extractor_esm_attention_mask = None

    def _compute_encore_instruction_embedding(
        self,
        input_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if input_ids is None:
            return None
        if attention_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            valid_mask = attention_mask.bool()
        placeholder_id = int(getattr(self.config, "placeholder_id"))
        text_mask = valid_mask & (input_ids != placeholder_id)
        if labels is not None and labels.shape == input_ids.shape:
            text_mask = text_mask & (labels == -100)
        embed_fn = self.llama_decoder.get_input_embeddings()
        vocab_size = int(embed_fn.weight.shape[0])
        safe_input_ids = input_ids.clone()
        safe_input_ids = torch.where(text_mask, safe_input_ids, torch.zeros_like(safe_input_ids))
        safe_input_ids = safe_input_ids.clamp_(min=0, max=vocab_size - 1)
        token_embeds = embed_fn(safe_input_ids)
        text_mask_f = text_mask.unsqueeze(-1).to(dtype=token_embeds.dtype)
        denom = text_mask_f.sum(dim=1).clamp_min(1.0)
        text_mean = (token_embeds * text_mask_f).sum(dim=1) / denom
        no_text = text_mask.sum(dim=1) == 0
        if no_text.any():
            fallback = token_embeds[:, 0, :]
            text_mean = torch.where(no_text.unsqueeze(-1), fallback, text_mean)
        return text_mean

    def compute_esm_tokens(
        self,
        protein_input_ids: torch.Tensor,
        protein_attention_mask: torch.Tensor,
        esm_layer: int = -1,
        train_esm: Optional[bool] = None,
    ) -> torch.Tensor:
        tokens = super().compute_esm_tokens(
            protein_input_ids=protein_input_ids,
            protein_attention_mask=protein_attention_mask,
            esm_layer=esm_layer,
            train_esm=train_esm,
        )
        self._extractor_esm_tokens = tokens
        self._extractor_esm_attention_mask = protein_attention_mask
        return tokens

    def set_fusion_cache(
        self, esm_hidden_states: torch.Tensor, esm_attention_mask: torch.Tensor, num_tokens: int
    ):
        self._extractor_esm_tokens = esm_hidden_states
        self._extractor_esm_attention_mask = esm_attention_mask
        super().set_fusion_cache(
            esm_hidden_states=esm_hidden_states,
            esm_attention_mask=esm_attention_mask,
            num_tokens=num_tokens,
        )

    def clear_fusion_cache(self):
        super().clear_fusion_cache()
        self._extractor_esm_tokens = None
        self._extractor_esm_attention_mask = None

    def _build_base_query_tokens(self, batch_size: int, device, dtype) -> torch.Tensor:
        return self.embed_extractor._base_query_tokens(batch_size, device, dtype)

    def compute_compressed_tokens(
        self, aa_input_ids: torch.Tensor, aa_attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if aa_input_ids is None:
            raise ValueError(
                "aa_input_ids is required for extractor compressed token construction."
            )
        batch_size = int(aa_input_ids.size(0))
        dtype = self.llama_decoder.get_input_embeddings().weight.dtype
        device = aa_input_ids.device
        if self._extractor_esm_tokens is not None:
            device = self._extractor_esm_tokens.device
        if not self.extractor_embed_fusion:
            self._extractor_embed_metrics = {}
            return self._build_base_query_tokens(batch_size, device, dtype)
        esm_tokens = self._extractor_esm_tokens
        esm_attention_mask = self._extractor_esm_attention_mask
        if esm_tokens is None or int(esm_tokens.size(0)) != batch_size:
            self._extractor_embed_metrics = {}
            return self._build_base_query_tokens(batch_size, device, dtype)
        esm_tokens = esm_tokens.to(device=device, dtype=dtype)
        key_padding_mask = None
        if esm_attention_mask is not None:
            key_padding_mask = ~esm_attention_mask.to(device=device).bool()
        instruction_embedding = self._encore_instruction_embedding
        if instruction_embedding is not None and int(instruction_embedding.size(0)) != batch_size:
            instruction_embedding = None
        if instruction_embedding is not None:
            instruction_embedding = instruction_embedding.to(device=device, dtype=dtype)
        compressed = self.embed_extractor(
            esm_tokens,
            instruction_embedding=instruction_embedding,
            key_padding_mask=key_padding_mask,
            gate_scale=None,
        )
        self._extractor_embed_metrics = dict(
            getattr(self.embed_extractor, "last_metrics", {}) or {}
        )
        return compressed

    def get_fusion_metrics(self) -> dict:
        metrics = super().get_fusion_metrics()
        embed_metrics = dict(self._extractor_embed_metrics or {})
        if not embed_metrics:
            return metrics
        metrics.update(
            {
                "embed_delta_norm": float(embed_metrics.get("delta_norm", 0.0)),
                "embed_rel_strength": float(embed_metrics.get("rel_strength", 0.0)),
                "embed_attn_norm": float(embed_metrics.get("attn_norm", 0.0)),
                "embed_self_attn_norm": float(embed_metrics.get("self_attn_norm", 0.0)),
                "embed_ffn_norm": float(embed_metrics.get("ffn_norm", 0.0)),
                "embed_inject_delta_norm": float(embed_metrics.get("inject_delta_norm", 0.0)),
                "embed_inject_delta_rel": float(embed_metrics.get("inject_delta_rel", 0.0)),
            }
        )
        if "inject_gate_mean" in embed_metrics:
            metrics["embed_inject_gate_mean"] = float(embed_metrics["inject_gate_mean"])
        if "inject_scale" in embed_metrics:
            metrics["embed_inject_scale"] = float(embed_metrics["inject_scale"])
        if "lowrank_out_norm" in embed_metrics:
            metrics["embed_lora_out_strength"] = float(embed_metrics["lowrank_out_norm"])
        if "lowrank_out_rel" in embed_metrics:
            metrics["embed_lora_out_rel"] = float(embed_metrics["lowrank_out_rel"])
        return metrics

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        protein_input_ids: Optional[torch.Tensor] = None,
        protein_attention_mask: Optional[torch.Tensor] = None,
        aa_input_ids: Optional[torch.Tensor] = None,
        aa_attention_mask: Optional[torch.Tensor] = None,
        esm_layer: int = -1,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        self._extractor_embed_metrics = {}
        if past_key_values is None:
            self._encore_instruction_embedding = self._compute_encore_instruction_embedding(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
        try:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                protein_input_ids=protein_input_ids,
                protein_attention_mask=protein_attention_mask,
                aa_input_ids=aa_input_ids,
                aa_attention_mask=aa_attention_mask,
                esm_layer=esm_layer,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        finally:
            self._clear_extractor_caches()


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
    parsed: List[int] = []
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


def _parse_recovery_gate_mode(raw_value) -> str:
    mode = str(raw_value or "scalar").strip().lower()
    if mode in ("scalar", "s", "token"):
        return "scalar"
    if mode in ("per_channel", "channel", "c", "vector"):
        return "per_channel"
    if mode in ("per_head", "head", "h"):
        return "per_head"
    return "scalar"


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


class _RecoveryRouteBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, attn_dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(hidden_size)
        self.norm_kv = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=int(num_heads),
            dropout=float(attn_dropout),
            batch_first=True,
        )

    def forward(
        self, query_tokens: torch.Tensor, key_value_tokens: torch.Tensor, return_attn: bool = False
    ):
        out_dtype = query_tokens.dtype
        compute_dtype = self.norm_q.weight.dtype
        if query_tokens.dtype != compute_dtype:
            query_tokens = query_tokens.to(dtype=compute_dtype)
        if key_value_tokens.dtype != compute_dtype:
            key_value_tokens = key_value_tokens.to(dtype=compute_dtype)
        q = self.norm_q(query_tokens)
        kv = self.norm_kv(key_value_tokens)
        (z, attn) = self.cross_attn(
            q, kv, kv, need_weights=bool(return_attn), average_attn_weights=True
        )
        if z.dtype != out_dtype:
            z = z.to(dtype=out_dtype)
        if return_attn:
            return (z, attn)
        return z


class RecoveryProtein_Exit(ExtractorProtein_Exit):
    """
    recovery = extractor embed extractor + per-layer Vis-Route hooks.
    Route supports gate granularity: scalar / per_channel / per_head.
    """

    def __init__(
        self,
        *args,
        recovery_route_layers: Optional[str] = None,
        recovery_gate_init: Optional[float] = None,
        recovery_num_heads: Optional[int] = None,
        recovery_attn_dropout: Optional[float] = None,
        recovery_inject_target: Optional[str] = None,
        recovery_gate_mode: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_fusion = False
        self.fusion = None
        if hasattr(self, "_fusion_hook_handle") and self._fusion_hook_handle is not None:
            self._fusion_hook_handle.remove()
            self._fusion_hook_handle = None
        if hasattr(self, "_fusion_hook_handles"):
            for handle in self._fusion_hook_handles:
                handle.remove()
            self._fusion_hook_handles = []
        self.config.enable_fusion = False

        def _resolve_cfg_value(name: str, explicit, default):
            if explicit is not None:
                return explicit
            return getattr(self.config, name, default)

        self.recovery_hidden_size = int(self.llama_decoder.config.hidden_size)
        llama_heads = int(getattr(self.llama_decoder.config, "num_attention_heads", 8))
        route_layers_raw = _resolve_cfg_value("recovery_route_layers", recovery_route_layers, None)
        if route_layers_raw is None:
            route_layers_raw = getattr(self.config, "encore_inject_layers", "15")
        self.recovery_route_layers_raw = route_layers_raw
        self.recovery_gate_init = float(
            _resolve_cfg_value("recovery_gate_init", recovery_gate_init, 0.001)
        )
        self.recovery_attn_dropout = float(
            _resolve_cfg_value("recovery_attn_dropout", recovery_attn_dropout, 0.0)
        )
        self.recovery_gate_mode = _parse_recovery_gate_mode(
            _resolve_cfg_value("recovery_gate_mode", recovery_gate_mode, "scalar")
        )
        self.recovery_num_heads = _resolve_num_heads(
            self.recovery_hidden_size,
            _resolve_cfg_value("recovery_num_heads", recovery_num_heads, None),
            fallback=llama_heads,
        )
        inject_target = (
            str(
                _resolve_cfg_value("recovery_inject_target", recovery_inject_target, "text")
                or "text"
            )
            .strip()
            .lower()
        )
        if inject_target in ("vision", "visual", "image", "img"):
            inject_target = "vision"
        else:
            inject_target = "text"
        self.recovery_inject_target = inject_target
        num_model_layers = len(getattr(getattr(self.llama_decoder, "model", None), "layers", []))
        self.recovery_route_layers = _parse_layer_list(
            self.recovery_route_layers_raw, num_model_layers, default_layer=15
        )
        self._recovery_route_layer_set = set((int(v) for v in self.recovery_route_layers))
        self.recovery_route_blocks = nn.ModuleDict()
        self.recovery_route_gates = nn.ParameterDict()
        for layer_idx in self.recovery_route_layers:
            key = str(int(layer_idx))
            self.recovery_route_blocks[key] = _RecoveryRouteBlock(
                hidden_size=self.recovery_hidden_size,
                num_heads=self.recovery_num_heads,
                attn_dropout=self.recovery_attn_dropout,
            )
            self.recovery_route_gates[key] = self._new_recovery_gate_param()
        self._recovery_route_hook_handles: List = []
        self._recovery_route_metrics: Dict[int, float] = {}
        self._recovery_route_state: Optional[Dict[str, Optional[torch.Tensor]]] = None
        self._register_recovery_route_hooks()
        self.config.encore_version = "recovery_exit"
        self.config.recovery_route_layers = route_layers_raw
        self.config.recovery_route_layers_resolved = list(self.recovery_route_layers)
        self.config.recovery_gate_init = float(self.recovery_gate_init)
        self.config.recovery_num_heads = int(self.recovery_num_heads)
        self.config.recovery_attn_dropout = float(self.recovery_attn_dropout)
        self.config.recovery_inject_target = str(self.recovery_inject_target)
        self.config.recovery_gate_mode = str(self.recovery_gate_mode)

    def _new_recovery_gate_param(self) -> nn.Parameter:
        init = float(self.recovery_gate_init)
        if self.recovery_gate_mode == "per_channel":
            return nn.Parameter(torch.full((self.recovery_hidden_size,), init))
        if self.recovery_gate_mode == "per_head":
            return nn.Parameter(torch.full((self.recovery_num_heads,), init))
        return nn.Parameter(torch.tensor(init))

    def _recovery_gate_tensor(
        self, gate_param: torch.Tensor, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        gate = gate_param.to(device=device, dtype=dtype)
        if self.recovery_gate_mode == "per_channel":
            return gate.view(1, 1, self.recovery_hidden_size)
        if self.recovery_gate_mode == "per_head":
            head_dim = self.recovery_hidden_size // self.recovery_num_heads
            gate = (
                gate.view(self.recovery_num_heads, 1)
                .repeat(1, head_dim)
                .reshape(self.recovery_hidden_size)
            )
            return gate.view(1, 1, self.recovery_hidden_size)
        return gate.view(1, 1, 1)

    @staticmethod
    def _recovery_zero_touch_param(param: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return param.reshape(-1)[0].to(device=ref.device, dtype=ref.dtype) * 0.0

    def _register_recovery_route_hooks(self) -> None:
        for handle in self._recovery_route_hook_handles:
            handle.remove()
        self._recovery_route_hook_handles = []
        if not self.recovery_route_layers:
            return
        if not hasattr(self.llama_decoder, "model"):
            return
        layers = getattr(self.llama_decoder.model, "layers", None)
        if layers is None:
            return
        for layer_idx in self.recovery_route_layers:
            if layer_idx < 0 or layer_idx >= len(layers):
                raise ValueError(f"recovery_route_layers contains out-of-range index: {layer_idx}")
            handle = layers[layer_idx].register_forward_hook(
                self._make_recovery_route_hook(layer_idx)
            )
            self._recovery_route_hook_handles.append(handle)

    def _make_recovery_route_hook(self, layer_idx: int):

        def hook(module, inputs, output):
            return self._apply_recovery_route_hook(output=output, layer_idx=layer_idx)

        return hook

    def _apply_recovery_route_hook(self, output, layer_idx: int):
        if layer_idx not in self._recovery_route_layer_set:
            return output
        hidden_states = output[0] if isinstance(output, tuple) else output
        if hidden_states is None or hidden_states.dim() != 3:
            return output
        key = str(int(layer_idx))
        if key not in self.recovery_route_blocks or key not in self.recovery_route_gates:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        state = self._recovery_route_state
        if state is None:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        placeholder_mask = state.get("placeholder_mask")
        route_memory_tokens = state.get("route_memory_tokens")
        attention_mask = state.get("attention_mask")
        if placeholder_mask is None or route_memory_tokens is None:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        if placeholder_mask.shape[:2] != hidden_states.shape[:2]:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        if route_memory_tokens.dim() != 3 or route_memory_tokens.size(0) != hidden_states.size(0):
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        placeholder_mask = placeholder_mask.to(device=hidden_states.device, dtype=torch.bool)
        route_memory_tokens = route_memory_tokens.to(
            device=hidden_states.device, dtype=hidden_states.dtype
        )
        if attention_mask is not None and attention_mask.shape[:2] == hidden_states.shape[:2]:
            attention_mask = attention_mask.to(device=hidden_states.device, dtype=torch.bool)
        else:
            attention_mask = None
        route_block = self.recovery_route_blocks[key]
        gate_param = self.recovery_route_gates[key]
        updated = hidden_states.clone()
        route_strength_vals: List[float] = []
        for b in range(hidden_states.size(0)):
            placeholder_row = placeholder_mask[b]
            text_row = ~placeholder_mask[b]
            if attention_mask is not None:
                valid_row = attention_mask[b]
                placeholder_row = placeholder_row & valid_row
                text_row = text_row & valid_row
            text_idx = torch.nonzero(text_row, as_tuple=False).squeeze(1)
            vision_idx = torch.nonzero(placeholder_row, as_tuple=False).squeeze(1)
            if self.recovery_inject_target == "vision":
                if vision_idx.numel() == 0 or text_idx.numel() == 0:
                    continue
                q_idx = vision_idx
                kv_mem = updated[b, text_idx, :].unsqueeze(0)
            else:
                if text_idx.numel() == 0:
                    continue
                q_idx = text_idx
                kv_mem = route_memory_tokens[b : b + 1]
                if kv_mem.size(1) == 0:
                    continue
            q = updated[b, q_idx, :].unsqueeze(0)
            z = route_block(q, kv_mem)
            gate = self._recovery_gate_tensor(gate_param, dtype=q.dtype, device=q.device)
            routed = q + gate * z
            updated[b, q_idx, :] = routed.squeeze(0)
            route_strength_vals.append(
                float((gate * z).float().norm(dim=-1).mean().detach().item())
            )
        if self.training and len(route_strength_vals) == 0:
            zero_touch = hidden_states.new_zeros(())
            for p in route_block.parameters():
                zero_touch = zero_touch + self._recovery_zero_touch_param(p, hidden_states)
            zero_touch = zero_touch + self._recovery_zero_touch_param(gate_param, hidden_states)
            updated = updated + zero_touch
        route_strength = float(sum(route_strength_vals) / max(len(route_strength_vals), 1))
        self._recovery_route_metrics[layer_idx] = route_strength
        if isinstance(output, tuple):
            return (updated,) + output[1:]
        return updated

    def compute_compressed_tokens(
        self, aa_input_ids: torch.Tensor, aa_attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        compressed = super().compute_compressed_tokens(
            aa_input_ids=aa_input_ids, aa_attention_mask=aa_attention_mask
        )
        if self._recovery_route_state is not None and isinstance(compressed, torch.Tensor):
            self._recovery_route_state["route_memory_tokens"] = compressed
        return compressed

    def get_fusion_metrics(self) -> dict:
        metrics = super().get_fusion_metrics()
        metrics["recovery_num_route_layers"] = float(len(self.recovery_route_layers))
        vals: List[float] = []
        for layer_idx in self.recovery_route_layers:
            value = float(self._recovery_route_metrics.get(layer_idx, 0.0))
            metrics[f"recovery_route_strength_layer_{int(layer_idx)}"] = value
            vals.append(value)
        if vals:
            strength_tensor = torch.tensor(vals, dtype=torch.float32)
            metrics["recovery_route_strength"] = float(strength_tensor.mean().item())
            if len(vals) > 1:
                metrics["recovery_route_strength_mean_selected"] = float(
                    strength_tensor.mean().item()
                )
                metrics["recovery_route_strength_std_selected"] = float(
                    strength_tensor.std(unbiased=False).item()
                )
                metrics["recovery_route_strength_max_selected"] = float(
                    strength_tensor.max().item()
                )
                metrics["recovery_route_strength_min_selected"] = float(
                    strength_tensor.min().item()
                )
        else:
            metrics["recovery_route_strength"] = 0.0
        return metrics

    def _set_recovery_route_state(
        self,
        input_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[torch.Tensor],
        labels: Optional[torch.Tensor] = None,
    ) -> None:
        self._recovery_route_state = None
        if input_ids is None or past_key_values is not None:
            return
        placeholder_id = int(getattr(self.config, "placeholder_id"))
        placeholder_mask = input_ids == placeholder_id
        attn = None
        if attention_mask is not None and attention_mask.shape == input_ids.shape:
            attn = attention_mask.bool()
        if labels is not None and labels.shape == input_ids.shape:
            prompt_mask = labels.eq(-100)
            attn = prompt_mask if attn is None else attn & prompt_mask
        self._recovery_route_state = {
            "placeholder_mask": placeholder_mask,
            "attention_mask": attn,
            "route_memory_tokens": None,
        }

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        protein_input_ids: Optional[torch.Tensor] = None,
        protein_attention_mask: Optional[torch.Tensor] = None,
        aa_input_ids: Optional[torch.Tensor] = None,
        aa_attention_mask: Optional[torch.Tensor] = None,
        esm_layer: int = -1,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        self._recovery_route_metrics = {}
        self._set_recovery_route_state(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            labels=labels,
        )
        try:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                protein_input_ids=protein_input_ids,
                protein_attention_mask=protein_attention_mask,
                aa_input_ids=aa_input_ids,
                aa_attention_mask=aa_attention_mask,
                esm_layer=esm_layer,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        finally:
            self._recovery_route_state = None


class EncoreProtein_Exit(RecoveryProtein_Exit):
    """encore = recovery route hooks + entropy gate + norm cap + optional delta orthogonalization."""

    def __init__(
        self,
        *args,
        encore_route_layers: Optional[str] = None,
        encore_route_gate_init: Optional[float] = None,
        encore_route_num_heads: Optional[int] = None,
        encore_route_attn_dropout: Optional[float] = None,
        encore_route_inject_target: Optional[str] = None,
        encore_route_gate_mode: Optional[str] = None,
        encore_gate_tau: Optional[float] = None,
        encore_gate_slope: Optional[float] = None,
        encore_gamma_max: Optional[float] = None,
        encore_gate_gamma_min: Optional[float] = None,
        encore_gate_use_zscore: Optional[bool] = None,
        encore_gate_sigma_default: Optional[float] = None,
        encore_gate_sigma_floor: Optional[float] = None,
        encore_gate_entropy_ema: Optional[bool] = None,
        encore_gate_entropy_ema_decay: Optional[float] = None,
        encore_gate_warmup_steps: Optional[int] = None,
        encore_norm_cap_eps: Optional[float] = None,
        encore_delta_orth: Optional[bool] = None,
        **kwargs,
    ) -> None:
        if kwargs.get("recovery_route_layers") is None and encore_route_layers is not None:
            kwargs["recovery_route_layers"] = encore_route_layers
        if kwargs.get("recovery_gate_init") is None and encore_route_gate_init is not None:
            kwargs["recovery_gate_init"] = encore_route_gate_init
        if kwargs.get("recovery_num_heads") is None and encore_route_num_heads is not None:
            kwargs["recovery_num_heads"] = encore_route_num_heads
        if kwargs.get("recovery_attn_dropout") is None and encore_route_attn_dropout is not None:
            kwargs["recovery_attn_dropout"] = encore_route_attn_dropout
        if kwargs.get("recovery_inject_target") is None and encore_route_inject_target is not None:
            kwargs["recovery_inject_target"] = encore_route_inject_target
        if kwargs.get("recovery_gate_mode") is None and encore_route_gate_mode is not None:
            kwargs["recovery_gate_mode"] = encore_route_gate_mode
        super().__init__(*args, **kwargs)
        route_blocks = self._modules.pop("recovery_route_blocks", None)
        if route_blocks is not None:
            self.add_module("encore_route_blocks", route_blocks)
        route_gates = self._modules.pop("recovery_route_gates", None)
        if route_gates is not None:
            self.add_module("encore_route_gates", route_gates)
        if hasattr(self, "encore_route_blocks"):
            self.__dict__["recovery_route_blocks"] = self.encore_route_blocks
        if hasattr(self, "encore_route_gates"):
            self.__dict__["recovery_route_gates"] = self.encore_route_gates
        self.encore_hidden_size = int(getattr(self, "recovery_hidden_size"))
        self.encore_route_layers_raw = getattr(self, "recovery_route_layers_raw")
        self.encore_route_layers = list(getattr(self, "recovery_route_layers"))
        self._encore_route_layer_set = set((int(v) for v in self.encore_route_layers))
        self.encore_route_gate_init = float(getattr(self, "recovery_gate_init"))
        self.encore_route_num_heads = int(getattr(self, "recovery_num_heads"))
        self.encore_route_attn_dropout = float(getattr(self, "recovery_attn_dropout"))
        self.encore_route_inject_target = str(getattr(self, "recovery_inject_target"))
        self.encore_route_gate_mode = str(getattr(self, "recovery_gate_mode"))

        def _resolve_cfg_value(name: str, explicit, default):
            if explicit is not None:
                return explicit
            return getattr(self.config, name, default)

        self.encore_gate_tau_default = _safe_float(
            _resolve_cfg_value("encore_gate_tau", encore_gate_tau, 0.18), 0.18
        )
        self.encore_gate_slope = _safe_float(
            _resolve_cfg_value("encore_gate_slope", encore_gate_slope, 8.0), 8.0
        )
        self.encore_gamma_max = _safe_float(
            _resolve_cfg_value("encore_gamma_max", encore_gamma_max, 0.05), 0.05
        )
        self.encore_gamma_min = _safe_float(
            _resolve_cfg_value("encore_gate_gamma_min", encore_gate_gamma_min, 0.0), 0.0
        )
        self.encore_gate_use_zscore = _to_bool(
            _resolve_cfg_value("encore_gate_use_zscore", encore_gate_use_zscore, False), False
        )
        self.encore_gate_sigma_default = _safe_float(
            _resolve_cfg_value("encore_gate_sigma_default", encore_gate_sigma_default, 0.001), 0.001
        )
        self.encore_gate_sigma_floor = _safe_float(
            _resolve_cfg_value("encore_gate_sigma_floor", encore_gate_sigma_floor, 0.0001), 0.0001
        )
        self.encore_gate_entropy_ema = _to_bool(
            _resolve_cfg_value("encore_gate_entropy_ema", encore_gate_entropy_ema, False), False
        )
        self.encore_gate_entropy_ema_decay = float(
            min(
                max(
                    _safe_float(
                        _resolve_cfg_value(
                            "encore_gate_entropy_ema_decay", encore_gate_entropy_ema_decay, 0.9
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
                _resolve_cfg_value("encore_gate_warmup_steps", encore_gate_warmup_steps, 1200)
                or 1200
            ),
            0,
        )
        self.encore_norm_cap_eps = _safe_float(
            _resolve_cfg_value("encore_norm_cap_eps", encore_norm_cap_eps, 0.1), 0.1
        )
        self.encore_delta_orth = _to_bool(
            _resolve_cfg_value("encore_delta_orth", encore_delta_orth, False), False
        )
        self._encore_train_step = 0
        self._encore_entropy_ema_state: Dict[int, float] = {}
        self._encore_entropy_batch_obs: Dict[int, List[float]] = {}
        self._encore_layer_metrics: Dict[int, Dict[str, float]] = {}
        self.config.encore_version = "encore_exit"
        self.config.encore_gate_tau = float(self.encore_gate_tau_default)
        self.config.encore_gate_slope = float(self.encore_gate_slope)
        self.config.encore_gamma_max = float(self.encore_gamma_max)
        self.config.encore_gate_gamma_min = float(self.encore_gamma_min)
        self.config.encore_gate_use_zscore = bool(self.encore_gate_use_zscore)
        self.config.encore_gate_sigma_default = float(self.encore_gate_sigma_default)
        self.config.encore_gate_sigma_floor = float(self.encore_gate_sigma_floor)
        self.config.encore_gate_entropy_ema = bool(self.encore_gate_entropy_ema)
        self.config.encore_gate_entropy_ema_decay = float(self.encore_gate_entropy_ema_decay)
        self.config.encore_gate_warmup_steps = int(self.encore_gate_warmup_steps)
        self.config.encore_norm_cap_eps = float(self.encore_norm_cap_eps)
        self.config.encore_delta_orth = bool(self.encore_delta_orth)
        self.config.encore_route_layers = self.encore_route_layers_raw
        self.config.encore_route_layers_resolved = list(self.encore_route_layers)
        self.config.encore_route_gate_init = float(self.encore_route_gate_init)
        self.config.encore_route_num_heads = int(self.encore_route_num_heads)
        self.config.encore_route_attn_dropout = float(self.encore_route_attn_dropout)
        self.config.encore_route_inject_target = str(self.encore_route_inject_target)
        self.config.encore_route_gate_mode = str(self.encore_route_gate_mode)

    def _gate_max(self) -> float:
        if not self.training or self.encore_gate_warmup_steps <= 0:
            return float(self.encore_gamma_max)
        ratio = float(self._encore_train_step) / float(self.encore_gate_warmup_steps)
        ratio = min(max(ratio, 0.0), 1.0)
        return float(self.encore_gamma_max) * ratio

    def _layer_tau(self, layer_idx: int) -> float:
        del layer_idx
        return float(self.encore_gate_tau_default)

    def _layer_sigma(self, layer_idx: int) -> float:
        del layer_idx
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

    def _commit_entropy_ema(self) -> None:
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
            one = torch.tensor(1.0, device=delta_tokens.device, dtype=delta_tokens.dtype)
            return (delta_tokens, one)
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

    def _apply_recovery_route_hook(self, output, layer_idx: int):
        if layer_idx not in self._encore_route_layer_set:
            return output
        hidden_states = output[0] if isinstance(output, tuple) else output
        if hidden_states is None or hidden_states.dim() != 3:
            return output
        key = str(int(layer_idx))
        if key not in self.encore_route_blocks or key not in self.encore_route_gates:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        state = self._recovery_route_state
        if state is None:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        placeholder_mask = state.get("placeholder_mask")
        route_memory_tokens = state.get("route_memory_tokens")
        attention_mask = state.get("attention_mask")
        if placeholder_mask is None or route_memory_tokens is None:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        if placeholder_mask.shape[:2] != hidden_states.shape[:2]:
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        if route_memory_tokens.dim() != 3 or route_memory_tokens.size(0) != hidden_states.size(0):
            self._recovery_route_metrics[layer_idx] = 0.0
            return output
        placeholder_mask = placeholder_mask.to(device=hidden_states.device, dtype=torch.bool)
        route_memory_tokens = route_memory_tokens.to(
            device=hidden_states.device, dtype=hidden_states.dtype
        )
        if attention_mask is not None and attention_mask.shape[:2] == hidden_states.shape[:2]:
            attention_mask = attention_mask.to(device=hidden_states.device, dtype=torch.bool)
        else:
            attention_mask = None
        route_block = self.encore_route_blocks[key]
        gate_param = self.encore_route_gates[key]
        updated = hidden_states.clone()
        route_strength_vals: List[float] = []
        entropy_vals: List[float] = []
        entropy_gate_vals: List[float] = []
        gamma_vals: List[float] = []
        cap_vals: List[float] = []
        cap_hit_vals: List[float] = []
        hidden_norm_vals: List[float] = []
        delta_raw_norm_vals: List[float] = []
        delta_norm_vals: List[float] = []
        shift_vals: List[float] = []
        for b in range(hidden_states.size(0)):
            placeholder_row = placeholder_mask[b]
            text_row = ~placeholder_mask[b]
            if attention_mask is not None:
                valid_row = attention_mask[b]
                placeholder_row = placeholder_row & valid_row
                text_row = text_row & valid_row
            text_idx = torch.nonzero(text_row, as_tuple=False).squeeze(1)
            vision_idx = torch.nonzero(placeholder_row, as_tuple=False).squeeze(1)
            has_valid_mem = False
            if self.encore_route_inject_target == "vision":
                if vision_idx.numel() == 0 or text_idx.numel() == 0:
                    continue
                q_idx = vision_idx
                kv_mem = updated[b, text_idx, :].unsqueeze(0)
                has_valid_mem = kv_mem.size(1) > 0
            else:
                if text_idx.numel() == 0:
                    continue
                q_idx = text_idx
                kv_mem = route_memory_tokens[b : b + 1]
                has_valid_mem = kv_mem.size(1) > 0
            if not has_valid_mem:
                continue
            q = updated[b, q_idx, :].unsqueeze(0)
            (z, attn) = route_block(q, kv_mem, return_attn=True)
            gate = self._recovery_gate_tensor(gate_param, dtype=q.dtype, device=q.device)
            delta_raw = gate * z
            if self.encore_delta_orth:
                delta_raw = self._orthogonalize_delta(q, delta_raw)
            (delta_capped, cap_scale) = self._apply_norm_cap(q, delta_raw)
            entropy_norm = self._entropy_norm_from_attn(attn)
            (gamma_t, entropy_for_gate) = self._entropy_gate(
                layer_idx, entropy_norm, q.device, q.dtype
            )
            gamma = gamma_t.view(1, 1, 1)
            delta = gamma * delta_capped
            routed = q + delta
            updated[b, q_idx, :] = routed.squeeze(0)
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
        if self.training and len(route_strength_vals) == 0:
            zero_touch = hidden_states.new_zeros(())
            for p in route_block.parameters():
                zero_touch = zero_touch + self._recovery_zero_touch_param(p, hidden_states)
            zero_touch = zero_touch + self._recovery_zero_touch_param(gate_param, hidden_states)
            updated = updated + zero_touch
        route_strength = float(sum(route_strength_vals) / max(len(route_strength_vals), 1))
        self._recovery_route_metrics[layer_idx] = route_strength
        self._encore_layer_metrics[int(layer_idx)] = {
            "route_strength": route_strength,
            "entropy_norm": float(sum(entropy_vals) / max(len(entropy_vals), 1)),
            "entropy_gate": float(sum(entropy_gate_vals) / max(len(entropy_gate_vals), 1)),
            "gamma": float(sum(gamma_vals) / max(len(gamma_vals), 1)),
            "cap_scale": float(sum(cap_vals) / max(len(cap_vals), 1)),
            "cap_hit_ratio": float(sum(cap_hit_vals) / max(len(cap_hit_vals), 1)),
            "hidden_norm": float(sum(hidden_norm_vals) / max(len(hidden_norm_vals), 1)),
            "delta_raw_norm": float(sum(delta_raw_norm_vals) / max(len(delta_raw_norm_vals), 1)),
            "delta_norm": float(sum(delta_norm_vals) / max(len(delta_norm_vals), 1)),
            "shift": float(sum(shift_vals) / max(len(shift_vals), 1)),
        }
        if isinstance(output, tuple):
            return (updated,) + output[1:]
        return updated

    def get_fusion_metrics(self) -> dict:
        metrics = super().get_fusion_metrics()
        metrics["encore_num_route_layers"] = float(len(self.encore_route_layers))
        metrics["encore_gamma_max"] = float(self._gate_max())
        metrics["encore_delta_orth_enabled"] = 1.0 if self.encore_delta_orth else 0.0
        vals: List[float] = []
        for layer_idx in self.encore_route_layers:
            layer_key = int(layer_idx)
            layer_metrics = self._encore_layer_metrics.get(layer_key, {})
            route_strength = float(
                layer_metrics.get(
                    "route_strength", self._recovery_route_metrics.get(layer_key, 0.0)
                )
            )
            vals.append(route_strength)
            metrics[f"encore_route_strength_layer_{layer_key}"] = route_strength
            metrics[f"encore_entropy_norm_layer_{layer_key}"] = float(
                layer_metrics.get("entropy_norm", 0.0)
            )
            metrics[f"encore_entropy_gate_layer_{layer_key}"] = float(
                layer_metrics.get("entropy_gate", 0.0)
            )
            metrics[f"encore_gamma_layer_{layer_key}"] = float(layer_metrics.get("gamma", 0.0))
            metrics[f"encore_cap_scale_layer_{layer_key}"] = float(
                layer_metrics.get("cap_scale", 0.0)
            )
            metrics[f"encore_cap_hit_ratio_layer_{layer_key}"] = float(
                layer_metrics.get("cap_hit_ratio", 0.0)
            )
            metrics[f"encore_hidden_norm_layer_{layer_key}"] = float(
                layer_metrics.get("hidden_norm", 0.0)
            )
            metrics[f"encore_delta_raw_norm_layer_{layer_key}"] = float(
                layer_metrics.get("delta_raw_norm", 0.0)
            )
            metrics[f"encore_delta_norm_layer_{layer_key}"] = float(
                layer_metrics.get("delta_norm", 0.0)
            )
            metrics[f"encore_shift_layer_{layer_key}"] = float(layer_metrics.get("shift", 0.0))
            if self.encore_gate_entropy_ema:
                metrics[f"encore_entropy_ema_layer_{layer_key}"] = float(
                    self._encore_entropy_ema_state.get(layer_key, self._layer_tau(layer_key))
                )
        if vals:
            strength_tensor = torch.tensor(vals, dtype=torch.float32)
            metrics["encore_route_strength"] = float(strength_tensor.mean().item())
            metrics["recovery_route_strength"] = float(strength_tensor.mean().item())
            if len(vals) > 1:
                metrics["encore_route_strength_mean_selected"] = float(
                    strength_tensor.mean().item()
                )
                metrics["encore_route_strength_std_selected"] = float(
                    strength_tensor.std(unbiased=False).item()
                )
                metrics["encore_route_strength_max_selected"] = float(strength_tensor.max().item())
                metrics["encore_route_strength_min_selected"] = float(strength_tensor.min().item())
        else:
            metrics["encore_route_strength"] = 0.0
            metrics["recovery_route_strength"] = 0.0
        return metrics

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        protein_input_ids: Optional[torch.Tensor] = None,
        protein_attention_mask: Optional[torch.Tensor] = None,
        aa_input_ids: Optional[torch.Tensor] = None,
        aa_attention_mask: Optional[torch.Tensor] = None,
        esm_layer: int = -1,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        if self.training:
            self._encore_train_step += 1
        self._encore_entropy_batch_obs = {}
        self._encore_layer_metrics = {}
        try:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                protein_input_ids=protein_input_ids,
                protein_attention_mask=protein_attention_mask,
                aa_input_ids=aa_input_ids,
                aa_attention_mask=aa_attention_mask,
                esm_layer=esm_layer,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        finally:
            self._commit_entropy_ema()


class QFormerLayer(nn.Module):
    """Minimal Q-Former layer with self-attn, cross-attn, and MLP (bf16-native)."""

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


class QFormer(nn.Module):
    """Q-Former that compresses per-residue features into N tokens (bf16-native)."""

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
                QFormerLayer(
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
        self, key_value_tokens: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.kv_proj is not None:
            key_value_tokens = self.kv_proj(key_value_tokens)
        key_padding_mask = None
        if attention_mask is not None:
            attn = attention_mask.bool()
            if (attn.sum(dim=1) == 0).any():
                raise ValueError("Found sample with all-padding attention_mask (no valid tokens).")
            key_padding_mask = ~attn
        query_tokens = self.query_tokens.expand(key_value_tokens.size(0), -1, -1)
        for layer in self.layers:
            query_tokens = layer(query_tokens, key_value_tokens, key_padding_mask)
        return query_tokens


def replace_placeholder_embeddings(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    placeholder_id: int,
    replacement_tokens: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if input_ids.dim() != 2 or inputs_embeds.dim() != 3:
        raise ValueError(
            "input_ids must be [bsz, seq_len] and inputs_embeds must be [bsz, seq_len, hidden]"
        )
    placeholder_mask = input_ids == placeholder_id
    per_sample = placeholder_mask.sum(dim=1)
    num_tokens = replacement_tokens.size(1)
    if not torch.all(per_sample == num_tokens):
        raise ValueError(
            f"Placeholder count does not match replacement token length: {per_sample.tolist()} vs {num_tokens}"
        )
    updated = inputs_embeds.clone()
    replacement = replacement_tokens.reshape(-1, inputs_embeds.size(-1))
    replacement = replacement.to(dtype=updated.dtype, device=updated.device)
    updated[placeholder_mask] = replacement
    return (updated, placeholder_mask)


class QFormerForCausalLM(PreTrainedModel, GenerationMixin):
    """Esm + Q-Former + Llama decoder baseline."""

    config_class = Esm2LlamaInstructConfig
    _no_split_modules = ["EsmEncoderLayer", "LlamaDecoderLayer"]

    def __init__(
        self,
        config: Optional[Esm2LlamaInstructConfig] = None,
        esm_encoder: Optional[nn.Module] = None,
        qformer: Optional[QFormer] = None,
        llama_decoder: Optional[nn.Module] = None,
        fusion_layer: int = 0,
        **kwargs,
    ) -> None:
        if config is None:
            if esm_encoder is None or qformer is None or llama_decoder is None:
                raise ValueError("Must provide config or all components")
            config = Esm2LlamaInstructConfig(
                esm_config=esm_encoder.config,
                adapter_config=None,
                llama_config=llama_decoder.config,
                **kwargs,
            )
        super().__init__(config)
        if esm_encoder is None or qformer is None or llama_decoder is None:
            raise ValueError("Must provide esm_encoder, qformer, and llama_decoder")
        self.esm_encoder = esm_encoder or nn.Identity()
        self.qformer = qformer
        self.llama_decoder = llama_decoder or nn.Identity()
        self.fusion_layer = int(fusion_layer)
        self._fusion_metrics: dict = {}

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        config = kwargs.pop("config", None)
        if config is None:
            config = Esm2LlamaInstructConfig.from_pretrained(pretrained_model_name_or_path)
        esm_path = kwargs.pop("esm_path", None)
        llama_path = kwargs.pop("llama_path", None)
        esm_cfg = getattr(config, "esm_config", None)
        llama_cfg = getattr(config, "llama_config", None)
        if esm_path is None:
            esm_path = getattr(esm_cfg, "_name_or_path", None) if esm_cfg is not None else None
            if esm_path is None and isinstance(esm_cfg, dict):
                esm_path = esm_cfg.get("_name_or_path")
        if llama_path is None:
            llama_path = (
                getattr(llama_cfg, "_name_or_path", None) if llama_cfg is not None else None
            )
            if llama_path is None and isinstance(llama_cfg, dict):
                llama_path = llama_cfg.get("_name_or_path")
        num_queries = kwargs.pop("num_protein_tokens", None)
        if num_queries is None:
            num_queries = getattr(config, "num_protein_tokens", None)
        qformer_layers = kwargs.pop("qformer_layers", None)
        if qformer_layers is None:
            qformer_layers = getattr(config, "qformer_layers", None)
        qformer_mlp_ratio = kwargs.pop("qformer_mlp_ratio", None)
        if qformer_mlp_ratio is None:
            qformer_mlp_ratio = getattr(config, "qformer_mlp_ratio", None)
        fusion_layer = kwargs.pop("fusion_layer", getattr(config, "fusion_layer", 0))
        if esm_path is None or llama_path is None:
            raise ValueError("esm_path and llama_path are required to load QFormerForCausalLM.")
        if num_queries is None or qformer_layers is None or qformer_mlp_ratio is None:
            raise ValueError(
                "num_protein_tokens, qformer_layers, and qformer_mlp_ratio are required for QFormerForCausalLM."
            )
        torch_dtype = kwargs.get("torch_dtype", None)
        esm_encoder = EsmModel.from_pretrained(
            esm_path,
            add_pooling_layer=False,
            torch_dtype=torch_dtype,
            device_map="cpu",
            low_cpu_mem_usage=True,
            local_files_only=False,
        )
        llama_decoder = LlamaForCausalLM.from_pretrained(
            llama_path,
            torch_dtype=torch_dtype,
            device_map="cpu",
            low_cpu_mem_usage=True,
            local_files_only=False,
        )
        qformer = QFormer(
            num_queries=int(num_queries),
            hidden_size=llama_decoder.config.hidden_size,
            num_heads=llama_decoder.config.num_attention_heads,
            num_layers=int(qformer_layers),
            mlp_ratio=float(qformer_mlp_ratio),
            kv_input_dim=esm_encoder.config.hidden_size,
        )
        model = cls(
            config=config,
            esm_encoder=esm_encoder,
            qformer=qformer,
            llama_decoder=llama_decoder,
            fusion_layer=fusion_layer,
        )
        try:
            from transformers.modeling_utils import load_sharded_checkpoint

            load_sharded_checkpoint(model, pretrained_model_name_or_path, strict=False)
        except Exception:
            from transformers.modeling_utils import load_state_dict

            state_dict = load_state_dict(pretrained_model_name_or_path)
            (missing, unexpected) = model.load_state_dict(state_dict, strict=False)
            if missing:
                print(f"Missing keys: {len(missing)}")
            if unexpected:
                print(f"Unexpected keys: {len(unexpected)}")
        return model

    def get_input_embeddings(self):
        return self.llama_decoder.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.llama_decoder.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.llama_decoder.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.llama_decoder.set_output_embeddings(new_embeddings)

    def set_decoder(self, decoder):
        self.llama_decoder = decoder

    def get_decoder(self):
        return self.llama_decoder

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            return {
                "input_ids": input_ids[:, -1:],
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "position_ids": kwargs.get("position_ids", None),
                "attention_mask": attention_mask,
            }
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "position_ids": kwargs.get("position_ids", None),
            "attention_mask": attention_mask,
            "inputs_embeds": inputs_embeds,
            "protein_input_ids": kwargs.get("protein_input_ids"),
            "protein_attention_mask": kwargs.get("protein_attention_mask"),
            "esm_layer": kwargs.get("esm_layer", -1),
        }

    def get_fusion_metrics(self) -> dict:
        return dict(self._fusion_metrics)

    def compute_esm_tokens(
        self,
        protein_input_ids: torch.Tensor,
        protein_attention_mask: torch.Tensor,
        esm_layer: int = -1,
        train_esm: Optional[bool] = None,
    ) -> torch.Tensor:
        output_hidden_states = True if esm_layer >= 0 else False
        if train_esm is None:
            train_esm = bool(getattr(self, "train_esm", False))
        grad_ctx = nullcontext() if train_esm else torch.no_grad()
        with grad_ctx:
            encoder_output = self.esm_encoder(
                input_ids=protein_input_ids,
                attention_mask=protein_attention_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=output_hidden_states,
                return_dict=False,
            )
        if esm_layer >= 0:
            hidden_states = encoder_output[1]
            encoder_hidden_states = hidden_states[esm_layer]
        else:
            encoder_hidden_states = encoder_output[0]
        return encoder_hidden_states

    def forward_features_partial(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        target_layer_idx: int = -1,
        use_cache: bool = False,
    ):
        llama_model = self.llama_decoder.model
        if inputs_embeds is None:
            inputs_embeds = llama_model.embed_tokens(input_ids)
        (batch_size, seq_length, _) = inputs_embeds.shape
        device = inputs_embeds.device
        past_key_values_length = 0
        if position_ids is None:
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        cache_position = torch.arange(
            past_key_values_length, past_key_values_length + seq_length, device=device
        )
        if hasattr(llama_model, "_update_causal_mask"):
            try:
                causal_mask = llama_model._update_causal_mask(
                    attention_mask, inputs_embeds, cache_position, None, False
                )
            except TypeError:
                try:
                    causal_mask = llama_model._update_causal_mask(
                        attention_mask, inputs_embeds, None, False
                    )
                except TypeError:
                    causal_mask = llama_model._prepare_decoder_attention_mask(
                        attention_mask, (batch_size, seq_length), inputs_embeds, 0
                    )
        else:
            from transformers.models.llama.modeling_llama import _prepare_4d_causal_attention_mask

            causal_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )
        total_layers = len(llama_model.layers)
        if target_layer_idx < 0:
            target_layer_idx = total_layers + target_layer_idx
        target_layer_idx = min(target_layer_idx, total_layers - 1)
        hidden_states = inputs_embeds
        gc_enabled = getattr(self.llama_decoder, "is_gradient_checkpointing", None)
        if gc_enabled is None:
            gc_enabled = getattr(self.llama_decoder, "gradient_checkpointing", None)
        if gc_enabled is None:
            gc_enabled = getattr(self.llama_decoder.config, "gradient_checkpointing", False)
        use_checkpointing = self.training and bool(gc_enabled) and hidden_states.requires_grad
        for idx, decoder_layer in enumerate(llama_model.layers):
            if idx > target_layer_idx:
                break
            if use_checkpointing:

                def create_custom_forward(module):

                    def custom_forward(*inputs):
                        return module(*inputs, output_attentions=False, use_cache=False)

                    return custom_forward

                layer_outputs = checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    causal_mask,
                    position_ids,
                    None,
                    use_reentrant=False,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=use_cache,
                )
            hidden_states = layer_outputs[0]
        return hidden_states

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        protein_input_ids: Optional[torch.Tensor] = None,
        protein_attention_mask: Optional[torch.Tensor] = None,
        esm_layer: int = -1,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        inputs_embeds=None,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("input_ids is required")
        if inputs_embeds is not None:
            use_cache = True if use_cache is None else use_cache
            return self.llama_decoder(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        if past_key_values is not None:
            use_cache = True if use_cache is None else use_cache
            return self.llama_decoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        if protein_input_ids is None:
            raise ValueError("protein_input_ids is required for prefill")
        esm_tokens = self.compute_esm_tokens(
            protein_input_ids=protein_input_ids,
            protein_attention_mask=protein_attention_mask,
            esm_layer=esm_layer,
        )
        qformer_tokens = self.qformer(esm_tokens, protein_attention_mask)
        placeholder_id = self.config.placeholder_id
        if placeholder_id is not None:
            placeholder_mask = input_ids == placeholder_id
            cnt = placeholder_mask.sum(dim=1)
            expected = qformer_tokens.size(1)
            if (cnt != expected).any():
                raise ValueError(
                    f"Placeholder count mismatch: {cnt.tolist()} vs {expected}. Your prompt must contain exactly {expected} placeholder tokens."
                )
        z_norm = qformer_tokens.float().norm(dim=-1).mean()
        self._fusion_metrics = {
            "gamma": 0.0,
            "z_in_norm": z_norm.detach().float().item(),
            "delta_norm": 0.0,
            "rel_strength": 0.0,
        }
        embed_tokens = self.llama_decoder.get_input_embeddings()
        inputs_embeds = embed_tokens(input_ids)
        (inputs_embeds, _) = replace_placeholder_embeddings(
            input_ids, inputs_embeds, self.config.placeholder_id, qformer_tokens
        )
        return self.llama_decoder(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
