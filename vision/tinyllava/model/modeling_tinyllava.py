from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import ast
import types
import weakref
import torch
import torch.utils.checkpoint
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput
from . import LLMFactory, ConnectorFactory, VisionTowerFactory
from .configuration_tinyllava import TinyLlavaConfig
from ..utils.constants import *


def get_value_from_kwargs(kwargs, name):
    if name in kwargs:
        return kwargs.pop(name)
    else:
        return None


class TinyLlavaPreTrainedModel(PreTrainedModel):
    config_class = TinyLlavaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlavaVisionAttention"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True

    def _init_weights(self, module):
        std = (
            self.config.initializer_range
            if hasattr(self.config, "initializer_range")
            else self.config.text_config.initializer_range
        )
        if hasattr(module, "class_embedding"):
            module.class_embedding.data.normal_(mean=0.0, std=std)
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    @property
    def _supports_sdpa(self):
        return self.language_model._supports_sdpa


class TinyLlavaForConditionalGeneration(TinyLlavaPreTrainedModel):
    def __init__(self, config: TinyLlavaConfig):
        super().__init__(config)
        self.language_model = LLMFactory(config.llm_model_name_or_path)[0](config.text_config)
        self.vision_tower = VisionTowerFactory(config.vision_model_name_or_path)(
            config.vision_config
        )
        self.connector = ConnectorFactory(config.connector_type)(config)
        (Tokenizer, post_load) = LLMFactory(config.llm_model_name_or_path)[1]
        self.tokenizer = post_load(
            Tokenizer.from_pretrained(
                config.tokenizer_name_or_path,
                cache_dir=config.cache_dir,
                model_max_length=config.tokenizer_model_max_length,
                padding_side=config.tokenizer_padding_side,
                use_fast=config.tokenizer_use_fast,
            )
        )
        self.post_init()
        self._memory_hook_handles = []
        self._memory_hook_layers = set()
        self._memory_hook_owner_id = None
        self._memory_image_token_mask = None
        self._memory_image_counts = None
        self._memory_vision_features = None
        self._encore_attention_mask = None
        self._memory_active = False
        self._encore_instruction_embedding = None
        self._encore_instruction_anchor = None
        self._encore_embed_route_mask = None
        self._encore_mid_route_mask = None
        self._setup_memory_hooks()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def set_decoder(self, decoder):
        self.language_model.set_decoder(decoder)

    def get_decoder(self):
        return self.language_model.get_decoder()

    def tie_weights(self):
        return self.language_model.tie_weights()

    def resize_token_embeddings(
        self, new_num_tokens: Optional[int] = None, pad_to_multiple_of=None
    ) -> nn.Embedding:
        model_embeds = self.language_model.resize_token_embeddings(
            new_num_tokens, pad_to_multiple_of
        )
        self.config.text_config.vocab_size = model_embeds.num_embeddings
        self.config.vocab_size = model_embeds.num_embeddings
        self.vocab_size = model_embeds.num_embeddings
        return model_embeds

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if inputs_embeds is not None and (
            getattr(self.connector, "supports_layer_fusion", False)
            or getattr(self.connector, "supports_kv_recalibration", False)
        ):
            self._memory_active = False
            self._memory_image_token_mask = None
            self._memory_image_counts = None
            self._encore_attention_mask = None
        self._encore_instruction_embedding = None
        self._encore_instruction_anchor = None
        self._encore_embed_route_mask = None
        self._encore_mid_route_mask = None
        clear_cache = getattr(self.connector, "clear_runtime_cache", None)
        if callable(clear_cache):
            clear_cache()
        if hasattr(self.connector, "_encore_embed_route_mask"):
            self.connector._encore_embed_route_mask = None
        if hasattr(self.connector, "_encore_mid_route_mask"):
            self.connector._encore_mid_route_mask = None
        if inputs_embeds is None:
            (input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels) = (
                self.prepare_inputs_labels_for_multimodal(
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    labels,
                    images,
                    image_sizes,
                )
            )
        outputs = self.language_model.forward(
            input_ids=input_ids,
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
        aux_loss_getter = getattr(self.connector, "get_auxiliary_loss", None)
        if callable(aux_loss_getter):
            aux_loss = aux_loss_getter()
            if aux_loss is not None:
                if isinstance(outputs, tuple):
                    if len(outputs) > 0 and torch.is_tensor(outputs[0]):
                        outputs = (outputs[0] + aux_loss,) + outputs[1:]
                elif getattr(outputs, "loss", None) is not None:
                    outputs.loss = outputs.loss + aux_loss
                else:
                    outputs.loss = aux_loss
        lm_gc_enabled = bool(
            getattr(self.language_model, "gradient_checkpointing", False)
            or getattr(getattr(self.language_model, "model", None), "gradient_checkpointing", False)
            or getattr(self.language_model, "is_gradient_checkpointing", False)
        )
        preserve_runtime_state = bool(self.training and lm_gc_enabled)
        if not preserve_runtime_state:
            if hasattr(self.connector, "_encore_instruction_anchor"):
                self.connector._encore_instruction_anchor = None
            if hasattr(self.connector, "_encore_instruction_embedding"):
                self.connector._encore_instruction_embedding = None
            if hasattr(self.vision_tower, "_extra_features"):
                self.vision_tower._extra_features = None
            if hasattr(self.connector, "_encore_embed_route_mask"):
                self.connector._encore_embed_route_mask = None
            if hasattr(self.connector, "_encore_mid_route_mask"):
                self.connector._encore_mid_route_mask = None
            if callable(clear_cache):
                clear_cache()
            self._encore_instruction_anchor = None
            self._encore_instruction_embedding = None
            self._encore_embed_route_mask = None
            self._encore_mid_route_mask = None
        return outputs

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")
        clear_cache = getattr(self.connector, "clear_runtime_cache", None)
        if callable(clear_cache):
            clear_cache()
        if hasattr(self.connector, "_encore_embed_route_mask"):
            self.connector._encore_embed_route_mask = None
        if hasattr(self.connector, "_encore_mid_route_mask"):
            self.connector._encore_mid_route_mask = None
        if images is not None:
            (inputs, position_ids, attention_mask, _, inputs_embeds, _) = (
                self.prepare_inputs_labels_for_multimodal(
                    inputs,
                    position_ids,
                    attention_mask,
                    None,
                    None,
                    images,
                    image_sizes=image_sizes,
                )
            )
        else:
            inputs_embeds = self.language_model.get_input_embeddings()(inputs)
        outputs = self.language_model.generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if hasattr(self.connector, "_encore_instruction_anchor"):
            self.connector._encore_instruction_anchor = None
        if hasattr(self.connector, "_encore_instruction_embedding"):
            self.connector._encore_instruction_embedding = None
        if hasattr(self.connector, "_encore_embed_route_mask"):
            self.connector._encore_embed_route_mask = None
        if hasattr(self.connector, "_encore_mid_route_mask"):
            self.connector._encore_mid_route_mask = None
        if hasattr(self.vision_tower, "_extra_features"):
            self.vision_tower._extra_features = None
        if callable(clear_cache):
            clear_cache()
        self._encore_instruction_anchor = None
        self._encore_instruction_embedding = None
        self._encore_embed_route_mask = None
        self._encore_mid_route_mask = None
        return outputs

    def encode_images(self, images):
        kwargs = {}
        kwargs["vision_feature_layer"] = self.config.vision_feature_layer
        kwargs["vision_feature_select_strategy"] = self.config.vision_feature_select_strategy
        if getattr(self.connector, "requires_full_patch_grid", False):
            kwargs["vision_feature_select_strategy"] = "cls_patch"
        images = images.to(device=self.device, dtype=self.dtype)
        image_features = self.vision_tower(images, **kwargs)
        null_mask = getattr(self, "_encore_null_image_mask", None)
        if (
            self.training
            and null_mask is not None
            and (getattr(self.config, "connector_type", "") in ("encore",))
        ):
            null_mask = torch.as_tensor(null_mask, device=image_features.device, dtype=torch.bool)
            if null_mask.numel() == image_features.size(0):
                keep = (~null_mask).to(dtype=image_features.dtype).view(-1, 1, 1)
                image_features = image_features * keep
                setattr(self.connector, "_encore_null_image_mask", null_mask)
            else:
                setattr(self.connector, "_encore_null_image_mask", None)
        else:
            setattr(self.connector, "_encore_null_image_mask", None)
        if getattr(self.connector, "supports_layer_fusion", False):
            self._memory_vision_features = image_features
        else:
            self._memory_vision_features = None
        if getattr(self.connector, "supports_instruction_embedding", False):
            instruction_embedding = getattr(self, "_encore_instruction_embedding", None)
            if instruction_embedding is not None:
                instruction_embedding = instruction_embedding.to(
                    device=image_features.device, dtype=image_features.dtype
                )
            setattr(self.connector, "_encore_instruction_embedding", instruction_embedding)
        else:
            setattr(self.connector, "_encore_instruction_embedding", None)
        if getattr(self.connector, "supports_instruction_anchor", False):
            instruction_anchor = getattr(self, "_encore_instruction_anchor", None)
            if instruction_anchor is not None:
                instruction_anchor = instruction_anchor.to(
                    device=image_features.device, dtype=image_features.dtype
                )
            setattr(self.connector, "_encore_instruction_anchor", instruction_anchor)
        else:
            setattr(self.connector, "_encore_instruction_anchor", None)
        embed_route_mask = getattr(self, "_encore_embed_route_mask", None)
        if embed_route_mask is not None:
            embed_route_mask = torch.as_tensor(
                embed_route_mask, device=image_features.device, dtype=torch.bool
            )
            if embed_route_mask.numel() == image_features.size(0):
                setattr(self.connector, "_encore_embed_route_mask", embed_route_mask)
            else:
                setattr(self.connector, "_encore_embed_route_mask", None)
        else:
            setattr(self.connector, "_encore_embed_route_mask", None)
        mid_route_mask = getattr(self, "_encore_mid_route_mask", None)
        if mid_route_mask is not None:
            mid_route_mask = torch.as_tensor(
                mid_route_mask, device=image_features.device, dtype=torch.bool
            )
            if mid_route_mask.numel() == image_features.size(0):
                setattr(self.connector, "_encore_mid_route_mask", mid_route_mask)
            else:
                setattr(self.connector, "_encore_mid_route_mask", None)
        else:
            setattr(self.connector, "_encore_mid_route_mask", None)
        image_features = self.connector(image_features)
        if hasattr(self.connector, "_encore_null_image_mask"):
            self.connector._encore_null_image_mask = None
        return image_features

    def _compute_encore_instruction_embedding(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.LongTensor] = None,
    ) -> Optional[torch.Tensor]:
        if input_ids is None:
            return None
        if attention_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            valid_mask = attention_mask.bool()
        text_mask = valid_mask & (input_ids != IMAGE_TOKEN_INDEX)
        if labels is not None and labels.shape == input_ids.shape:
            before_answer = ((labels != IGNORE_INDEX) & valid_mask).long().cumsum(dim=1) == 0
            text_mask = text_mask & (labels == IGNORE_INDEX) & before_answer
        embed_fn = self.language_model.get_input_embeddings()
        vocab_size = embed_fn.weight.shape[0]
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

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs
    ):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = self.language_model.prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        return inputs

    def prepare_inputs_labels_for_multimodal(
        self,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        labels,
        images,
        image_sizes=None,
    ):
        self._encore_instruction_embedding = None
        self._encore_instruction_anchor = None
        self._encore_embed_route_mask = None
        self._encore_mid_route_mask = None
        vision_tower = self.vision_tower
        use_layer_fusion = getattr(self.connector, "supports_layer_fusion", False) and bool(
            getattr(self.connector, "inject_layers", [])
        )
        use_kv_recalibration = bool(getattr(self.connector, "supports_kv_recalibration", False))
        need_image_token_mask = bool(use_layer_fusion or use_kv_recalibration)
        text_only_mode = str(
            getattr(self.config, "encore_text_only_mode", "none") or "none"
        ).lower()
        force_encore_queries = (
            self.training
            and getattr(self.config, "connector_type", "") in ("encore",)
            and (text_only_mode in ("pseudo", "force", "insert"))
        )
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            if need_image_token_mask:
                self._memory_image_token_mask = None
                self._memory_image_counts = None
                self._memory_vision_features = None
                self._encore_attention_mask = None
                self._memory_active = False
            self._encore_null_image_mask = None
            self._encore_embed_route_mask = None
            self._encore_mid_route_mask = None
            return (input_ids, position_ids, attention_mask, past_key_values, None, labels)
        if attention_mask is None:
            attn_mask_for_img = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attn_mask_for_img = attention_mask.bool()
        has_image_token = ((input_ids == IMAGE_TOKEN_INDEX) & attn_mask_for_img).any(dim=1)
        if force_encore_queries:
            self._encore_null_image_mask = ~has_image_token
        else:
            self._encore_null_image_mask = None
        if getattr(self.config, "connector_type", "") in ("encore",):
            self._encore_instruction_embedding = self._compute_encore_instruction_embedding(
                input_ids, attention_mask, labels
            )
            if self._encore_instruction_embedding is not None:
                self._encore_instruction_anchor = self._encore_instruction_embedding.detach()
        image_features = self.encode_images(images)
        if getattr(self.config, "tune_mm_mlp_adapter", False):
            raise NotImplementedError
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(
                0, input_ids.shape[1], dtype=torch.long, device=input_ids.device
            )
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)
        _input_ids = input_ids
        input_ids = [
            cur_input_ids[cur_attention_mask]
            for (cur_input_ids, cur_attention_mask) in zip(input_ids, attention_mask)
        ]
        labels = [
            cur_labels[cur_attention_mask]
            for (cur_labels, cur_attention_mask) in zip(labels, attention_mask)
        ]
        new_input_embeds = []
        new_labels = []
        image_token_masks = [] if need_image_token_mask else None
        image_counts = [] if use_layer_fusion else None
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if use_layer_fusion:
                count = int(num_images)
                if count == 0:
                    count = 1
                image_counts.append(count)
            if num_images == 0 and (not force_encore_queries):
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.language_model.get_input_embeddings()(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                if need_image_token_mask:
                    image_token_masks.append(
                        torch.zeros(
                            cur_input_embeds.shape[0],
                            dtype=torch.bool,
                            device=cur_input_embeds.device,
                        )
                    )
                cur_image_idx += 1
                continue
            if num_images == 0 and force_encore_queries:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.language_model.get_input_embeddings()(cur_input_ids)
                position = getattr(self.config, "encore_text_only_query_position", "front")
                position = str(position).lower()
                if position in ("back", "tail", "after", "end"):
                    cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features], dim=0)
                    new_input_embeds.append(cur_input_embeds)
                    cur_labels = labels[batch_idx]
                    new_labels.append(
                        torch.cat(
                            [
                                cur_labels,
                                torch.full(
                                    (cur_image_features.shape[0],),
                                    IGNORE_INDEX,
                                    device=cur_labels.device,
                                    dtype=cur_labels.dtype,
                                ),
                            ]
                        )
                    )
                    if need_image_token_mask:
                        text_mask = torch.zeros(
                            cur_input_embeds_1.shape[0],
                            dtype=torch.bool,
                            device=cur_input_embeds.device,
                        )
                        img_mask = torch.ones(
                            cur_image_features.shape[0],
                            dtype=torch.bool,
                            device=cur_input_embeds.device,
                        )
                        image_token_masks.append(torch.cat([text_mask, img_mask], dim=0))
                else:
                    cur_input_embeds = torch.cat([cur_image_features, cur_input_embeds_1], dim=0)
                    new_input_embeds.append(cur_input_embeds)
                    cur_labels = labels[batch_idx]
                    new_labels.append(
                        torch.cat(
                            [
                                torch.full(
                                    (cur_image_features.shape[0],),
                                    IGNORE_INDEX,
                                    device=cur_labels.device,
                                    dtype=cur_labels.dtype,
                                ),
                                cur_labels,
                            ]
                        )
                    )
                    if need_image_token_mask:
                        img_mask = torch.ones(
                            cur_image_features.shape[0],
                            dtype=torch.bool,
                            device=cur_input_embeds.device,
                        )
                        text_mask = torch.zeros(
                            cur_input_embeds_1.shape[0],
                            dtype=torch.bool,
                            device=cur_input_embeds.device,
                        )
                        image_token_masks.append(torch.cat([img_mask, text_mask], dim=0))
                cur_image_idx += 1
                continue
            image_token_indices = (
                [-1]
                + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist()
                + [cur_input_ids.shape[0]]
            )
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(
                    cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]]
                )
                cur_labels_noim.append(
                    cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]]
                )
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.language_model.get_input_embeddings()(
                torch.cat(cur_input_ids_noim)
            )
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []
            cur_new_image_mask = [] if need_image_token_mask else None
            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if need_image_token_mask:
                    cur_new_image_mask.append(
                        torch.zeros(
                            cur_input_embeds_no_im[i].shape[0],
                            dtype=torch.bool,
                            device=cur_input_embeds_no_im[i].device,
                        )
                    )
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    cur_image_idx += 1
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(
                        torch.full(
                            (cur_image_features.shape[0],),
                            IGNORE_INDEX,
                            device=cur_labels.device,
                            dtype=cur_labels.dtype,
                        )
                    )
                    if need_image_token_mask:
                        cur_new_image_mask.append(
                            torch.ones(
                                cur_image_features.shape[0],
                                dtype=torch.bool,
                                device=cur_image_features.device,
                            )
                        )
            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]
            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)
            if need_image_token_mask:
                cur_new_image_mask = torch.cat(cur_new_image_mask)
            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)
            if need_image_token_mask:
                image_token_masks.append(cur_new_image_mask)
        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]
            if need_image_token_mask:
                image_token_masks = [x[:tokenizer_model_max_length] for x in image_token_masks]
        max_len = max((x.shape[0] for x in new_input_embeds))
        batch_size = len(new_input_embeds)
        new_input_embeds_padded = []
        new_labels_padded = torch.full(
            (batch_size, max_len),
            IGNORE_INDEX,
            dtype=new_labels[0].dtype,
            device=new_labels[0].device,
        )
        attention_mask = torch.zeros(
            (batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device
        )
        position_ids = torch.zeros(
            (batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device
        )
        if need_image_token_mask:
            image_token_mask_padded = torch.zeros(
                (batch_size, max_len), dtype=torch.bool, device=new_labels[0].device
            )
        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                            cur_new_embed,
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(
                        0, cur_len, dtype=position_ids.dtype, device=position_ids.device
                    )
                    if need_image_token_mask:
                        cur_mask = image_token_masks[i]
                        image_token_mask_padded[i, -cur_len:] = cur_mask
            else:
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            cur_new_embed,
                            torch.zeros(
                                (max_len - cur_len, cur_new_embed.shape[1]),
                                dtype=cur_new_embed.dtype,
                                device=cur_new_embed.device,
                            ),
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(
                        0, cur_len, dtype=position_ids.dtype, device=position_ids.device
                    )
                    if need_image_token_mask:
                        cur_mask = image_token_masks[i]
                        image_token_mask_padded[i, :cur_len] = cur_mask
        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)
        lm_dtype = self.language_model.get_input_embeddings().weight.dtype
        new_input_embeds = new_input_embeds.to(dtype=lm_dtype)
        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded
        fusion_attention_mask = None
        if need_image_token_mask:
            fusion_attention_mask = attention_mask
            if _labels is not None:
                prompt_only_mask = bool(getattr(self.connector, "fusion_prompt_only_mask", True))
                if prompt_only_mask:
                    before_answer = (
                        (new_labels_padded != IGNORE_INDEX) & attention_mask
                    ).long().cumsum(dim=1) == 0
                    fusion_attention_mask = (
                        fusion_attention_mask & (new_labels_padded == IGNORE_INDEX) & before_answer
                    )
        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)
        if _position_ids is None:
            position_ids = None
        if need_image_token_mask:
            self._memory_image_token_mask = image_token_mask_padded
            self._memory_image_counts = image_counts if use_layer_fusion else None
            self._encore_attention_mask = fusion_attention_mask
            self._memory_active = bool(use_layer_fusion)
        else:
            self._memory_image_token_mask = None
            self._memory_image_counts = None
            self._encore_attention_mask = None
            self._memory_active = False
        return (None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels)

    def _get_decoder_layers(self):
        lm = self.language_model
        decoder = None
        if hasattr(lm, "get_decoder"):
            try:
                decoder = lm.get_decoder()
            except Exception:
                decoder = None
        if decoder is None:
            decoder = getattr(lm, "model", lm)
        for attr in ("layers", "h", "blocks"):
            if hasattr(decoder, attr):
                layers = getattr(decoder, attr)
                if isinstance(layers, (list, nn.ModuleList)):
                    return layers
        return None

    def _clear_memory_hooks(self):
        handles = getattr(self, "_memory_hook_handles", [])
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._memory_hook_handles = []
        self._memory_hook_layers = set()
        self._memory_hook_owner_id = None

    def _make_memory_hook(self, layer_idx: int):

        def hook(module, inputs, output):
            return self._apply_memory_layer_fusion(
                layer_idx, output, hook_module=module, hook_inputs=inputs
            )

        return hook

    def _apply_memory_layer_fusion(
        self, layer_idx: int, output, hook_module=None, hook_inputs=None
    ):
        if not getattr(self.connector, "supports_layer_fusion", False):
            return output
        if not getattr(self, "_memory_active", False):
            return output
        hidden_states = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(hidden_states):
            return output
        extra_kwargs = {}
        if getattr(self.connector, "supports_attention_entropy", False):
            pre_layer_hidden_states = None
            if (
                isinstance(hook_inputs, (tuple, list))
                and len(hook_inputs) > 0
                and torch.is_tensor(hook_inputs[0])
            ):
                pre_layer_hidden_states = hook_inputs[0]
            extra_kwargs = {
                "layer_module": hook_module,
                "pre_layer_hidden_states": pre_layer_hidden_states,
            }
        if getattr(self.connector, "supports_null_image_mask", False):
            updated = self.connector.apply_layer_fusion(
                layer_idx,
                hidden_states,
                getattr(self, "_memory_image_token_mask", None),
                getattr(self, "_memory_vision_features", None),
                getattr(self, "_memory_image_counts", None),
                attention_mask=getattr(self, "_encore_attention_mask", None),
                null_image_mask=getattr(self, "_encore_null_image_mask", None),
                **extra_kwargs,
            )
        else:
            updated = self.connector.apply_layer_fusion(
                layer_idx,
                hidden_states,
                getattr(self, "_memory_image_token_mask", None),
                getattr(self, "_memory_vision_features", None),
                getattr(self, "_memory_image_counts", None),
                attention_mask=getattr(self, "_encore_attention_mask", None),
                **extra_kwargs,
            )
        if updated is hidden_states:
            return output
        if isinstance(output, tuple):
            return (updated,) + output[1:]
        return updated

    def _setup_memory_hooks(self):
        owner_id = id(self.language_model)
        if getattr(self, "_memory_hook_owner_id", None) == owner_id:
            return
        self._clear_memory_hooks()
        if not getattr(self.connector, "supports_layer_fusion", False):
            return
        if bool(getattr(self.connector, "supports_pre_mlp_layer_fusion", False)):
            return
        if bool(getattr(self.connector, "supports_pre_attn_layer_fusion", False)):
            return
        layers = self._get_decoder_layers()
        if layers is None:
            return
        if hasattr(self.connector, "resolve_inject_layers_for_model"):
            self.connector.resolve_inject_layers_for_model(len(layers))
        inject_layers = getattr(self.connector, "inject_layers", []) or []
        if not inject_layers:
            return
        seen_inject_layers = set()
        for layer_idx in inject_layers:
            layer_idx = int(layer_idx)
            if layer_idx in seen_inject_layers:
                continue
            seen_inject_layers.add(layer_idx)
            if 0 <= int(layer_idx) < len(layers):
                if int(layer_idx) in self._memory_hook_layers:
                    continue
                handle = layers[int(layer_idx)].register_forward_hook(
                    self._make_memory_hook(int(layer_idx))
                )
                self._memory_hook_handles.append(handle)
                self._memory_hook_layers.add(int(layer_idx))
        self._memory_hook_owner_id = owner_id

    def load_llm(self, **kwargs):
        language_model_name = get_value_from_kwargs(kwargs, "model_name_or_path")
        pretrained_llm_path = get_value_from_kwargs(kwargs, "pretrained_llm_path")
        if pretrained_llm_path is not None:
            language_model_name = pretrained_llm_path
        if language_model_name is not None:
            self.language_model = self.language_model.from_pretrained(language_model_name, **kwargs)
        print("loading language model from ", language_model_name)
        self.language_model.requires_grad_(False)
        self._setup_memory_hooks()
        self.config.text_config.torch_dtype = kwargs.get("torch_dtype", None)
        self.config.pad_token = getattr(self.tokenizer, "pad_token", None)
        self.config.pad_token_id = getattr(self.tokenizer, "pad_token_id", None)

    def load_vision_tower(self, **kwargs):
        vision_tower_name = get_value_from_kwargs(kwargs, "model_name_or_path")
        self.vision_tower.load_model(vision_tower_name, **kwargs)

    def load_connector(self, **kwargs):
        self.connector.load_model(**kwargs)
