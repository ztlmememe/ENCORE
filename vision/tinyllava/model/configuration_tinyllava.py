from transformers import PretrainedConfig, LlavaConfig
from transformers import CONFIG_MAPPING
from transformers import AutoConfig
from tinyllava.utils.constants import *


class TinyLlavaConfig(PretrainedConfig):
    model_type = "tinyllava"

    def __init__(
        self,
        llm_model_name_or_path="",
        tokenizer_name_or_path=None,
        vision_model_name_or_path="",
        vision_model_name_or_path2="",
        connector_type=None,
        text_config=None,
        hidden_size=2048,
        vocab_size=32000,
        ignore_index=-100,
        image_token_index=32000,
        pad_token=None,
        pad_token_id=None,
        tokenizer_padding_side="right",
        tokenizer_model_max_length=2048,
        vision_config=None,
        vision_hidden_size=None,
        vision_feature_layer=-2,
        vision_feature_select_strategy="patch",
        image_aspect_ratio="square",
        resampler_hidden_size=None,
        num_queries=None,
        num_resampler_layers=None,
        encore_fusion_layers=None,
        encore_gamma_init=None,
        encore_use_self_attn=None,
        encore_mlp_ratio=None,
        encore_dropout=None,
        encore_res_scale=None,
        encore_gate_type=None,
        encore_gate_channelwise=None,
        encore_gate_mlp_ratio=None,
        encore_embed_fusion=None,
        encore_inject_layers=None,
        encore_gamma_type=None,
        encore_gamma_channelwise=None,
        encore_share_fusion=None,
        encore_context_type=None,
        encore_gate_bias_init=None,
        encore_gate_bias_init_embed=None,
        encore_gate_bias_init_layer=None,
        extractor_query_inject_type=None,
        extractor_embed_use_ffn=None,
        extractor_embed_ffn_ratio=None,
        extractor_embed_num_heads=None,
        extractor_gate_init=None,
        extractor_gate_channelwise=None,
        extractor_low_rank=None,
        compressor_query_inject_type=None,
        compressor_embed_use_ffn=None,
        compressor_embed_ffn_ratio=None,
        compressor_embed_num_heads=None,
        compressor_gate_init=None,
        compressor_gate_channelwise=None,
        compressor_low_rank=None,
        recovery_route_layers=None,
        recovery_gate_init=None,
        recovery_num_heads=None,
        recovery_attn_dropout=None,
        recovery_inject_target=None,
        recovery_gate_mode=None,
        encore_gate_tau=None,
        encore_gate_slope=None,
        encore_gamma_max=None,
        encore_gate_gamma_min=None,
        encore_gate_use_zscore=None,
        encore_gate_sigma_default=None,
        encore_gate_sigma_floor=None,
        encore_gate_entropy_ema=None,
        encore_gate_entropy_ema_decay=None,
        encore_gate_warmup_steps=None,
        encore_norm_cap_eps=None,
        encore_delta_orth=None,
        conditioning_layer_metrics_json=None,
        conditioning_layer_top_m=None,
        conditioning_layer_min=None,
        conditioning_layer_max=None,
        conditioning_exclude_last_n=None,
        conditioning_auto_layer_select=None,
        conditioning_gate_tau=None,
        conditioning_gate_slope=None,
        conditioning_gamma_max=None,
        conditioning_gate_gamma_min=None,
        conditioning_gate_use_zscore=None,
        conditioning_gate_sigma_default=None,
        conditioning_gate_sigma_floor=None,
        conditioning_gate_entropy_ema=None,
        conditioning_gate_entropy_ema_decay=None,
        conditioning_gate_warmup_steps=None,
        conditioning_norm_cap_eps=None,
        conditioning_instr_mix_alpha=None,
        conditioning_delta_rank=None,
        conditioning_aux_mode=None,
        conditioning_aux_weight=None,
        conditioning_warmstart_mode=None,
        conditioning_phase2_unfreeze_embed_tail=None,
        conditioning_train_embed_extractor=None,
        conditioning_metric_ema_decay=None,
        encore_text_only_query_position="front",
        encore_text_only_mode="pseudo",
        use_cache=False,
        cache_dir=None,
        tokenizer_use_fast=False,
        tune_type_llm="frozen",
        tune_type_connector="frozen",
        tune_type_vision_tower="frozen",
        tune_vision_tower_from_layer=-1,
        **kwargs,
    ):
        self.llm_model_name_or_path = llm_model_name_or_path
        self.tokenizer_name_or_path = tokenizer_name_or_path or self.llm_model_name_or_path
        self.vision_model_name_or_path = vision_model_name_or_path
        self.vision_model_name_or_path2 = vision_model_name_or_path2
        self.connector_type = connector_type
        self.tune_type_llm = tune_type_llm
        self.tune_type_connector = tune_type_connector
        self.tune_type_vision_tower = tune_type_vision_tower
        self.tune_vision_tower_from_layer = tune_vision_tower_from_layer
        self.ignore_index = IGNORE_INDEX
        self.image_token_index = IMAGE_TOKEN_INDEX
        self.pad_token = pad_token
        self.pad_token_id = pad_token_id
        self.tokenizer_padding_side = tokenizer_padding_side
        self.tokenizer_model_max_length = tokenizer_model_max_length
        self.vision_feature_layer = vision_feature_layer
        self.vision_feature_select_strategy = vision_feature_select_strategy
        self.image_aspect_ratio = image_aspect_ratio
        self.resampler_hidden_size = resampler_hidden_size
        self.num_queries = num_queries
        self.num_resampler_layers = num_resampler_layers
        self.encore_fusion_layers = encore_fusion_layers
        self.encore_gamma_init = encore_gamma_init
        self.encore_use_self_attn = encore_use_self_attn
        self.encore_mlp_ratio = encore_mlp_ratio
        self.encore_dropout = encore_dropout
        self.encore_res_scale = encore_res_scale
        self.encore_gate_type = encore_gate_type
        self.encore_gate_channelwise = encore_gate_channelwise
        self.encore_gate_mlp_ratio = encore_gate_mlp_ratio
        self.encore_embed_fusion = encore_embed_fusion
        self.encore_inject_layers = encore_inject_layers
        self.encore_gamma_type = encore_gamma_type
        self.encore_gamma_channelwise = encore_gamma_channelwise
        self.encore_share_fusion = encore_share_fusion
        self.encore_context_type = encore_context_type
        self.encore_gate_bias_init = encore_gate_bias_init
        self.encore_gate_bias_init_embed = encore_gate_bias_init_embed
        self.encore_gate_bias_init_layer = encore_gate_bias_init_layer
        self.extractor_query_inject_type = extractor_query_inject_type
        self.extractor_embed_use_ffn = extractor_embed_use_ffn
        self.extractor_embed_ffn_ratio = extractor_embed_ffn_ratio
        self.extractor_embed_num_heads = extractor_embed_num_heads
        self.extractor_gate_init = extractor_gate_init
        self.extractor_gate_channelwise = extractor_gate_channelwise
        self.extractor_low_rank = extractor_low_rank
        self.compressor_query_inject_type = (
            compressor_query_inject_type
            if compressor_query_inject_type is not None
            else extractor_query_inject_type
        )
        self.compressor_embed_use_ffn = (
            compressor_embed_use_ffn
            if compressor_embed_use_ffn is not None
            else extractor_embed_use_ffn
        )
        self.compressor_embed_ffn_ratio = (
            compressor_embed_ffn_ratio
            if compressor_embed_ffn_ratio is not None
            else extractor_embed_ffn_ratio
        )
        self.compressor_embed_num_heads = (
            compressor_embed_num_heads
            if compressor_embed_num_heads is not None
            else extractor_embed_num_heads
        )
        self.compressor_gate_init = (
            compressor_gate_init if compressor_gate_init is not None else extractor_gate_init
        )
        self.compressor_gate_channelwise = (
            compressor_gate_channelwise
            if compressor_gate_channelwise is not None
            else extractor_gate_channelwise
        )
        self.compressor_low_rank = (
            compressor_low_rank if compressor_low_rank is not None else extractor_low_rank
        )
        self.recovery_route_layers = recovery_route_layers
        self.recovery_gate_init = recovery_gate_init
        self.recovery_num_heads = recovery_num_heads
        self.recovery_attn_dropout = recovery_attn_dropout
        self.recovery_inject_target = recovery_inject_target
        self.recovery_gate_mode = recovery_gate_mode
        self.encore_gate_tau = encore_gate_tau
        self.encore_gate_slope = encore_gate_slope
        self.encore_gamma_max = encore_gamma_max
        self.encore_gate_gamma_min = encore_gate_gamma_min
        self.encore_gate_use_zscore = encore_gate_use_zscore
        self.encore_gate_sigma_default = encore_gate_sigma_default
        self.encore_gate_sigma_floor = encore_gate_sigma_floor
        self.encore_gate_entropy_ema = encore_gate_entropy_ema
        self.encore_gate_entropy_ema_decay = encore_gate_entropy_ema_decay
        self.encore_gate_warmup_steps = encore_gate_warmup_steps
        self.encore_norm_cap_eps = encore_norm_cap_eps
        self.encore_delta_orth = encore_delta_orth
        self.conditioning_layer_metrics_json = conditioning_layer_metrics_json
        self.conditioning_layer_top_m = conditioning_layer_top_m
        self.conditioning_layer_min = conditioning_layer_min
        self.conditioning_layer_max = conditioning_layer_max
        self.conditioning_exclude_last_n = conditioning_exclude_last_n
        self.conditioning_auto_layer_select = conditioning_auto_layer_select
        self.conditioning_gate_tau = conditioning_gate_tau
        self.conditioning_gate_slope = conditioning_gate_slope
        self.conditioning_gamma_max = conditioning_gamma_max
        self.conditioning_gate_gamma_min = conditioning_gate_gamma_min
        self.conditioning_gate_use_zscore = conditioning_gate_use_zscore
        self.conditioning_gate_sigma_default = conditioning_gate_sigma_default
        self.conditioning_gate_sigma_floor = conditioning_gate_sigma_floor
        self.conditioning_gate_entropy_ema = conditioning_gate_entropy_ema
        self.conditioning_gate_entropy_ema_decay = conditioning_gate_entropy_ema_decay
        self.conditioning_gate_warmup_steps = conditioning_gate_warmup_steps
        self.conditioning_norm_cap_eps = conditioning_norm_cap_eps
        self.conditioning_instr_mix_alpha = conditioning_instr_mix_alpha
        self.conditioning_delta_rank = conditioning_delta_rank
        self.conditioning_aux_mode = conditioning_aux_mode
        self.conditioning_aux_weight = conditioning_aux_weight
        self.conditioning_warmstart_mode = conditioning_warmstart_mode
        self.conditioning_phase2_unfreeze_embed_tail = conditioning_phase2_unfreeze_embed_tail
        self.conditioning_train_embed_extractor = conditioning_train_embed_extractor
        self.conditioning_metric_ema_decay = conditioning_metric_ema_decay
        self.encore_text_only_query_position = encore_text_only_query_position
        self.encore_text_only_mode = encore_text_only_mode
        self.use_cache = use_cache
        self.cache_dir = cache_dir
        self.tokenizer_use_fast = tokenizer_use_fast
        self._load_text_config(text_config)
        self._load_vision_config(vision_config)
        super().__init__(**kwargs)

    def load_from_config(self, config):
        self.llm_model_name_or_path = getattr(config, "model_name_or_path", "")
        self.tokenizer_name_or_path = (
            getattr(config, "tokenizer_name_or_path", None) or self.llm_model_name_or_path
        )
        self.vision_model_name_or_path = getattr(config, "vision_tower", "")
        self.vision_model_name_or_path2 = getattr(config, "vision_tower2", "")
        self.connector_type = getattr(config, "connector_type", None)
        self.tune_type_llm = getattr(config, "tune_type_llm", self.tune_type_llm)
        self.tune_type_connector = getattr(config, "tune_type_connector", self.tune_type_connector)
        self.tune_type_vision_tower = getattr(
            config, "tune_type_vision_tower", self.tune_type_vision_tower
        )
        self.tune_vision_tower_from_layer = getattr(
            config, "tune_vision_tower_from_layer", self.tune_vision_tower_from_layer
        )
        self.vision_feature_layer = getattr(config, "mm_vision_select_layer", -2)
        self.vision_feature_select_strategy = getattr(config, "mm_vision_select_feature", "patch")
        self.image_aspect_ratio = getattr(config, "image_aspect_ratio", "pad")
        self.resampler_hidden_size = getattr(config, "resampler_hidden_size", None)
        self.num_queries = getattr(config, "num_queries", None)
        self.num_resampler_layers = getattr(config, "num_resampler_layers", None)
        self.encore_fusion_layers = getattr(config, "encore_fusion_layers", None)
        self.encore_gamma_init = getattr(config, "encore_gamma_init", None)
        self.encore_use_self_attn = getattr(config, "encore_use_self_attn", None)
        self.encore_mlp_ratio = getattr(config, "encore_mlp_ratio", None)
        self.encore_dropout = getattr(config, "encore_dropout", None)
        self.encore_res_scale = getattr(config, "encore_res_scale", None)
        self.encore_gate_type = getattr(config, "encore_gate_type", None)
        self.encore_gate_channelwise = getattr(config, "encore_gate_channelwise", None)
        self.encore_gate_mlp_ratio = getattr(config, "encore_gate_mlp_ratio", None)
        self.encore_embed_fusion = getattr(config, "encore_embed_fusion", None)
        self.encore_inject_layers = getattr(config, "encore_inject_layers", None)
        self.encore_gamma_type = getattr(config, "encore_gamma_type", None)
        self.encore_gamma_channelwise = getattr(config, "encore_gamma_channelwise", None)
        self.encore_share_fusion = getattr(config, "encore_share_fusion", None)
        self.encore_context_type = getattr(config, "encore_context_type", None)
        self.encore_gate_bias_init = getattr(config, "encore_gate_bias_init", None)
        self.encore_gate_bias_init_embed = getattr(config, "encore_gate_bias_init_embed", None)
        self.encore_gate_bias_init_layer = getattr(config, "encore_gate_bias_init_layer", None)
        self.extractor_query_inject_type = getattr(config, "extractor_query_inject_type", None)
        self.extractor_embed_use_ffn = getattr(config, "extractor_embed_use_ffn", None)
        self.extractor_embed_ffn_ratio = getattr(config, "extractor_embed_ffn_ratio", None)
        self.extractor_embed_num_heads = getattr(config, "extractor_embed_num_heads", None)
        self.extractor_gate_init = getattr(config, "extractor_gate_init", None)
        self.extractor_gate_channelwise = getattr(config, "extractor_gate_channelwise", None)
        self.extractor_low_rank = getattr(config, "extractor_low_rank", None)
        self.compressor_query_inject_type = getattr(
            config, "compressor_query_inject_type", self.extractor_query_inject_type
        )
        self.compressor_embed_use_ffn = getattr(
            config, "compressor_embed_use_ffn", self.extractor_embed_use_ffn
        )
        self.compressor_embed_ffn_ratio = getattr(
            config, "compressor_embed_ffn_ratio", self.extractor_embed_ffn_ratio
        )
        self.compressor_embed_num_heads = getattr(
            config, "compressor_embed_num_heads", self.extractor_embed_num_heads
        )
        self.compressor_gate_init = getattr(
            config, "compressor_gate_init", self.extractor_gate_init
        )
        self.compressor_gate_channelwise = getattr(
            config, "compressor_gate_channelwise", self.extractor_gate_channelwise
        )
        self.compressor_low_rank = getattr(config, "compressor_low_rank", self.extractor_low_rank)
        self.recovery_route_layers = getattr(config, "recovery_route_layers", None)
        self.recovery_gate_init = getattr(config, "recovery_gate_init", None)
        self.recovery_num_heads = getattr(config, "recovery_num_heads", None)
        self.recovery_attn_dropout = getattr(config, "recovery_attn_dropout", None)
        self.recovery_inject_target = getattr(config, "recovery_inject_target", None)
        self.recovery_gate_mode = getattr(config, "recovery_gate_mode", None)
        self.encore_gate_tau = getattr(config, "encore_gate_tau", None)
        self.encore_gate_slope = getattr(config, "encore_gate_slope", None)
        self.encore_gamma_max = getattr(config, "encore_gamma_max", None)
        self.encore_gate_gamma_min = getattr(config, "encore_gate_gamma_min", None)
        self.encore_gate_use_zscore = getattr(config, "encore_gate_use_zscore", None)
        self.encore_gate_sigma_default = getattr(config, "encore_gate_sigma_default", None)
        self.encore_gate_sigma_floor = getattr(config, "encore_gate_sigma_floor", None)
        self.encore_gate_entropy_ema = getattr(config, "encore_gate_entropy_ema", None)
        self.encore_gate_entropy_ema_decay = getattr(config, "encore_gate_entropy_ema_decay", None)
        self.encore_gate_warmup_steps = getattr(config, "encore_gate_warmup_steps", None)
        self.encore_norm_cap_eps = getattr(config, "encore_norm_cap_eps", None)
        self.encore_delta_orth = getattr(config, "encore_delta_orth", None)
        self.conditioning_layer_metrics_json = getattr(
            config, "conditioning_layer_metrics_json", None
        )
        self.conditioning_layer_top_m = getattr(config, "conditioning_layer_top_m", None)
        self.conditioning_layer_min = getattr(config, "conditioning_layer_min", None)
        self.conditioning_layer_max = getattr(config, "conditioning_layer_max", None)
        self.conditioning_exclude_last_n = getattr(config, "conditioning_exclude_last_n", None)
        self.conditioning_auto_layer_select = getattr(
            config, "conditioning_auto_layer_select", None
        )
        self.conditioning_gate_tau = getattr(config, "conditioning_gate_tau", None)
        self.conditioning_gate_slope = getattr(config, "conditioning_gate_slope", None)
        self.conditioning_gamma_max = getattr(config, "conditioning_gamma_max", None)
        self.conditioning_gate_gamma_min = getattr(config, "conditioning_gate_gamma_min", None)
        self.conditioning_gate_use_zscore = getattr(config, "conditioning_gate_use_zscore", None)
        self.conditioning_gate_sigma_default = getattr(
            config, "conditioning_gate_sigma_default", None
        )
        self.conditioning_gate_sigma_floor = getattr(config, "conditioning_gate_sigma_floor", None)
        self.conditioning_gate_entropy_ema = getattr(config, "conditioning_gate_entropy_ema", None)
        self.conditioning_gate_entropy_ema_decay = getattr(
            config, "conditioning_gate_entropy_ema_decay", None
        )
        self.conditioning_gate_warmup_steps = getattr(
            config, "conditioning_gate_warmup_steps", None
        )
        self.conditioning_norm_cap_eps = getattr(config, "conditioning_norm_cap_eps", None)
        self.conditioning_instr_mix_alpha = getattr(config, "conditioning_instr_mix_alpha", None)
        self.conditioning_delta_rank = getattr(config, "conditioning_delta_rank", None)
        self.conditioning_aux_mode = getattr(config, "conditioning_aux_mode", None)
        self.conditioning_aux_weight = getattr(config, "conditioning_aux_weight", None)
        self.conditioning_warmstart_mode = getattr(config, "conditioning_warmstart_mode", None)
        self.conditioning_phase2_unfreeze_embed_tail = getattr(
            config, "conditioning_phase2_unfreeze_embed_tail", None
        )
        self.conditioning_train_embed_extractor = getattr(
            config, "conditioning_train_embed_extractor", None
        )
        self.conditioning_metric_ema_decay = getattr(config, "conditioning_metric_ema_decay", None)
        self.encore_text_only_query_position = getattr(
            config, "encore_text_only_query_position", "front"
        )
        self.encore_text_only_mode = getattr(config, "encore_text_only_mode", "pseudo")
        self.cache_dir = getattr(config, "cache_dir", None)
        self.tokenizer_use_fast = getattr(config, "tokenizer_use_fast", False)
        self.tokenizer_model_max_length = getattr(config, "model_max_length", 2048)
        self.tokenizer_padding_side = getattr(config, "tokenizer_padding_side", "right")
        self._load_text_config()
        self._load_vision_config()

    def _load_text_config(self, text_config=None):
        if self.llm_model_name_or_path is None or self.llm_model_name_or_path == "":
            self.text_config = CONFIG_MAPPING["llama"]()
        else:
            self.text_config = AutoConfig.from_pretrained(
                self.llm_model_name_or_path, trust_remote_code=True
            )
            if text_config is not None:
                self.text_config = self.text_config.from_dict(text_config)
        self.hidden_size = getattr(
            self.text_config, "hidden_size", getattr(self.text_config, "model_dim", None)
        )
        self.vocab_size = getattr(self.text_config, "vocab_size", None)

    def _load_vision_config(self, vision_config=None):
        if self.vision_model_name_or_path is None or self.vision_model_name_or_path == "":
            self.vision_config = CONFIG_MAPPING["clip_vision_model"](
                intermediate_size=4096,
                hidden_size=1024,
                patch_size=14,
                image_size=336,
                num_hidden_layers=24,
                num_attention_heads=16,
                vocab_size=32000,
                projection_dim=768,
            )
        else:
            self.vision_config = AutoConfig.from_pretrained(
                self.vision_model_name_or_path.split(":")[-1]
            )
            self.vision_config = getattr(self.vision_config, "vision_config", self.vision_config)
            if vision_config is not None:
                self.vision_config = self.vision_config.from_dict(vision_config)
        self.vision_config.model_name_or_path = self.vision_model_name_or_path.split(":")[-1]
        self.vision_config.model_name_or_path2 = self.vision_model_name_or_path2.split(":")[-1]
        self.vision_hidden_size = getattr(self.vision_config, "hidden_size", None)
