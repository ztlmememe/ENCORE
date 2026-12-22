import logging
import random
import re
import torch
from torch.cuda.amp import autocast as autocast
import torch.nn as nn
import torch.nn.functional as F
from pipeline.common.registry import registry
from pipeline.models.utils import disabled_train, Mlp
from pipeline.models.modeling_llama import LlamaForCausalLM
from transformers import LlamaTokenizer
from pipeline.models.gnn import GNN, GNN_graphpred
import contextlib
from pipeline.models.base_model import BaseModel
from transformers import StoppingCriteria, StoppingCriteriaList
from pipeline.models.image_mol import ImageMol
from peft import LoraConfig, get_peft_model, LoraModel
from pipeline.models.encore import EncoreAdapter
from pipeline.models.light_qformer import LightQFormer


class StoppingCriteriaSub(StoppingCriteria):
    def __init__(self, stops=[], encounters=1):
        super().__init__()
        self.stops = stops

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        for stop in self.stops:
            if torch.all(stop == input_ids[0][-len(stop) :]).item():
                return True
        return False


def _as_bool(value, default=False):
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


@registry.register_model("drugchat")
class DrugChat(BaseModel):
    """
    GNN GPT-LLAMA model.
    """

    PRETRAINED_MODEL_CONFIG_DICT = {"pretrain_vicuna": "configs/models/drugchat.yaml"}

    def __init__(
        self,
        vit_model="eva_clip_g",
        gnn_ckpt=None,
        image_mol_ckpt=None,
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_image_mol=True,
        freeze_gnn=True,
        num_query_token=32,
        llama_model="",
        prompt_path="",
        prompt_template="",
        max_txt_len=32,
        end_sym="\n",
        low_resource=False,
        device_8bit=0,
        use_graph_agg=True,
        encoder_names=["gnn"],
        feat_dims=None,
        prompt_tuning=0,
        use_mlp=False,
        lora_rank=0,
        freeze_llm=True,
        encore_enable=False,
        num_queries=128,
        encore_dropout=0.1,
        encore_embed_fusion=True,
        encore_use_self_attn=True,
        compressor_query_inject_type="low_rank",
        compressor_embed_use_ffn=True,
        compressor_embed_ffn_ratio=4.0,
        compressor_gate_init=-4.0,
        compressor_gate_channelwise=True,
        compressor_low_rank=64,
        recovery_route_layers="16",
        recovery_gate_init=0.001,
        recovery_num_heads=8,
        recovery_attn_dropout=0.0,
        recovery_gate_mode="per_channel",
        encore_gate_tau=0.18,
        encore_gate_slope=8.0,
        encore_gamma_max=0.1,
        encore_gate_gamma_min=0.0,
        encore_gate_use_zscore=False,
        encore_gate_sigma_default=0.001,
        encore_gate_sigma_floor=0.0001,
        encore_gate_entropy_ema=False,
        encore_gate_entropy_ema_decay=0.9,
        encore_gate_warmup_steps=1200,
        encore_norm_cap_eps=0.1,
        encore_delta_orth=False,
        light_qformer_enable=False,
        light_qformer_num_layers=2,
        light_qformer_num_heads=None,
        light_qformer_mlp_ratio=4.0,
        light_qformer_dropout=0.1,
        light_qformer_res_scale=0.5,
    ):
        super().__init__()
        self.low_resource = low_resource
        self.encoder_names = encoder_names
        self.feat_dims = feat_dims
        if "gnn" in self.encoder_names:
            self.use_graph_agg = use_graph_agg
            self.create_gnn(gnn_ckpt, freeze_gnn)
        if "image_mol" in self.encoder_names:
            self.create_image_mol(image_mol_ckpt, freeze_image_mol)
        self.ln_vision = nn.Identity()
        print("Loading LLAMA")
        self.llama_tokenizer = LlamaTokenizer.from_pretrained(llama_model, use_fast=False)
        self.llama_tokenizer.pad_token = self.llama_tokenizer.eos_token
        self.token_dtype = self.llama_tokenizer(
            "foo",
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=max_txt_len,
            add_special_tokens=False,
        ).input_ids.dtype
        if self.low_resource:
            if not freeze_llm:
                raise ValueError(
                    "low_resource=True (8-bit load) does not support full LLM finetuning. Set freeze_llm=True or disable low_resource."
                )
            self.llama_model = LlamaForCausalLM.from_pretrained(
                llama_model,
                torch_dtype=torch.float16,
                load_in_8bit=True,
                device_map={"": device_8bit},
            )
        else:
            self.llama_model = LlamaForCausalLM.from_pretrained(
                llama_model, torch_dtype=torch.float16
            )
        if freeze_llm:
            for name, param in self.llama_model.named_parameters():
                param.requires_grad = False
        else:
            for name, param in self.llama_model.named_parameters():
                param.requires_grad = True
        print("Loading LLAMA Done")

        def get_projector(indim, outdim):
            if use_mlp:
                return Mlp(indim, outdim, outdim)
            else:
                return nn.Linear(indim, outdim)

        if self.feat_dims is not None:
            self.llama_proj = nn.ModuleDict()
            for kk, dim in self.feat_dims.items():
                self.llama_proj.add_module(
                    kk, get_projector(dim, self.llama_model.config.hidden_size)
                )
        else:
            self.llama_proj = get_projector(
                self.encoder_out_dim, self.llama_model.config.hidden_size
            )
        self.lora_rank = lora_rank
        if lora_rank:
            config = LoraConfig(
                r=lora_rank,
                lora_alpha=16,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
            )
            self.llama_model = get_peft_model(self.llama_model, config)
            self.llama_model.print_trainable_parameters()
        self.encore = None
        self.light_qformer = None
        self._route_mem = None
        self._route_mem_mask = None
        self.light_qformer_feature_key = "feat"
        self.encore_feature_key = "feat"
        self._last_encore_metrics = {}
        if _as_bool(encore_enable, False) and _as_bool(light_qformer_enable, False):
            raise ValueError("encore and light_qformer baselines are mutually exclusive.")
        if _as_bool(light_qformer_enable, False):
            if self.feat_dims is not None:
                if "graph_feat" in self.feat_dims:
                    self.light_qformer_feature_key = "graph_feat"
                else:
                    self.light_qformer_feature_key = next(iter(self.feat_dims.keys()))
                vision_hidden_size = int(self.feat_dims[self.light_qformer_feature_key])
            else:
                vision_hidden_size = int(self.encoder_out_dim)
            self.light_qformer = LightQFormer(
                num_queries=int(num_queries),
                hidden_size=int(getattr(self.llama_model.config, "hidden_size", 4096)),
                num_heads=light_qformer_num_heads,
                num_layers=int(light_qformer_num_layers),
                mlp_ratio=float(light_qformer_mlp_ratio),
                dropout=float(light_qformer_dropout),
                kv_input_dim=vision_hidden_size,
                res_scale=float(light_qformer_res_scale),
            )
            if isinstance(self.llama_proj, nn.Module):
                for p in self.llama_proj.parameters():
                    p.requires_grad = False
        if _as_bool(encore_enable, False):
            if self.feat_dims is not None and len(self.feat_dims) > 1:
                raise ValueError(
                    f"encore currently supports one projected feature stream. Got feat_dims keys: {list(self.feat_dims.keys())}"
                )
            if self.feat_dims is not None:
                if "graph_feat" in self.feat_dims:
                    self.encore_feature_key = "graph_feat"
                else:
                    self.encore_feature_key = next(iter(self.feat_dims.keys()))
                vision_hidden_size = int(self.feat_dims[self.encore_feature_key])
            else:
                vision_hidden_size = int(self.encoder_out_dim)
            num_hidden_layers = int(getattr(self.llama_model.config, "num_hidden_layers", 32))
            text_hidden_size = int(getattr(self.llama_model.config, "hidden_size", 4096))
            self.encore = EncoreAdapter(
                vision_hidden_size=vision_hidden_size,
                llama_hidden_size=text_hidden_size,
                text_hidden_size=text_hidden_size,
                num_hidden_layers=num_hidden_layers,
                num_queries=int(num_queries),
                encore_dropout=float(encore_dropout),
                encore_embed_fusion=_as_bool(encore_embed_fusion, True),
                encore_use_self_attn=_as_bool(encore_use_self_attn, True),
                compressor_query_inject_type=str(compressor_query_inject_type),
                compressor_embed_use_ffn=_as_bool(compressor_embed_use_ffn, True),
                compressor_embed_ffn_ratio=float(compressor_embed_ffn_ratio),
                compressor_gate_init=float(compressor_gate_init),
                compressor_gate_channelwise=_as_bool(compressor_gate_channelwise, True),
                compressor_low_rank=int(compressor_low_rank),
                recovery_route_layers=str(recovery_route_layers),
                recovery_gate_init=float(recovery_gate_init),
                recovery_num_heads=int(recovery_num_heads)
                if recovery_num_heads is not None
                else None,
                recovery_attn_dropout=float(recovery_attn_dropout),
                recovery_gate_mode=str(recovery_gate_mode),
                encore_gate_tau=float(encore_gate_tau),
                encore_gate_slope=float(encore_gate_slope),
                encore_gamma_max=float(encore_gamma_max),
                encore_gate_gamma_min=float(encore_gate_gamma_min),
                encore_gate_use_zscore=_as_bool(encore_gate_use_zscore, False),
                encore_gate_sigma_default=float(encore_gate_sigma_default),
                encore_gate_sigma_floor=float(encore_gate_sigma_floor),
                encore_gate_entropy_ema=_as_bool(encore_gate_entropy_ema, False),
                encore_gate_entropy_ema_decay=float(encore_gate_entropy_ema_decay),
                encore_gate_warmup_steps=int(encore_gate_warmup_steps),
                encore_norm_cap_eps=float(encore_norm_cap_eps),
                encore_delta_orth=_as_bool(encore_delta_orth, False),
            )
            print(
                f"Enabled ENCORE: feature={self.encore_feature_key}, route_layers={recovery_route_layers}"
            )
            if isinstance(self.llama_proj, nn.Module):
                for p in self.llama_proj.parameters():
                    p.requires_grad = False
        if prompt_tuning:
            self.register_parameter(
                "soft_prompt",
                nn.Parameter(torch.randn(1, prompt_tuning, self.llama_model.config.hidden_size)),
            )
            nn.init.uniform_(self.soft_prompt, -0.5, 0.5)
        else:
            self.soft_prompt = None
        self.max_txt_len = max_txt_len
        self.end_sym = end_sym
        if prompt_path:
            with open(prompt_path, "r") as f:
                raw_prompts = f.read().splitlines()
            filted_prompts = [
                raw_prompt for raw_prompt in raw_prompts if "<compoundHere>" in raw_prompt
            ]
            self.prompt_list = [prompt_template.format(p) for p in filted_prompts]
            print("Load {} training prompts".format(len(self.prompt_list)))
            print("Prompt Example \n{}".format(random.choice(self.prompt_list)))
        else:
            self.prompt_list = []

    def llama_embed_tokens(self, *args):
        """
        Return token embeddings for both plain and PEFT-wrapped LLaMA models.
        """
        if hasattr(self.llama_model, "get_input_embeddings"):
            embed_tokens = self.llama_model.get_input_embeddings()
            if embed_tokens is not None:
                return embed_tokens(*args)
        if hasattr(self.llama_model, "base_model"):
            base = getattr(self.llama_model.base_model, "model", None)
            if base is not None:
                if hasattr(base, "embed_tokens"):
                    return base.embed_tokens(*args)
                if hasattr(base, "model") and hasattr(base.model, "embed_tokens"):
                    return base.model.embed_tokens(*args)
        if hasattr(self.llama_model, "model") and hasattr(self.llama_model.model, "embed_tokens"):
            return self.llama_model.model.embed_tokens(*args)
        raise AttributeError("Cannot find llama embed_tokens in current model wrapper.")

    def _llama_backbone(self):
        if hasattr(self.llama_model, "base_model"):
            base = getattr(self.llama_model.base_model, "model", None)
            if base is not None:
                if hasattr(base, "model"):
                    return base.model
                return base
        if hasattr(self.llama_model, "model"):
            return self.llama_model.model
        raise AttributeError("Cannot find LLaMA backbone model in current wrapper.")

    def _active_fusion_adapter(self):
        return self.encore

    def _set_encore_context(
        self, image_token_mask=None, vision_features=None, route_attention_mask=None
    ):
        adapter = self._active_fusion_adapter()
        if adapter is None:
            return
        backbone = self._llama_backbone()
        backbone.encore_image_token_mask = image_token_mask
        backbone.encore_route_attention_mask = route_attention_mask
        if adapter is not None:
            backbone.encore_adapter = adapter
            backbone.encore_vision_features = vision_features

    def _clear_encore_context(self):
        adapter = self._active_fusion_adapter()
        if adapter is None:
            return
        backbone = self._llama_backbone()
        backbone.encore_image_token_mask = None
        backbone.encore_route_attention_mask = None
        if adapter is not None:
            backbone.encore_vision_features = None

    def _compute_instruction_embedding(self, samples, device):
        if self.encore is None:
            return None
        if "question" not in samples:
            return None
        questions = samples.get("question")
        if not isinstance(questions, (list, tuple)) or len(questions) == 0:
            return None
        tokens = self.llama_tokenizer(
            list(questions),
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=min(self.max_txt_len, 256),
            add_special_tokens=False,
        ).to(device)
        with torch.no_grad():
            embeds = self.llama_embed_tokens(tokens.input_ids)
            mask = tokens.attention_mask.to(dtype=embeds.dtype).unsqueeze(-1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = (embeds * mask).sum(dim=1) / denom
        return pooled

    def create_gnn(self, model_path, freeze):
        print("Loading GNN")
        print(f"use_graph_agg={self.use_graph_agg}")
        emb_dim = 300
        if self.use_graph_agg:
            self.gnn = GNN_graphpred(5, emb_dim, emb_dim, graph_pooling="attention", gnn_type="gin")
            if model_path:
                self.gnn.from_pretrained(model_path)
        else:
            self.gnn = GNN(5, emb_dim, JK="last", drop_ratio=0, gnn_type="gin")
            if model_path:
                self.gnn.load_from_pretrained(model_path)
        self.encoder_out_dim = emb_dim
        if freeze:
            for name, param in self.gnn.named_parameters():
                param.requires_grad = False
            self.gnn = self.gnn.eval()
            print("freezed GNN")
        pt = None
        if not self.use_graph_agg:
            pt = nn.Parameter(torch.zeros(1, self.encoder_out_dim))
        self.register_parameter("pad_token", pt)
        print("Loaded GNN")

    def create_image_mol(self, model_path, freeze):
        model = ImageMol()
        if model_path:
            model.load_from_pretrained(url_or_filename=model_path)
        emb_dim = model.emb_dim
        self.image_mol = model
        self.encoder_out_dim = emb_dim
        if freeze:
            for name, param in self.image_mol.named_parameters():
                param.requires_grad = False
            self.image_mol = self.image_mol.eval()
            print("freezed image_mol")
        print("Loaded image_mol")

    def vit_to_cpu(self):
        self.ln_vision.to("cpu")
        self.ln_vision.float()
        if "gnn" in self.encoder_names:
            self.gnn.to("cpu")
            self.gnn.float()
        if "image_mol" in self.encoder_names:
            self.image_mol.to("cpu")
            self.image_mol.float()

    def encode_img(self, inputs, device, do_proj=True):
        """
        Args:
            inputs (dict)
        """
        if "gnn" in self.encoder_names:
            graph = inputs["graph"]
            device = graph.x.device
            if self.low_resource:
                self.vit_to_cpu()
                graph = graph.to("cpu")
            graph_feat = self.gnn(graph).to(device)
            if not self.use_graph_agg:
                (graph_feat, graph_token_mask) = self.pad_node(graph, graph_feat)
                inputs["graph_token_mask"] = graph_token_mask
            if graph_feat.ndim == 2:
                graph_feat = graph_feat.unsqueeze(1)
            feat = graph_feat
            inputs["feat"] = feat
            inputs["graph_feat"] = feat
        if "image_mol" in self.encoder_names:
            image = inputs["image"]
            device = image.device
            if self.low_resource:
                self.vit_to_cpu()
                image = image.to("cpu")
            feat = self.image_mol(image).to(device)
            img_feat = feat.unsqueeze(1)
            inputs["feat"] = img_feat
            inputs["image_feat"] = img_feat
        if self.encore is not None:
            instruction_embedding = self._compute_instruction_embedding(inputs, device)
            if instruction_embedding is not None:
                inputs["instruction_embedding"] = instruction_embedding
        if do_proj:
            (inputs_llama, atts_llama) = self.proj_feat(inputs, device)
            return (inputs_llama, atts_llama)
        return inputs

    def encode_img_infer(self, inputs, device, autocast=False, autocast_proj=False):
        """
        Need this function to fix the inference data casting issues
        """
        with torch.cuda.amp.autocast(autocast):
            features = self.encode_img(inputs, device, do_proj=False)
        with torch.cuda.amp.autocast(autocast_proj):
            out = self.proj_feat(features, device)
        return out

    def proj_feat(self, features, device):
        """
        Args:
            features (dict)
        """
        graph_token_mask = features.get("graph_token_mask", None)
        if self.encore is not None:
            if self.encore_feature_key in features:
                vision_tokens = features[self.encore_feature_key]
            else:
                vision_tokens = features.get("feat", None)
            if vision_tokens is None:
                raise ValueError(
                    f"ENCORE expects feature key '{self.encore_feature_key}' in features."
                )
            if vision_tokens.ndim == 2:
                vision_tokens = vision_tokens.unsqueeze(1)
            instruction_embedding = features.get("instruction_embedding", None)
            key_padding_mask = None
            if graph_token_mask is not None and graph_token_mask.shape == vision_tokens.size()[:-1]:
                key_padding_mask = ~graph_token_mask.to(device=device, dtype=torch.bool)
            img_embeds = self.encore(
                vision_tokens,
                instruction_embedding=instruction_embedding,
                key_padding_mask=key_padding_mask,
            )
            self._last_encore_metrics = self.encore.get_encore_metrics()
            if graph_token_mask is not None and graph_token_mask.shape == img_embeds.size()[:-1]:
                atts_img = graph_token_mask.to(device=device, dtype=torch.long)
            else:
                atts_img = torch.ones(img_embeds.size()[:-1], dtype=torch.long, device=device)
            return (img_embeds, atts_img)
        if self.light_qformer is not None:
            if self.light_qformer_feature_key in features:
                vision_tokens = features[self.light_qformer_feature_key]
            else:
                vision_tokens = features.get("feat", None)
            if vision_tokens is None:
                raise ValueError(
                    f"LightQFormer expects feature key '{self.light_qformer_feature_key}' in features."
                )
            if vision_tokens.ndim == 2:
                vision_tokens = vision_tokens.unsqueeze(1)
            img_embeds = self.light_qformer(vision_tokens, attention_mask=graph_token_mask)
            atts_img = torch.ones(img_embeds.size()[:-1], dtype=torch.long, device=device)
            return (img_embeds, atts_img)
        if self.feat_dims is not None:
            feats = []
            att_masks = []
            for kk, dim in self.feat_dims.items():
                feat = features[kk]
                feat = F.dropout(feat, p=0.2, training=self.training)
                inputs_tokens = self.llama_proj[kk](feat)
                feats.append(inputs_tokens)
                if kk == "graph_feat" and graph_token_mask is not None:
                    att_masks.append(graph_token_mask.to(device=device, dtype=torch.long))
                else:
                    att_masks.append(
                        torch.ones(inputs_tokens.size()[:-1], dtype=torch.long, device=device)
                    )
            img_embeds = torch.cat(feats, dim=1)
            atts_img = torch.cat(att_masks, dim=1)
            return (img_embeds, atts_img)
        embeds = self.ln_vision(features["feat"]).to(device)
        inputs_llama = self.llama_proj(embeds)
        if graph_token_mask is not None and graph_token_mask.shape == inputs_llama.size()[:-1]:
            atts_llama = graph_token_mask.to(device=device, dtype=torch.long)
        else:
            atts_llama = torch.ones(inputs_llama.size()[:-1], dtype=torch.long).to(device)
        return (inputs_llama, atts_llama)

    def pad_node(self, data, node_representation):
        ptr = data.ptr.tolist()
        nodes = [node_representation[ptr[i] : ptr[i + 1]] for i in range(data.num_graphs)]
        nnodes = [ptr[i + 1] - ptr[i] for i in range(data.num_graphs)]
        max_len = max(nnodes)
        pad_size = [max_len - x_ for x_ in nnodes]
        pad = self.pad_token.to(device=node_representation.device)
        node_repr = torch.stack(
            [torch.cat([node, pad.expand(pz, -1)]) for (pz, node) in zip(pad_size, nodes)]
        )
        node_mask = torch.zeros(
            (data.num_graphs, max_len), dtype=torch.long, device=node_representation.device
        )
        for i, nnodes_i in enumerate(nnodes):
            node_mask[i, :nnodes_i] = 1
        return (node_repr, node_mask)

    def _pad_node_zeros(self, data, node_representation):
        """Same [B, N_max, D] layout as pad_node, but zero-padded.

        Used for the DeepStack multi-scale memory: padded slots are never read (the adapter
        slices to the number of real modality positions), so they carry no learnable pad token.
        """
        ptr = data.ptr.tolist()
        nodes = [node_representation[ptr[i] : ptr[i + 1]] for i in range(data.num_graphs)]
        max_len = max((n.shape[0] for n in nodes))
        return torch.stack([F.pad(n, (0, 0, 0, max_len - n.shape[0])) for n in nodes])

    def prompt_wrap(self, img_embeds, atts_img, prompts, img_token_mask=None):
        if img_token_mask is None:
            img_token_mask = torch.ones(
                img_embeds.size()[:-1], dtype=torch.bool, device=img_embeds.device
            )
        else:
            img_token_mask = img_token_mask.to(device=img_embeds.device, dtype=torch.bool)
        if prompts:
            batch_size = img_embeds.shape[0]
            ps = [prompt.split("<compoundHere>") for prompt in prompts]
            (p_before, p_after) = list(zip(*ps))
            p_before_tokens = self.llama_tokenizer(
                p_before, padding="longest", return_tensors="pt", add_special_tokens=False
            ).to(img_embeds.device)
            p_after_tokens = self.llama_tokenizer(
                p_after, padding="longest", return_tensors="pt", add_special_tokens=False
            ).to(img_embeds.device)
            p_before_embeds = self.llama_embed_tokens(p_before_tokens.input_ids)
            p_after_embeds = self.llama_embed_tokens(p_after_tokens.input_ids)
            before_atts = torch.ones_like(p_before_tokens.input_ids, dtype=atts_img.dtype)
            after_atts = torch.ones_like(p_after_tokens.input_ids, dtype=atts_img.dtype)
            if self.soft_prompt is not None:
                img_embeds = torch.cat([img_embeds, self.soft_prompt.expand(batch_size, -1, -1)], 1)
                soft_prompt_atts = torch.ones(
                    (batch_size, self.soft_prompt.size(1)),
                    dtype=atts_img.dtype,
                    device=img_embeds.device,
                )
                atts_img = torch.cat([atts_img, soft_prompt_atts], dim=1)
                soft_prompt_mask = torch.zeros(
                    (batch_size, self.soft_prompt.size(1)),
                    dtype=torch.bool,
                    device=img_embeds.device,
                )
                img_token_mask = torch.cat([img_token_mask, soft_prompt_mask], dim=1)
            wrapped_img_embeds = torch.cat([p_before_embeds, img_embeds, p_after_embeds], dim=1)
            wrapped_atts_img = torch.cat([before_atts, atts_img, after_atts], dim=1)
            wrapped_img_token_mask = torch.cat(
                [
                    torch.zeros_like(p_before_tokens.input_ids, dtype=torch.bool),
                    img_token_mask,
                    torch.zeros_like(p_after_tokens.input_ids, dtype=torch.bool),
                ],
                dim=1,
            )
            return (wrapped_img_embeds, wrapped_atts_img, wrapped_img_token_mask)
        else:
            return (img_embeds, atts_img, img_token_mask)

    def forward(self, samples, generate=False, generate_prob=False):
        if "gnn" in self.encoder_names:
            inputs = samples["graph"]
            device = inputs.x.device
        if "image_mol" in self.encoder_names:
            inputs = samples["image"]
            device = inputs.device
        if "feat" in self.encoder_names:
            device = list((v for v in samples.values() if isinstance(v, torch.Tensor)))[0].device
        (img_embeds, atts_img) = self.encode_img(samples, device)
        vision_features = img_embeds
        img_token_mask = atts_img.to(device=img_embeds.device, dtype=torch.bool)
        route_vision_features = vision_features
        self._route_mem_mask = None
        assert "question" in samples
        if "question" in samples:
            vqa_prompt = [
                "###Human: <compound><compoundHere></compound> " + qq + "###Assistant: "
                for qq in samples["question"]
            ]
            (img_embeds, atts_img, img_token_mask) = self.prompt_wrap(
                img_embeds, atts_img, vqa_prompt, img_token_mask=img_token_mask
            )
        elif self.prompt_list:
            prompt = random.choice(self.prompt_list)
            (img_embeds, atts_img, img_token_mask) = self.prompt_wrap(
                img_embeds, atts_img, [prompt], img_token_mask=img_token_mask
            )
        self.llama_tokenizer.padding_side = "right"
        batch_size = img_embeds.shape[0]
        bos = (
            torch.ones([batch_size, 1], dtype=self.token_dtype, device=device)
            * self.llama_tokenizer.bos_token_id
        )
        bos_embeds = self.llama_embed_tokens(bos)
        img_embeds = img_embeds.to(dtype=bos_embeds.dtype)
        embs = torch.cat([bos_embeds, img_embeds], dim=1)
        bos_img_mask = torch.zeros((batch_size, 1), dtype=torch.bool, device=device)
        gen_image_token_mask = torch.cat(
            [bos_img_mask, img_token_mask.to(device=device, dtype=torch.bool)], dim=1
        )
        gen_attention_mask = torch.cat(
            [
                torch.ones((batch_size, 1), dtype=atts_img.dtype, device=device),
                atts_img.to(device=device),
            ],
            dim=1,
        )
        out = {}
        if generate:
            tt = self.gen_(
                embs,
                generate_prob,
                attention_mask=gen_attention_mask,
                image_token_mask=gen_image_token_mask,
                vision_features=route_vision_features,
            )
            out = {"gen": tt}
            if "text_input" not in samples:
                return out
        text = [t + self.end_sym for t in samples["text_input"]]
        to_regress_tokens = self.llama_tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
            add_special_tokens=False,
        ).to(device)
        targets = to_regress_tokens.input_ids.masked_fill(
            to_regress_tokens.input_ids == self.llama_tokenizer.pad_token_id, -100
        )
        empty_targets = (
            torch.ones([atts_img.shape[0], atts_img.shape[1] + 1], dtype=torch.long)
            .to(device)
            .fill_(-100)
        )
        targets = torch.cat([empty_targets, targets], dim=1)
        atts_bos = atts_img[:, :1]
        to_regress_embeds = self.llama_embed_tokens(to_regress_tokens.input_ids)
        inputs_embeds = torch.cat([bos_embeds, img_embeds, to_regress_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, atts_img, to_regress_tokens.attention_mask], dim=1)
        text_img_mask = torch.zeros(
            (batch_size, to_regress_embeds.size(1)), dtype=torch.bool, device=device
        )
        full_image_token_mask = torch.cat(
            [bos_img_mask, img_token_mask.to(device=device, dtype=torch.bool), text_img_mask], dim=1
        )
        weight = None
        if "weight" in samples:
            weight = samples["weight"].to(device)
            weight = weight.reshape(batch_size, 1).expand_as(targets)
        self._set_encore_context(
            image_token_mask=full_image_token_mask,
            vision_features=route_vision_features,
            route_attention_mask=attention_mask.bool() & targets.eq(-100)
            if self.encore is not None
            else None,
        )
        try:
            with self.maybe_autocast():
                outputs = self.llama_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    return_dict=True,
                    labels=targets,
                    weight=weight,
                )
        finally:
            self._clear_encore_context()
        loss = outputs.loss
        return {"loss": loss} | out

    def generate_with_encore(
        self, inputs_embeds, image_token_mask=None, vision_features=None, **kwargs
    ):
        self._set_encore_context(image_token_mask=image_token_mask, vision_features=vision_features)
        try:
            return self.llama_model.generate(inputs_embeds=inputs_embeds, **kwargs)
        finally:
            self._clear_encore_context()

    def gen_(self, embs, prob, attention_mask=None, image_token_mask=None, vision_features=None):
        """
        Generate text.
        """
        stop_words_ids = [
            torch.tensor([835]).to(embs.device),
            torch.tensor([2277, 29937]).to(embs.device),
        ]
        stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_words_ids)])
        outputs = self.generate_with_encore(
            inputs_embeds=embs,
            attention_mask=attention_mask,
            image_token_mask=image_token_mask,
            vision_features=vision_features,
            max_new_tokens=300,
            stopping_criteria=stopping_criteria,
            num_beams=1,
            do_sample=False,
            min_length=1,
            top_p=0.9,
            repetition_penalty=1.0,
            length_penalty=1.0,
            temperature=1,
            return_dict_in_generate=prob,
            output_scores=prob,
        )
        output_texts = []
        output_probs = []
        for i in range(embs.shape[0]):
            if prob:
                output_token = outputs.sequences[i]
                logits = outputs.scores[0][i]
                probs = torch.nn.functional.softmax(logits, dim=-1)
                yes_token_id = self.llama_tokenizer("Yes", add_special_tokens=False).input_ids[0]
                no_token_id = self.llama_tokenizer("No", add_special_tokens=False).input_ids[0]
                yes_prob = probs[yes_token_id].item()
                no_prob = probs[no_token_id].item()
                output_prob = (yes_prob, no_prob)
                output_probs.append(output_prob)
            else:
                output_token = outputs[i]
            if output_token[0] == 0:
                output_token = output_token[1:]
            if output_token[0] == 1:
                output_token = output_token[1:]
            output_text = self.llama_tokenizer.decode(output_token, add_special_tokens=False)
            output_text = output_text.split("###")[0]
            output_text = output_text.split("Assistant:")[-1].strip()
            output_texts.append(output_text)
        return (output_texts, output_probs)

    def get_encore_metrics(self):
        if self.encore is None:
            return dict(self._last_encore_metrics)
        metrics = self.encore.get_encore_metrics() or {}
        if isinstance(metrics, dict):
            self._last_encore_metrics = dict(metrics)
            return dict(metrics)
        return {}

    def maybe_autocast(self, dtype=torch.float16):
        enable_autocast = self.device != torch.device("cpu")
        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        encoder_ckpt = cfg.get("encoder_ckpt", None)
        assert encoder_ckpt is None, "encoder_ckpt is no longer used, check image_mol_ckpt/gnn_ckpt"
        image_mol_ckpt = cfg.get("image_mol_ckpt", "ckpt/ImageMol.pth.tar")
        gnn_ckpt = cfg.get("gnn_ckpt", "ckpt/gin_contextpred.pth")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        llama_model = cfg.get("llama_model")
        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_image_mol = cfg.get("freeze_image_mol", True)
        freeze_gnn = cfg.get("freeze_gnn", True)
        low_resource = cfg.get("low_resource", False)
        device_8bit = cfg.get("device_8bit", 0)
        prompt_path = cfg.get("prompt_path", "")
        prompt_template = cfg.get("prompt_template", "")
        max_txt_len = cfg.get("max_txt_len", 160)
        end_sym = cfg.get("end_sym", "\n")
        use_graph_agg = cfg.get("use_graph_agg", True)
        encoder_name = cfg.get("encoder_name", "gnn")
        encoder_names = cfg.get("encoder_names", [encoder_name])
        feat_dims = cfg.get("feat_dims", None)
        prompt_tuning = cfg.get("prompt_tuning", 0)
        use_mlp = cfg.get("use_mlp", False)
        lora_rank = cfg.get("lora_rank", 0)
        freeze_llm = cfg.get("freeze_llm", True)
        encore_enable = cfg.get("encore_enable", False)
        num_queries = cfg.get("num_queries", 128)
        encore_dropout = cfg.get("encore_dropout", 0.1)
        encore_embed_fusion = cfg.get("encore_embed_fusion", True)
        encore_use_self_attn = cfg.get("encore_use_self_attn", True)
        compressor_query_inject_type = cfg.get("compressor_query_inject_type", "low_rank")
        compressor_embed_use_ffn = cfg.get("compressor_embed_use_ffn", True)
        compressor_embed_ffn_ratio = cfg.get("compressor_embed_ffn_ratio", 4.0)
        compressor_gate_init = cfg.get("compressor_gate_init", -4.0)
        compressor_gate_channelwise = cfg.get("compressor_gate_channelwise", True)
        compressor_low_rank = cfg.get("compressor_low_rank", 64)
        recovery_route_layers = cfg.get("recovery_route_layers", "16")
        recovery_gate_init = cfg.get("recovery_gate_init", 0.001)
        recovery_num_heads = cfg.get("recovery_num_heads", 8)
        recovery_attn_dropout = cfg.get("recovery_attn_dropout", 0.0)
        recovery_gate_mode = cfg.get("recovery_gate_mode", "per_channel")
        encore_gate_tau = cfg.get("encore_gate_tau", 0.18)
        encore_gate_slope = cfg.get("encore_gate_slope", 8.0)
        encore_gamma_max = cfg.get("encore_gamma_max", 0.1)
        encore_gate_gamma_min = cfg.get("encore_gate_gamma_min", 0.0)
        encore_gate_use_zscore = cfg.get("encore_gate_use_zscore", False)
        encore_gate_sigma_default = cfg.get("encore_gate_sigma_default", 0.001)
        encore_gate_sigma_floor = cfg.get("encore_gate_sigma_floor", 0.0001)
        encore_gate_entropy_ema = cfg.get("encore_gate_entropy_ema", False)
        encore_gate_entropy_ema_decay = cfg.get("encore_gate_entropy_ema_decay", 0.9)
        encore_gate_warmup_steps = cfg.get("encore_gate_warmup_steps", 1200)
        encore_norm_cap_eps = cfg.get("encore_norm_cap_eps", 0.1)
        encore_delta_orth = cfg.get("encore_delta_orth", False)
        light_qformer_enable = cfg.get("light_qformer_enable", False)
        light_qformer_num_layers = cfg.get("light_qformer_num_layers", 2)
        light_qformer_num_heads = cfg.get("light_qformer_num_heads", None)
        light_qformer_mlp_ratio = cfg.get("light_qformer_mlp_ratio", 4.0)
        light_qformer_dropout = cfg.get("light_qformer_dropout", 0.1)
        light_qformer_res_scale = cfg.get("light_qformer_res_scale", 0.5)
        model = cls(
            vit_model=vit_model,
            image_mol_ckpt=image_mol_ckpt,
            gnn_ckpt=gnn_ckpt,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_image_mol=freeze_image_mol,
            freeze_gnn=freeze_gnn,
            num_query_token=num_query_token,
            llama_model=llama_model,
            prompt_path=prompt_path,
            prompt_template=prompt_template,
            max_txt_len=max_txt_len,
            end_sym=end_sym,
            low_resource=low_resource,
            device_8bit=device_8bit,
            use_graph_agg=use_graph_agg,
            encoder_names=encoder_names,
            feat_dims=feat_dims,
            prompt_tuning=prompt_tuning,
            use_mlp=use_mlp,
            lora_rank=lora_rank,
            freeze_llm=freeze_llm,
            encore_enable=encore_enable,
            num_queries=num_queries,
            encore_dropout=encore_dropout,
            encore_embed_fusion=encore_embed_fusion,
            encore_use_self_attn=encore_use_self_attn,
            compressor_query_inject_type=compressor_query_inject_type,
            compressor_embed_use_ffn=compressor_embed_use_ffn,
            compressor_embed_ffn_ratio=compressor_embed_ffn_ratio,
            compressor_gate_init=compressor_gate_init,
            compressor_gate_channelwise=compressor_gate_channelwise,
            compressor_low_rank=compressor_low_rank,
            recovery_route_layers=recovery_route_layers,
            recovery_gate_init=recovery_gate_init,
            recovery_num_heads=recovery_num_heads,
            recovery_attn_dropout=recovery_attn_dropout,
            recovery_gate_mode=recovery_gate_mode,
            encore_gate_tau=encore_gate_tau,
            encore_gate_slope=encore_gate_slope,
            encore_gamma_max=encore_gamma_max,
            encore_gate_gamma_min=encore_gate_gamma_min,
            encore_gate_use_zscore=encore_gate_use_zscore,
            encore_gate_sigma_default=encore_gate_sigma_default,
            encore_gate_sigma_floor=encore_gate_sigma_floor,
            encore_gate_entropy_ema=encore_gate_entropy_ema,
            encore_gate_entropy_ema_decay=encore_gate_entropy_ema_decay,
            encore_gate_warmup_steps=encore_gate_warmup_steps,
            encore_norm_cap_eps=encore_norm_cap_eps,
            encore_delta_orth=encore_delta_orth,
            light_qformer_enable=light_qformer_enable,
            light_qformer_num_layers=light_qformer_num_layers,
            light_qformer_num_heads=light_qformer_num_heads,
            light_qformer_mlp_ratio=light_qformer_mlp_ratio,
            light_qformer_dropout=light_qformer_dropout,
            light_qformer_res_scale=light_qformer_res_scale,
        )
        ckpt_path = cfg.get("ckpt", None)
        if ckpt_path is None:
            ckpt_paths = []
        elif isinstance(ckpt_path, str):
            ckpt_paths = [ckpt_path]
        else:
            ckpt_paths = list(ckpt_path)
        ckpt_paths = [p for p in ckpt_paths if isinstance(p, str) and p.strip()]
        if ckpt_paths:
            expected_keys = set(model.state_dict().keys())
            trainable_keys = {name for (name, p) in model.named_parameters() if p.requires_grad}

            def _candidate_ckpt_keys(name):
                candidates = [name]
                alias_pairs = (
                    ("llama_model.base_model.model.model.encore_adapter.", "encore."),
                    ("llama_model.model.encore_adapter.", "encore."),
                    ("encore.", "llama_model.base_model.model.model.encore_adapter."),
                    ("encore.", "llama_model.model.encore_adapter."),
                )
                for src, dst in alias_pairs:
                    if name.startswith(src):
                        candidates.append(dst + name[len(src) :])
                return candidates

            for path in ckpt_paths:
                if path.endswith(".safetensors"):
                    from safetensors.torch import load_file

                    ckpt = {"model": load_file(path)}
                else:
                    ckpt = torch.load(path, map_location="cpu", weights_only=True)
                model_dict = ckpt["model"]
                is_full_drugchat_ckpt = any(
                    (
                        name.startswith(
                            ("llama_model", "llama_proj", "encore", "gnn.", "image_mol.")
                        )
                        for name in model_dict.keys()
                    )
                )
                if not is_full_drugchat_ckpt and gnn_ckpt != "ckpt/gin_contextpred.pth":
                    new_dict = {}
                    for name, p in model_dict.items():
                        if "gnns" in name:
                            continue
                        new_dict[name] = p
                    model_dict = new_dict
                if not is_full_drugchat_ckpt and image_mol_ckpt != "ckpt/ImageMol.pth.tar":
                    new_dict = {}
                    for name, p in model_dict.items():
                        if "image_mol" in name:
                            continue
                        new_dict[name] = p
                    model_dict = new_dict
                if lora_rank:
                    new_dict = {}
                    for name, p in model_dict.items():
                        if name.startswith("llama_model.model"):
                            name = name.replace(
                                "llama_model.model", "llama_model.base_model.model.model"
                            )
                        new_dict[name] = p
                    model_dict = new_dict
                aligned_model_dict = {}
                dropped_keys = []
                for name, p in model_dict.items():
                    target_name = None
                    for candidate in _candidate_ckpt_keys(name):
                        if candidate in expected_keys and candidate not in aligned_model_dict:
                            target_name = candidate
                            break
                    if target_name is None:
                        dropped_keys.append(name)
                        continue
                    aligned_model_dict[target_name] = p
                if path.endswith(".safetensors") and (
                    dropped_keys or trainable_keys - aligned_model_dict.keys()
                ):
                    raise RuntimeError(
                        f"Incomplete adapter: {dropped_keys}, {trainable_keys - aligned_model_dict.keys()}"
                    )
                msg = model.load_state_dict(aligned_model_dict, strict=False)
                filtered_missing = [name for name in msg.missing_keys if name in trainable_keys]
                filtered_unexpected = [
                    name
                    for name in msg.unexpected_keys
                    if not any(
                        (candidate in expected_keys for candidate in _candidate_ckpt_keys(name))
                    )
                ]
                print(
                    "Loaded checkpoint from {}: missing_keys={}, unexpected_keys={}, dropped_keys={}".format(
                        path, len(filtered_missing), len(filtered_unexpected), len(dropped_keys)
                    )
                )
                if filtered_missing:
                    print("  missing sample: {}".format(filtered_missing[:10]))
                if filtered_unexpected:
                    print("  unexpected sample: {}".format(filtered_unexpected[:10]))
        return model
