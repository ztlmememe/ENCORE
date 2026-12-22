import os
import torch
import torch.nn as nn
from transformers import PreTrainedModel


def get_value_from_kwargs(kwargs, name):
    if name in kwargs:
        return kwargs.pop(name)
    else:
        return None


class VisionTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self._vision_tower = None
        self._image_processor = None
        self.config = cfg
        self._extra_features = None

    def load_model(self, vision_tower_name, **kwargs):
        self._load_model(vision_tower_name, **kwargs)
        self._vision_tower.requires_grad_(False)

    def _load_model(self, vision_tower_name, **kwargs):
        pretrained_vision_tower_path = get_value_from_kwargs(kwargs, "pretrained_vision_tower_path")
        if isinstance(self._vision_tower, PreTrainedModel):
            if pretrained_vision_tower_path is not None:
                vision_tower_name = pretrained_vision_tower_path
            self._vision_tower = self._vision_tower.from_pretrained(vision_tower_name, **kwargs)
        elif pretrained_vision_tower_path is not None:
            vision_tower_weights = torch.load(
                os.path.join(pretrained_vision_tower_path, "pytorch_model.bin"), map_location="cpu"
            )

            def get_w(weights, keyword):
                return {k.split(keyword + ".")[1]: v for (k, v) in weights.items() if keyword in k}

            self._vision_tower.load_state_dict(vision_tower_weights)
        print("Loading vision tower from ", vision_tower_name)

    @staticmethod
    def _select_feature(image_features, select_strategy="patch"):
        if select_strategy == "patch":
            return image_features[:, 1:]
        elif select_strategy == "cls_patch":
            return image_features
        raise ValueError(f"Unexpected select feature: {select_strategy}")

    def forward(self, x, **kwargs):
        outputs = self._vision_tower(x, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        select_strategy = kwargs.get("vision_feature_select_strategy", "patch")
        image_features = self._select_feature(
            hidden_states[kwargs.get("vision_feature_layer", -2)], select_strategy
        )
        extra_layers = kwargs.get("extra_feature_layers", None)
        if extra_layers:
            self._extra_features = [
                self._select_feature(hidden_states[int(layer)], select_strategy)
                for layer in extra_layers
            ]
        else:
            self._extra_features = None
        return image_features

    @property
    def vision_tower(self):
        return self._vision_tower

    @vision_tower.setter
    def vision_tower(self, vision_tower):
        self._vision_tower = vision_tower
