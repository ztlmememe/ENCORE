import os
import pickle
import time
from PIL import Image
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaTokenizer
from transformers import StoppingCriteria, StoppingCriteriaList
from torchvision import transforms
import dataclasses
from enum import auto, Enum
from typing import List, Tuple, Any
from pipeline.common.registry import registry
from torch_geometric.data import Data, Batch
from dataset.features import smiles2graph, Smiles2Img


class SeparatorStyle(Enum):
    """Different separator style."""

    SINGLE = auto()
    TWO = auto()


@dataclasses.dataclass
class Conversation:
    """A class that keeps all conversation history."""

    system: str
    roles: List[str]
    messages: List[List[str]]
    offset: int
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep2: str = None
    skip_next: bool = False
    conv_id: Any = None

    def get_prompt(self):
        if self.sep_style == SeparatorStyle.SINGLE:
            ret = self.system + self.sep
            for role, message in self.messages:
                if message:
                    ret += role + ": " + message + self.sep
                else:
                    ret += role + ":"
            return ret
        elif self.sep_style == SeparatorStyle.TWO:
            seps = [self.sep, self.sep2]
            ret = self.system + seps[0]
            for i, (role, message) in enumerate(self.messages):
                if message:
                    ret += role + ": " + message + seps[i % 2]
                else:
                    ret += role + ":"
            return ret
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

    def append_message(self, role, message):
        self.messages.append([role, message])

    def to_gradio_chatbot(self):
        ret = []
        for i, (role, msg) in enumerate(self.messages[self.offset :]):
            if i % 2 == 0:
                ret.append([msg, None])
            else:
                ret[-1][-1] = msg
        return ret

    def copy(self):
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for (x, y) in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            conv_id=self.conv_id,
        )

    def dict(self):
        return {
            "system": self.system,
            "roles": self.roles,
            "messages": self.messages,
            "offset": self.offset,
            "sep": self.sep,
            "sep2": self.sep2,
            "conv_id": self.conv_id,
        }


class StoppingCriteriaSub(StoppingCriteria):
    def __init__(self, stops=[], encounters=1):
        super().__init__()
        self.stops = stops

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        for stop in self.stops:
            if torch.all(stop == input_ids[0][-len(stop) :]).item():
                return True
        return False


CONV_VISION = Conversation(
    system="",
    roles=("Human", "Assistant"),
    messages=[],
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)


class Chat:
    def __init__(self, model, vis_processor=None, device="cuda:0"):
        self.device = device
        self.model = model
        self.vis_processor = vis_processor
        stop_words_ids = [
            torch.tensor([835]).to(self.device),
            torch.tensor([2277, 29937]).to(self.device),
        ]
        self.stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_words_ids)])
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.transforms = transforms.Compose(
            [transforms.CenterCrop(224), transforms.ToTensor(), normalize]
        )

    def ask(self, text, conv):
        if (
            len(conv.messages) > 0
            and conv.messages[-1][0] == conv.roles[0]
            and (conv.messages[-1][1][-6:] == "</compound>")
        ):
            conv.messages[-1][1] = " ".join([conv.messages[-1][1], text])
        else:
            conv.append_message(conv.roles[0], text)

    def answer(
        self,
        conv,
        img_list,
        max_new_tokens=300,
        num_beams=1,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.0,
        length_penalty=1,
        temperature=1.0,
        max_length=2000,
        prob=False,
    ):
        conv.append_message(conv.roles[1], None)
        (embs, image_token_mask, vision_features, attention_mask) = self.get_context_emb(
            conv, img_list
        )
        current_max_len = embs.shape[1] + max_new_tokens
        if current_max_len - max_length > 0:
            print(
                "Warning: The number of tokens in current conversation exceeds the max length. The model will not see the contexts outside the range."
            )
        begin_idx = max(0, current_max_len - max_length)
        embs = embs[:, begin_idx:]
        image_token_mask = image_token_mask[:, begin_idx:]
        attention_mask = attention_mask[:, begin_idx:]
        outputs = self.model.generate_with_encore(
            inputs_embeds=embs,
            attention_mask=attention_mask,
            image_token_mask=image_token_mask,
            vision_features=vision_features,
            max_new_tokens=max_new_tokens,
            stopping_criteria=self.stopping_criteria,
            num_beams=num_beams,
            do_sample=False,
            min_new_tokens=min_length,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            temperature=temperature,
            return_dict_in_generate=prob,
            output_scores=prob,
        )
        if prob:
            output_token = outputs.sequences[0]
            logits = outputs.scores[0][0]
            probs = torch.nn.functional.softmax(logits, dim=-1)
            yes_token_id = self.model.llama_tokenizer("Yes", add_special_tokens=False).input_ids[0]
            no_token_id = self.model.llama_tokenizer("No", add_special_tokens=False).input_ids[0]
            yes_prob = probs[yes_token_id].item()
            no_prob = probs[no_token_id].item()
            output_prob = (yes_prob, no_prob)
        else:
            output_token = outputs[0]
        if output_token[0] == 0:
            output_token = output_token[1:]
        if output_token[0] == 1:
            output_token = output_token[1:]
        output_text = self.model.llama_tokenizer.decode(output_token, add_special_tokens=False)
        output_text = output_text.split("###")[0]
        output_text = output_text.split("Assistant:")[-1].strip()
        conv.messages[-1][1] = output_text
        if prob:
            return (output_text, output_token.cpu().numpy(), output_prob)
        return (output_text, output_token.cpu().numpy(), None)

    def upload_img(
        self, smiles, conv, img_list, autocast=False, autocast_proj=False, question=None
    ):
        assert isinstance(smiles, str), f"Expected a string but got {smiles}"
        encoder_names = set(getattr(self.model, "encoder_names", []))
        use_graph = "gnn" in encoder_names
        use_image = "image_mol" in encoder_names
        if not (use_graph or use_image):
            return
        inputs = {}
        try:
            if use_graph:
                g = smiles2graph(smiles)
                graph0 = Data(
                    x=torch.asarray(g["node_feat"]),
                    edge_index=torch.asarray(g["edge_index"]),
                    edge_attr=torch.asarray(g["edge_feat"]),
                )
                inputs["graph"] = Batch.from_data_list([graph0]).to(self.device)
            if use_image:
                img = Smiles2Img(smiles)
                if img is None:
                    return
                img = img.convert("RGB")
                inputs["image"] = self.transforms(img).unsqueeze(0).to(self.device)
            if question is not None:
                inputs["question"] = [str(question)]
        except Exception:
            return
        (image_emb, image_att) = self.model.encode_img_infer(
            inputs, device=self.device, autocast=autocast, autocast_proj=autocast_proj
        )
        img_list.append((image_emb, image_att))
        conv.append_message(conv.roles[0], "<compound><compoundHere></compound>")
        msg = "Received."
        return msg

    def get_context_emb(self, conv, img_list):
        prompt = conv.get_prompt()
        prompt_segs = prompt.split("<compoundHere>")
        assert len(prompt_segs) == len(img_list) + 1, (
            "Unmatched numbers of image placeholders and images."
        )
        seg_tokens = [
            self.model.llama_tokenizer(seg, return_tensors="pt", add_special_tokens=i == 0)
            .to(self.device)
            .input_ids
            for (i, seg) in enumerate(prompt_segs)
        ]
        seg_embs = [self.model.llama_embed_tokens(seg_t) for seg_t in seg_tokens]
        mixed_parts = []
        mask_parts = []
        attn_parts = []
        vision_parts = []
        for seg_emb, image_item in zip(seg_embs[:-1], img_list):
            if isinstance(image_item, (tuple, list)) and len(image_item) == 2:
                (image_emb, image_att) = image_item
            else:
                image_emb = image_item
                image_att = torch.ones(
                    (image_emb.size(0), image_emb.size(1)),
                    dtype=torch.long,
                    device=image_emb.device,
                )
            mixed_parts.append(seg_emb)
            mixed_parts.append(image_emb)
            mask_parts.append(
                torch.zeros(
                    (seg_emb.size(0), seg_emb.size(1)), dtype=torch.bool, device=seg_emb.device
                )
            )
            mask_parts.append(image_att.to(dtype=torch.bool, device=image_emb.device))
            attn_parts.append(
                torch.ones(
                    (seg_emb.size(0), seg_emb.size(1)), dtype=torch.long, device=seg_emb.device
                )
            )
            attn_parts.append(image_att.to(dtype=torch.long, device=image_emb.device))
            vision_parts.append(image_emb)
        mixed_parts.append(seg_embs[-1])
        mask_parts.append(
            torch.zeros(
                (seg_embs[-1].size(0), seg_embs[-1].size(1)),
                dtype=torch.bool,
                device=seg_embs[-1].device,
            )
        )
        attn_parts.append(
            torch.ones(
                (seg_embs[-1].size(0), seg_embs[-1].size(1)),
                dtype=torch.long,
                device=seg_embs[-1].device,
            )
        )
        mixed_embs = torch.cat(mixed_parts, dim=1)
        image_token_mask = torch.cat(mask_parts, dim=1)
        attention_mask = torch.cat(attn_parts, dim=1)
        if vision_parts:
            vision_features = torch.cat(vision_parts, dim=1)
        else:
            vision_features = None
        return (mixed_embs, image_token_mask, vision_features, attention_mask)
