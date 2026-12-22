"""Encore collater with LLM protein tokenization support."""

import random
from typing import Dict, List, Literal, Optional
import torch
from transformers import PreTrainedTokenizer


class Prot2TextEncoreCollater:
    def __init__(
        self,
        sequence_tokenizer: PreTrainedTokenizer,
        description_tokenizer: PreTrainedTokenizer,
        mode: Literal["train", "inference", "contrast"] = "train",
        include_text_fields: bool = True,
        name_dropout: float = 0.8,
        taxonomy_dropout: float = 0.8,
        max_sequence_length: Optional[int] = 1021,
        max_description_length: Optional[int] = 512,
        max_aa_tokens: Optional[int] = None,
        protein_token_count: Optional[int] = None,
        sequence_truncate_strategy: Literal["random", "head"] = "random",
        system_message: str = "You are a scientific assistant specialized in protein function predictions. Given the sequence embeddings and other information of a protein, describe its function clearly and concisely in professional language. ",
        placeholder_token: str = "<|reserved_special_token_1|>",
    ) -> None:
        self.sequence_tokenizer = sequence_tokenizer
        self.description_tokenizer = description_tokenizer
        self.mode = mode
        self.include_text_fields = include_text_fields
        self.name_dropout = name_dropout
        self.taxonomy_dropout = taxonomy_dropout
        self.max_sequence_length = max_sequence_length
        self.max_description_length = max_description_length
        self.max_aa_tokens = max_aa_tokens
        self.protein_token_count = protein_token_count
        self.sequence_truncate_strategy = sequence_truncate_strategy
        self.system_message = system_message
        self.placeholder_token = placeholder_token

    def _truncate_sequence(self, sequence: str) -> str:
        if self.max_sequence_length is None:
            return sequence
        if len(sequence) <= self.max_sequence_length:
            return sequence
        if self.sequence_truncate_strategy == "head":
            return sequence[: self.max_sequence_length]
        if self.sequence_truncate_strategy == "random":
            start = random.randint(0, len(sequence) - self.max_sequence_length)
            return sequence[start : start + self.max_sequence_length]
        raise ValueError(f"Invalid sequence_truncate_strategy: {self.sequence_truncate_strategy}")

    def __call__(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        accessions = [item.get("AlphaFoldDB", "") for item in batch]
        fullnames = [item.get("Full Name", "") for item in batch]
        taxons = [item.get("taxon", "") for item in batch]
        sequences = [item.get("sequence", "") for item in batch]
        descriptions = [item.get("function", "") for item in batch]
        fullnames = [
            fullname
            if isinstance(fullname, str) and random.random() > self.name_dropout
            else "unknown"
            for fullname in fullnames
        ]
        taxons = [
            taxon
            if isinstance(taxon, str) and random.random() > self.taxonomy_dropout
            else "unknown"
            for taxon in taxons
        ]
        sequences = [self._truncate_sequence(seq) for seq in sequences]
        self.sequence_tokenizer.padding_side = "right"
        tokenized_sequences = self.sequence_tokenizer(
            sequences,
            truncation=True,
            padding="longest",
            max_length=self.max_sequence_length + 2
            if self.max_sequence_length is not None
            else None,
            return_tensors="pt",
        )
        sequence_input_ids = tokenized_sequences["input_ids"]
        sequence_attention_mask = tokenized_sequences["attention_mask"]
        self.description_tokenizer.padding_side = "right"
        tokenized_aa = self.description_tokenizer(
            sequences,
            add_special_tokens=False,
            truncation=True,
            padding="longest",
            max_length=self.max_aa_tokens,
            return_tensors="pt",
        )
        aa_input_ids = tokenized_aa["input_ids"]
        aa_attention_mask = tokenized_aa["attention_mask"]
        if self.mode == "contrast":
            tokenized_descriptions = self.description_tokenizer(
                [
                    description + self.description_tokenizer.eos_token
                    for description in descriptions
                ],
                add_special_tokens=False,
                truncation=True,
                padding="longest",
                max_length=self.max_description_length,
                return_tensors="pt",
            )
            description_input_ids = tokenized_descriptions["input_ids"]
            description_attention_mask = tokenized_descriptions["attention_mask"]
            return {
                "name": accessions,
                "protein_input_ids": sequence_input_ids,
                "protein_attention_mask": sequence_attention_mask,
                "aa_input_ids": aa_input_ids,
                "aa_attention_mask": aa_attention_mask,
                "description_input_ids": description_input_ids,
                "description_attention_mask": description_attention_mask,
            }
        sequence_lens = sequence_attention_mask.sum(dim=1).tolist()
        if self.protein_token_count is not None:
            placeholder_lens = [int(self.protein_token_count) for _ in sequence_lens]
        else:
            placeholder_lens = sequence_lens
        if self.include_text_fields:
            user_messages = [
                f"Protein name: {fullname}; Taxon: {taxon}; "
                + "Sequence embeddings: "
                + self.placeholder_token * placeholder_len
                for (fullname, taxon, placeholder_len) in zip(fullnames, taxons, placeholder_lens)
            ]
        else:
            user_messages = [
                "Sequence embeddings: " + self.placeholder_token * placeholder_len
                for placeholder_len in placeholder_lens
            ]
        prompt_conversations = [
            [
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": user_message},
            ]
            for user_message in user_messages
        ]
        self.description_tokenizer.padding_side = "left"
        tokenized_prompts = self.description_tokenizer.apply_chat_template(
            prompt_conversations,
            add_generation_prompt=True,
            tokenize=True,
            padding="longest",
            return_tensors="pt",
            return_dict=True,
        )
        prompt_input_ids = tokenized_prompts["input_ids"]
        prompt_attention_mask = tokenized_prompts["attention_mask"]
        self.description_tokenizer.padding_side = "right"
        tokenized_descriptions = self.description_tokenizer(
            [description + self.description_tokenizer.eos_token for description in descriptions],
            add_special_tokens=False,
            truncation=True,
            padding="longest",
            max_length=self.max_description_length,
            return_tensors="pt",
        )
        description_input_ids = tokenized_descriptions["input_ids"]
        description_attention_mask = tokenized_descriptions["attention_mask"]
        if description_input_ids.size(1) > self.max_description_length:
            description_input_ids = description_input_ids[:, : self.max_description_length]
            description_attention_mask = description_attention_mask[
                :, : self.max_description_length
            ]
        labels = description_input_ids.clone()
        labels[description_attention_mask == 0] = -100
        if self.mode == "train":
            return {
                "name": accessions,
                "protein_input_ids": sequence_input_ids,
                "protein_attention_mask": sequence_attention_mask,
                "aa_input_ids": aa_input_ids,
                "aa_attention_mask": aa_attention_mask,
                "input_ids": torch.cat([prompt_input_ids, description_input_ids], dim=1),
                "attention_mask": torch.cat(
                    [prompt_attention_mask, description_attention_mask], dim=1
                ),
                "labels": torch.cat(
                    [torch.full_like(prompt_input_ids, fill_value=-100), labels], dim=1
                ),
                "description_input_ids": description_input_ids,
                "description_attention_mask": description_attention_mask,
            }
        if self.mode == "inference":
            return {
                "name": accessions,
                "protein_input_ids": sequence_input_ids,
                "protein_attention_mask": sequence_attention_mask,
                "aa_input_ids": aa_input_ids,
                "aa_attention_mask": aa_attention_mask,
                "input_ids": prompt_input_ids,
                "attention_mask": prompt_attention_mask,
                "description_input_ids": description_input_ids,
            }
        raise ValueError(f"Invalid mode: {self.mode}")
