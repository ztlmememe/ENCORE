import time
import nltk
from collections import defaultdict
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer, util
from nltk.translate.meteor_score import meteor_score
from nltk import word_tokenize
import pandas as pd
import numpy as np
from rouge_score import rouge_scorer
import warnings

warnings.filterwarnings("ignore")


def contains_alpha(s):
    return any((char.isalpha() for char in s))


def compute_meteor_score(reference, candidate):
    """
    Compute the METEOR score for a single candidate sentence against a reference.
    Args:
    reference (str): The reference sentence.
    candidate (str): The candidate sentence.
    Returns:
    float: The METEOR score.
    """
    reference_tokens = word_tokenize(reference)
    candidate_tokens = word_tokenize(candidate)
    score = meteor_score([reference_tokens], candidate_tokens)
    return score


class SimilarityModel:
    def __init__(self, device) -> None:
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
        self.rouge_scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)

    def calculate_similarity(self, target, prediction):
        embeddings = self.model.encode([target, prediction])
        embeddings = embeddings / np.linalg.norm(embeddings, 2, axis=1, keepdims=True)
        cos_sim = (embeddings[0] * embeddings[1]).sum().item()
        bleus = {}
        bleu_args = ([target.split()], prediction.split())
        for i in range(4):
            weights = [0, 0, 0, 0]
            weights[i] = 1
            bleu = sentence_bleu(*bleu_args, weights=weights)
            bleus[f"bleu{i + 1}"] = bleu
        bleus["bleu"] = sum(bleus.values()) / 4
        meteor = compute_meteor_score(target, prediction)
        rouge_scores = self.rouge_scorer.score(target, prediction)
        out = {
            "cos_sim": cos_sim,
            "meteor": meteor,
            "rouge1_precision": rouge_scores["rouge1"].precision,
            "rouge1_recall": rouge_scores["rouge1"].recall,
            "rouge1_fmeasure": rouge_scores["rouge1"].fmeasure,
        }
        return out | bleus
