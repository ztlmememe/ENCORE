"""Aggregate benchmark outputs in table order. Missing metrics are errors."""

import json
import math
import re
import sys
from pathlib import Path

ANCHORS = {
    "vision": [70, 1500, 90, 60, 75, 300, 40, 80],
    "protein": [30, 35, 30, 45, 35, 45, 90, 85],
    "molecule": [60, 80, 50, 50, 55, 20, 45, 20],
}


def vision(root):
    def read(bench, pattern, index=0):
        hits = re.findall(pattern, (root / (bench + ".log")).read_text())
        if not hits:
            raise ValueError(f"Missing metric in {bench}.log")
        return float(hits[index])

    return {
        "GQA": read("gqa", r"Accuracy: ([0-9.]+)%"),
        "MME-P": read("mme", r"total score: ([0-9.]+)"),
        "POPE": 100 * read("pope", r"Category: random(?:(?!Category:)[\s\S])*?F1 score: ([0-9.]+)"),
        "TextVQA": read("textvqa", r"Accuracy: ([0-9.]+)%"),
        "SQA-I": read("scienceqa", r"IMG-Accuracy: ([0-9.]+)%"),
        "MME-C": read("mme", r"total score: ([0-9.]+)", 1),
        "MMMU": 100 * read("mmmu", r"'Overall': \{'num': \d+, 'acc': ([0-9.]+)", -1),
        "SQA": read("scienceqa", r"\sAccuracy: ([0-9.]+)%"),
    }


def protein(root):
    files = list(root.rglob("metrics.json"))
    if len(files) != 1:
        raise ValueError("Provide one evaluation directory containing a single metrics.json.")
    m = json.loads(files[0].read_text())
    return {
        "EM": 100 * m["exact_match"],
        "BLEU-2": 100 * m["bleu2"]["bleu"],
        "BLEU-4": 100 * m["bleu4"]["bleu"],
        **{name: 100 * m["rouge"][name] for name in ("rouge1", "rouge2", "rougeL")},
        "RBT": 100 * m["bert"]["roberta-large"]["f1"],
        "BBT": 100 * m["bert"]["biobert-large"]["f1"],
    }


def molecule(root):
    values = {}
    for name, kind in [
        ("chembl_route_prodrug", "binary"),
        ("cytotoxicity", "binary"),
        ("drugbank_free_text", "text"),
    ]:
        summary = json.loads((root / f"{name}_paper_{kind}_summary.json").read_text())
        keys = (
            ("macro_f1", "auroc", "auprc")
            if kind == "binary"
            else ("semantic_similarity", "meteor")
        )
        for k in keys:
            values[name + "_" + k] = 100 * summary["overall"][k]
    return values


def score(modality, root):
    values = {"vision": vision, "protein": protein, "molecule": molecule}[modality](root)
    if len(values) != 8 or not all(map(math.isfinite, values.values())):
        raise ValueError(
            "All eight scores must be finite. Check the evaluation logs and metric dependencies."
        )
    values["Norm-Avg"] = 100 * sum(x / d for x, d in zip(values.values(), ANCHORS[modality])) / 8
    return values


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], Path(sys.argv[2])), indent=2))
