import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

try:
    from nltk.translate.meteor_score import meteor_score
    from nltk import word_tokenize
except Exception:
    meteor_score = None
    word_tokenize = None
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None
TEXT_TASK_PATTERNS = {
    "indication": ["\\bindication\\b"],
    "pharmacodynamics": ["\\bpharmacodynamics?\\b"],
    "mechanism_of_action": ["\\bmechanism of action\\b", "\\bmoa\\b"],
    "overview": ["\\boverview\\b", "\\bsummary\\b", "\\bdescribe (this )?drug\\b"],
}
BINARY_TASK_PATTERNS = {
    "oral": ["\\boral(ly)?\\b", "\\btaken orally\\b"],
    "parenteral": ["\\bparenteral(ly)?\\b"],
    "topical": ["\\btopical(ly)?\\b"],
    "prodrug": ["\\bprodrug\\b"],
    "cytotoxicity_hepg2": ["\\bhepg2\\b"],
    "cytotoxicity_hskmc": ["\\bhskmc\\b"],
    "cytotoxicity_imr90": ["\\bimr[-\\s]?90\\b"],
}


@dataclass
class MetricPaths:
    sample_csv: str
    by_task_csv: str
    summary_json: str


def _norm_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = re.sub("\\s+", " ", text)
    return text


def match_task(question: str, patterns: Dict[str, List[str]], default: str = "other") -> str:
    q = _norm_text(question)
    for task, regs in patterns.items():
        for rgx in regs:
            if re.search(rgx, q):
                return task
    return default


def _binary_label_from_text(text: str) -> Optional[int]:
    t = _norm_text(text)
    if not t:
        return None
    if re.search("\\byes\\b", t):
        return 1
    if re.search("\\bno\\b", t):
        return 0
    return None


def bleu1_no_bp(reference: str, prediction: str) -> float:
    ref_tokens = re.findall("\\w+", _norm_text(reference))
    pred_tokens = re.findall("\\w+", _norm_text(prediction))
    if not pred_tokens:
        return 0.0
    ref_cnt = Counter(ref_tokens)
    pred_cnt = Counter(pred_tokens)
    overlap = sum((min(pred_cnt[token], ref_cnt[token]) for token in pred_cnt))
    return float(overlap) / float(len(pred_tokens))


def _meteor(reference: str, prediction: str) -> float:
    if meteor_score is None or word_tokenize is None:
        return float("nan")
    try:
        return float(meteor_score([word_tokenize(str(reference))], word_tokenize(str(prediction))))
    except LookupError:
        return float("nan")


class SemanticSimilarity:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = None
        if SentenceTransformer is not None:
            try:
                self.model = SentenceTransformer(model_name)
            except Exception:
                self.model = None

    def score(self, reference: str, prediction: str) -> float:
        if self.model is None:
            return float("nan")
        emb = self.model.encode([str(reference), str(prediction)], normalize_embeddings=True)
        return float(np.dot(emb[0], emb[1]))


def _safe_auc(labels: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    if len(np.unique(labels)) < 2:
        return (float("nan"), float("nan"))
    return (float(roc_auc_score(labels, probs)), float(average_precision_score(labels, probs)))


def _output_paths(prefix: str, suffix: str) -> MetricPaths:
    stem = prefix
    if prefix.endswith(".csv") or prefix.endswith(".json"):
        stem = os.path.splitext(prefix)[0]
    return MetricPaths(
        sample_csv=f"{stem}_{suffix}_sample.csv",
        by_task_csv=f"{stem}_{suffix}_by_task.csv",
        summary_json=f"{stem}_{suffix}_summary.json",
    )


def evaluate_text_dataframe(
    df: pd.DataFrame,
    output_prefix: Optional[str] = None,
    question_col: str = "question",
    ref_col: str = "gt",
    pred_col: str = "output",
) -> Dict:
    required = {question_col, ref_col, pred_col}
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns for text evaluation: {miss}")
    sim = SemanticSimilarity()
    eval_df = df.copy()
    eval_df["task"] = eval_df[question_col].map(lambda x: match_task(x, TEXT_TASK_PATTERNS))
    eval_df["semantic_similarity"] = [
        sim.score(ref, pred) for (ref, pred) in zip(eval_df[ref_col], eval_df[pred_col])
    ]
    eval_df["bleu1_no_bp"] = [
        bleu1_no_bp(ref, pred) for (ref, pred) in zip(eval_df[ref_col], eval_df[pred_col])
    ]
    eval_df["meteor"] = [
        _meteor(ref, pred) for (ref, pred) in zip(eval_df[ref_col], eval_df[pred_col])
    ]
    by_task = (
        eval_df.groupby("task")[["semantic_similarity", "bleu1_no_bp", "meteor"]]
        .mean()
        .reset_index()
    )
    summary = {
        "mode": "text",
        "n_samples": int(len(eval_df)),
        "overall": {
            "semantic_similarity": float(eval_df["semantic_similarity"].mean()),
            "bleu1_no_bp": float(eval_df["bleu1_no_bp"].mean()),
            "meteor": float(eval_df["meteor"].mean()),
        },
        "by_task": by_task.to_dict(orient="records"),
    }
    if output_prefix:
        paths = _output_paths(output_prefix, "paper_text")
        eval_df.to_csv(paths.sample_csv, index=False)
        by_task.to_csv(paths.by_task_csv, index=False)
        with open(paths.summary_json, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def evaluate_binary_dataframe(
    df: pd.DataFrame,
    output_prefix: Optional[str] = None,
    question_col: str = "question",
    gt_col: str = "gt",
    pred_col: str = "output",
    yes_prob_col: str = "yes_p",
    no_prob_col: str = "no_p",
) -> Dict:
    required = {question_col, gt_col}
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns for binary evaluation: {miss}")
    eval_df = df.copy()
    eval_df["task"] = eval_df[question_col].map(lambda x: match_task(x, BINARY_TASK_PATTERNS))
    eval_df["label"] = eval_df[gt_col].map(_binary_label_from_text)
    eval_df = eval_df.dropna(subset=["label"]).copy()
    eval_df["label"] = eval_df["label"].astype(int)
    has_prob = yes_prob_col in eval_df.columns and no_prob_col in eval_df.columns
    if has_prob:
        eval_df["yes_p"] = eval_df[yes_prob_col].astype(float)
        eval_df["no_p"] = eval_df[no_prob_col].astype(float)
        eval_df["score"] = eval_df["yes_p"] - eval_df["no_p"]
        eval_df["pred"] = (eval_df["yes_p"] >= eval_df["no_p"]).astype(int)
    else:
        if pred_col not in eval_df.columns:
            raise ValueError(
                f"Need either ({yes_prob_col}, {no_prob_col}) or '{pred_col}' for binary prediction."
            )
        eval_df["pred"] = eval_df[pred_col].map(_binary_label_from_text)
        eval_df = eval_df.dropna(subset=["pred"]).copy()
        eval_df["pred"] = eval_df["pred"].astype(int)
        eval_df["score"] = eval_df["pred"].astype(float)
    rows = []
    for (task, question), grp in eval_df.groupby(["task", question_col]):
        labels = grp["label"].to_numpy()
        preds = grp["pred"].to_numpy()
        scores = grp["score"].to_numpy()
        (auroc, auprc) = _safe_auc(labels, scores)
        rows.append(
            {
                "task": task,
                "question": question,
                "n_samples": int(len(grp)),
                "macro_f1": float(f1_score(labels, preds, average="macro")),
                "accuracy": float(accuracy_score(labels, preds)),
                "auroc": auroc,
                "auprc": auprc,
            }
        )
    by_question = pd.DataFrame(rows)
    if by_question.empty:
        summary = {
            "mode": "binary",
            "n_samples": int(len(eval_df)),
            "overall": {
                "macro_f1": float("nan"),
                "accuracy": float("nan"),
                "auroc": float("nan"),
                "auprc": float("nan"),
            },
            "by_task": [],
        }
    else:
        by_task = (
            by_question.groupby("task")[["macro_f1", "accuracy", "auroc", "auprc"]]
            .mean()
            .reset_index()
        )
        summary = {
            "mode": "binary",
            "n_samples": int(len(eval_df)),
            "overall": {
                "macro_f1": float(by_question["macro_f1"].mean()),
                "accuracy": float(by_question["accuracy"].mean()),
                "auroc": float(by_question["auroc"].mean(skipna=True)),
                "auprc": float(by_question["auprc"].mean(skipna=True)),
            },
            "by_task": by_task.to_dict(orient="records"),
        }
    if output_prefix:
        paths = _output_paths(output_prefix, "paper_binary")
        eval_df.to_csv(paths.sample_csv, index=False)
        if not by_question.empty:
            by_question.to_csv(paths.by_task_csv, index=False)
        else:
            pd.DataFrame(
                columns=["task", "question", "n_samples", "macro_f1", "accuracy", "auroc", "auprc"]
            ).to_csv(paths.by_task_csv, index=False)
        with open(paths.summary_json, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


def merge_summary_files(
    summary_files: Iterable[str], output_csv: str, output_json: Optional[str] = None
) -> pd.DataFrame:
    rows = []
    for file in summary_files:
        with open(file, "r") as f:
            data = json.load(f)
        overall = data.get("overall", {})
        row = {
            "file": file,
            "mode": data.get("mode", "unknown"),
            "n_samples": data.get("n_samples", 0),
        }
        row.update(overall)
        rows.append(row)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False)
    if output_json:
        with open(output_json, "w") as f:
            json.dump(rows, f, indent=2)
    return out_df
