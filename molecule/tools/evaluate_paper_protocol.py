import argparse
import json
import os
import sys
from typing import Dict, List
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from pipeline.tasks.paper_metrics import evaluate_binary_dataframe, evaluate_text_dataframe


def _load_prediction_json(file: str) -> pd.DataFrame:
    with open(file, "r") as f:
        data = json.load(f)
    rows: List[Dict] = []
    for smiles, items in data.items():
        for item in items:
            if not isinstance(item, list) or len(item) < 3:
                continue
            row = {"smiles": str(smiles), "question": item[0], "gt": item[1], "output": item[2]}
            if len(item) >= 4 and isinstance(item[3], (list, tuple)) and (len(item[3]) == 2):
                row["yes_p"] = item[3][0]
                row["no_p"] = item[3][1]
            rows.append(row)
    return pd.DataFrame(rows)


def _load_predictions(file: str) -> pd.DataFrame:
    if file.endswith(".csv"):
        return pd.read_csv(file)
    if file.endswith(".json"):
        return _load_prediction_json(file)
    raise ValueError(f"Unsupported prediction file: {file}")


def _load_benchmark_pairs(file: str) -> pd.DataFrame:
    with open(file, "r") as f:
        data = json.load(f)
    rows = []
    for smiles, pairs in data.items():
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) < 2:
                continue
            rows.append({"smiles": str(smiles), "question": str(pair[0]), "gt": str(pair[1])})
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate predictions with paper-aligned metrics.")
    parser.add_argument("--mode", choices=["text", "binary"], required=True)
    parser.add_argument("--pred-file", required=True, help="Prediction file (.csv or .json).")
    parser.add_argument(
        "--benchmark-json",
        default=None,
        help="Optional benchmark JSON for strict subset filtering.",
    )
    parser.add_argument(
        "--out-prefix", default=None, help="Output prefix. Default uses prediction filename stem."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pred_df = _load_predictions(args.pred_file)
    if pred_df.empty:
        raise RuntimeError(f"No predictions loaded from {args.pred_file}.")
    if args.benchmark_json:
        bench_df = _load_benchmark_pairs(args.benchmark_json)
        if bench_df.empty:
            raise RuntimeError(f"Benchmark JSON has no QA pairs: {args.benchmark_json}")
        pred_df["smiles"] = pred_df["smiles"].astype(str)
        pred_df["question"] = pred_df["question"].astype(str)
        merged = pred_df.merge(
            bench_df[["smiles", "question", "gt"]],
            on=["smiles", "question"],
            how="inner",
            suffixes=("", "_bench"),
        )
        if "gt_bench" in merged.columns:
            merged["gt"] = merged["gt_bench"]
            merged = merged.drop(columns=["gt_bench"])
        pred_df = merged
    if pred_df.empty:
        raise RuntimeError("No rows left after benchmark filtering.")
    out_prefix = args.out_prefix
    if not out_prefix:
        out_prefix = os.path.splitext(args.pred_file)[0]
    if args.mode == "binary":
        summary = evaluate_binary_dataframe(pred_df, output_prefix=out_prefix)
    else:
        summary = evaluate_text_dataframe(pred_df, output_prefix=out_prefix)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
