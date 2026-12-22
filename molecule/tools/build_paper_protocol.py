import argparse
import json
import os
import shutil
import sys
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from pipeline.tasks.paper_metrics import BINARY_TASK_PATTERNS, TEXT_TASK_PATTERNS, match_task


def _pick_qa_file(dataset_dir: str) -> str:
    qa = os.path.join(dataset_dir, "QA.parquet")
    qa2 = os.path.join(dataset_dir, "QA_2.parquet")
    if os.path.exists(qa):
        return qa
    if os.path.exists(qa2):
        return qa2
    raise FileNotFoundError(f"No QA.parquet/QA_2.parquet under {dataset_dir}")


def _ensure_idx_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col in df.columns:
        return df
    out = df.reset_index().rename(columns={"index": col})
    return out


def _load_dataset_tables(
    dataset_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    qa = pd.read_parquet(_pick_qa_file(dataset_dir))
    smiles = pd.read_parquet(os.path.join(dataset_dir, "compound_smiles.parquet"))
    questions = pd.read_parquet(os.path.join(dataset_dir, "question_idx.parquet"))
    labels = pd.read_parquet(os.path.join(dataset_dir, "label2text.parquet"))
    smiles = _ensure_idx_col(smiles, "compound_idx")
    questions = _ensure_idx_col(questions, "question_idx")
    labels = _ensure_idx_col(labels, "label")
    return (qa, smiles, questions, labels)


def _assign_molecule_split(qa: pd.DataFrame, seed: int, split_col: str = "split") -> pd.DataFrame:
    out = qa.copy()
    molecules = out["compound_idx"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(molecules)
    n = len(molecules)
    n_train = int(round(n * 0.8))
    n_valid = int(round(n * 0.1))
    n_test = n - n_train - n_valid
    train_ids = set(molecules[:n_train])
    valid_ids = set(molecules[n_train : n_train + n_valid])
    test_ids = set(molecules[n_train + n_valid : n_train + n_valid + n_test])

    def _map(cid: int) -> str:
        if cid in train_ids:
            return "train"
        if cid in valid_ids:
            return "valid"
        return "test"

    out[split_col] = out["compound_idx"].map(_map)
    return out


def _copy_or_link(src: str, dst: str, copy_mode: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    if copy_mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def _write_protocol_dataset(
    src_dir: str, dst_dir: str, qa_out: pd.DataFrame, copy_mode: str
) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    qa_out.to_parquet(os.path.join(dst_dir, "QA.parquet"), index=False)
    for name in ["compound_smiles.parquet", "question_idx.parquet", "label2text.parquet"]:
        _copy_or_link(os.path.join(src_dir, name), os.path.join(dst_dir, name), copy_mode=copy_mode)


def _expand_records(
    qa: pd.DataFrame, smiles: pd.DataFrame, questions: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    smi = smiles[["compound_idx", "smiles"]].copy()
    qq = questions[["question_idx", "question"]].copy()
    aa = labels[["label", "text"]].copy().rename(columns={"text": "answer"})
    out = qa.merge(smi, on="compound_idx", how="left")
    out = out.merge(qq, on="question_idx", how="left")
    out = out.merge(aa, on="label", how="left")
    return out


def _question_in_patterns(question: str, patterns: Dict[str, List[str]]) -> bool:
    return match_task(question, patterns, default="other") != "other"


def _benchmark_json(df: pd.DataFrame) -> Dict[str, List[List[str]]]:
    out: Dict[str, List[List[str]]] = {}
    for smi, grp in df.groupby("smiles"):
        pairs = [[str(q), str(a)] for (q, a) in zip(grp["question"], grp["answer"])]
        out[str(smi)] = pairs
    return out


def _sample_molecules(
    records: pd.DataFrame, train_smiles: set, size: int, seed: int, patterns: Dict[str, List[str]]
) -> pd.DataFrame:
    data = records.copy()
    data = data[data["question"].map(lambda x: _question_in_patterns(str(x), patterns))]
    data = data[~data["smiles"].isin(train_smiles)]
    molecules = data["smiles"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(molecules)
    keep = set(molecules[: min(size, len(molecules))])
    return data[data["smiles"].isin(keep)].copy()


def _sample_cytotoxicity(
    records: pd.DataFrame, train_smiles: set, size: int, seed: int
) -> pd.DataFrame:
    data = records.copy()
    data["task"] = data["question"].map(
        lambda x: match_task(str(x), BINARY_TASK_PATTERNS, default="other")
    )
    data = data[data["task"].str.startswith("cytotoxicity_")]
    data = data[~data["smiles"].isin(train_smiles)]
    task_cnt = data.groupby("smiles")["task"].nunique().reset_index()
    full = set(task_cnt[task_cnt["task"] >= 3]["smiles"].tolist())
    rng = np.random.default_rng(seed)
    full_list = np.array(sorted(full))
    rng.shuffle(full_list)
    keep = list(full_list[: min(size, len(full_list))])
    if len(keep) < size:
        remain = np.array(sorted(set(task_cnt["smiles"]) - set(keep)))
        rng.shuffle(remain)
        keep.extend(remain[: size - len(keep)].tolist())
    return data[data["smiles"].isin(set(keep))].copy()


def _assert_no_leak(train_smiles: set, test_smiles: set, name: str) -> None:
    leak = sorted(train_smiles.intersection(test_smiles))
    if leak:
        raise RuntimeError(f"Leak detected in {name}: {len(leak)} molecules overlap with training.")


def _save_json(data: Dict, file: str) -> None:
    os.makedirs(os.path.dirname(file), exist_ok=True)
    with open(file, "w") as f:
        json.dump(data, f, indent=2)


def _split_stats(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    out = {}
    for split, grp in df.groupby("split"):
        out[str(split)] = {
            "n_rows": int(len(grp)),
            "n_molecules": int(grp["compound_idx"].nunique()),
        }
    return out


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build DrugChat paper-aligned protocol datasets and benchmarks."
    )
    parser.add_argument("--data-root", default="./data", help="Input dataset root.")
    parser.add_argument(
        "--out-root", default="./data", help="Output root for protocol datasets and benchmarks."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drugbank-text-size", type=int, default=572)
    parser.add_argument("--chembl-binary-size", type=int, default=385)
    parser.add_argument("--cytotoxicity-size", type=int, default=190)
    parser.add_argument(
        "--copy-mode",
        choices=["symlink", "copy"],
        default="symlink",
        help="How to stage index parquet files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    bench_dir = os.path.join(args.out_root, "benchmarks")
    os.makedirs(bench_dir, exist_ok=True)
    chembl_src = os.path.join(args.data_root, "chembl")
    drugbank_src = os.path.join(args.data_root, "drugbank")
    pubchem_src = os.path.join(args.data_root, "pubchem")
    cytotox_src = os.path.join(args.data_root, "cytotoxicity")
    (chembl_qa, chembl_smi, chembl_q, chembl_a) = _load_dataset_tables(chembl_src)
    (drug_qa, drug_smi, drug_q, drug_a) = _load_dataset_tables(drugbank_src)
    (pub_qa, pub_smi, pub_q, pub_a) = _load_dataset_tables(pubchem_src)
    (cyto_qa, cyto_smi, cyto_q, cyto_a) = _load_dataset_tables(cytotox_src)
    chembl_split = _assign_molecule_split(chembl_qa, seed=args.seed)
    drug_split = _assign_molecule_split(drug_qa, seed=args.seed + 1)
    pub_split = pub_qa.copy()
    pub_split["split"] = "train"
    chembl_dst = os.path.join(args.out_root, "chembl")
    drug_dst = os.path.join(args.out_root, "drugbank")
    pub_dst = os.path.join(args.out_root, "pubchem")
    cyto_dst = os.path.join(args.out_root, "cytotoxicity")
    _write_protocol_dataset(chembl_src, chembl_dst, chembl_split, args.copy_mode)
    _write_protocol_dataset(drugbank_src, drug_dst, drug_split, args.copy_mode)
    _write_protocol_dataset(pubchem_src, pub_dst, pub_split, args.copy_mode)
    cyto_out = cyto_qa.copy()
    if "split" not in cyto_out.columns:
        cyto_out["split"] = "test"
    _write_protocol_dataset(cytotox_src, cyto_dst, cyto_out, args.copy_mode)
    train_smiles = set()
    for qa, smi in [(chembl_split, chembl_smi), (drug_split, drug_smi), (pub_split, pub_smi)]:
        merged = qa[qa["split"] == "train"].merge(
            smi[["compound_idx", "smiles"]], on="compound_idx", how="left"
        )
        train_smiles.update(merged["smiles"].dropna().astype(str).tolist())
    drug_records = _expand_records(
        drug_split[drug_split["split"] == "test"], drug_smi, drug_q, drug_a
    )
    chembl_records = _expand_records(
        chembl_split[chembl_split["split"] == "test"], chembl_smi, chembl_q, chembl_a
    )
    cyto_records = _expand_records(cyto_out, cyto_smi, cyto_q, cyto_a)
    drug_text = _sample_molecules(
        drug_records,
        train_smiles=train_smiles,
        size=args.drugbank_text_size,
        seed=args.seed + 10,
        patterns=TEXT_TASK_PATTERNS,
    )
    chembl_bin = _sample_molecules(
        chembl_records,
        train_smiles=train_smiles,
        size=args.chembl_binary_size,
        seed=args.seed + 11,
        patterns={
            "oral": BINARY_TASK_PATTERNS["oral"],
            "parenteral": BINARY_TASK_PATTERNS["parenteral"],
            "topical": BINARY_TASK_PATTERNS["topical"],
            "prodrug": BINARY_TASK_PATTERNS["prodrug"],
        },
    )
    cyto_bin = _sample_cytotoxicity(
        cyto_records, train_smiles=train_smiles, size=args.cytotoxicity_size, seed=args.seed + 12
    )
    _assert_no_leak(
        train_smiles, set(drug_text["smiles"].astype(str).tolist()), "drugbank_free_text"
    )
    _assert_no_leak(train_smiles, set(chembl_bin["smiles"].astype(str).tolist()), "chembl_binary")
    _assert_no_leak(train_smiles, set(cyto_bin["smiles"].astype(str).tolist()), "cytotoxicity")
    drug_json = _benchmark_json(drug_text)
    chembl_json = _benchmark_json(chembl_bin)
    cyto_json = _benchmark_json(cyto_bin)
    _save_json(drug_json, os.path.join(bench_dir, "drugbank_free_text_test.json"))
    _save_json(chembl_json, os.path.join(bench_dir, "chembl_route_prodrug_test.json"))
    _save_json(cyto_json, os.path.join(bench_dir, "cytotoxicity_test.json"))
    drug_text.to_csv(os.path.join(bench_dir, "drugbank_free_text_test.csv"), index=False)
    chembl_bin.to_csv(os.path.join(bench_dir, "chembl_route_prodrug_test.csv"), index=False)
    cyto_bin.to_csv(os.path.join(bench_dir, "cytotoxicity_test.csv"), index=False)
    manifest = {
        "protocol": "paper_v1",
        "seed": args.seed,
        "datasets": {
            "chembl": {"path": chembl_dst, "split_stats": _split_stats(chembl_split)},
            "drugbank": {"path": drug_dst, "split_stats": _split_stats(drug_split)},
            "pubchem": {"path": pub_dst, "split_stats": _split_stats(pub_split)},
        },
        "benchmarks": {
            "drugbank_free_text": {
                "json": os.path.join(bench_dir, "drugbank_free_text_test.json"),
                "n_molecules": int(drug_text["smiles"].nunique()),
                "n_rows": int(len(drug_text)),
            },
            "chembl_route_prodrug": {
                "json": os.path.join(bench_dir, "chembl_route_prodrug_test.json"),
                "n_molecules": int(chembl_bin["smiles"].nunique()),
                "n_rows": int(len(chembl_bin)),
            },
            "cytotoxicity": {
                "json": os.path.join(bench_dir, "cytotoxicity_test.json"),
                "n_molecules": int(cyto_bin["smiles"].nunique()),
                "n_rows": int(len(cyto_bin)),
            },
        },
    }
    _save_json(manifest, os.path.join(args.out_root, "paper_protocol_manifest.json"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
