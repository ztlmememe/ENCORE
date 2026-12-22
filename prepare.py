"""Download one model or prepare data locally from pinned upstream sources."""

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent
WEIGHTS = {
    "qwen": "vision/qwen2.5-0.5b",
    "stablelm": "vision/stablelm-2-zephyr-1.6b",
    "phi": "vision/phi-2",
    "protein": "protein/Llama-3.1-8B-ENCORE",
    "molecule": "molecule/vicuna-7b",
}


def prepare(name, output):
    output.mkdir(exist_ok=True, parents=True)
    if name == "vision":
        for dataset, revision, filename in [
            (
                "liuhaotian/LLaVA-Pretrain",
                "70f9d1e5e1a697fe35830875cfc7de1dd590d727",
                "blip_laion_cc_sbu_558k.json",
            ),
            (
                "liuhaotian/LLaVA-Instruct-150K",
                "9d451dc7629cfe0469f6ae4432b765cd603d5fcb",
                "llava_v1_5_mix665k.json",
            ),
        ]:
            hf_hub_download(
                dataset,
                filename,
                repo_type="dataset",
                revision=revision,
                local_dir=output / "text_files",
            )
        print("Annotations ready. Follow the README for images and evaluation assets.")
    elif name == "protein":
        import pandas as pd

        for split in ("train", "validation", "test"):
            file = hf_hub_download(
                "habdine/Prot2Text-Data",
                f"data/{split}-00000-of-00001.parquet",
                repo_type="dataset",
                revision="96122499290b40ab9e0c3094164127961d2a015c",
            )
            dest = "val" if split == "validation" else split
            pd.read_parquet(file).to_csv(output / (dest + ".csv"), index=False)
    else:
        raw = output / "raw"
        files = [
            f"{name}/{table}.parquet"
            for name in ("chembl", "drugbank", "pubchem", "cytotoxicity")
            for table in (
                "QA_2" if name == "pubchem" else "QA",
                "compound_smiles",
                "label2text",
                "question_idx",
            )
        ]
        snapshot_download(
            "youweiliang/drugchat",
            revision="e8650b38cb7e908894b1e2a2c9cdbc636643607d",
            repo_type="dataset",
            allow_patterns=files,
            local_dir=raw,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "molecule/tools/build_paper_protocol.py"),
                "--data-root",
                str(raw),
                "--out-root",
                str(output / "protocol"),
                "--seed",
                "42",
                "--copy-mode",
                "copy",
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["weights", "data"])
    parser.add_argument("name", choices=[*WEIGHTS, "vision"])
    args = parser.parse_args()
    if args.action == "weights":
        if args.name not in WEIGHTS:
            parser.error("Choose qwen, stablelm, phi, protein or molecule")
        snapshot_download(
            "tianle233/ENCORE",
            repo_type="model",
            revision="4261c585eefa022dbc1bb98354ab8ba01b76401a",
            allow_patterns=[WEIGHTS[args.name] + "/**"],
            local_dir=ROOT / "weights",
        )
    else:
        if args.name not in ("vision", "protein", "molecule"):
            parser.error("Choose vision, protein or molecule")
        prepare(args.name, ROOT / "data" / args.name)
