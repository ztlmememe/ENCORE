"""Fetch ENCORE checkpoints or prepare one modality's data."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent
REPO = "tianle233/ENCORE"
DATA_REVISION = "7a8a65251dd68c585759f55f51140a367dbe7b6b"
WEIGHTS = {
    "qwen": "vision/qwen2.5-0.5b",
    "stablelm": "vision/stablelm-2-zephyr-1.6b",
    "phi": "vision/phi-2",
    "protein": "protein/Llama-3.1-8B-ENCORE",
    "molecule": "molecule/vicuna-7b",
}


def verify(file, expected):
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {file}")


def get_dataset_file(repo, revision, name):
    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision))


def install(src, dest, digest):
    if dest.is_file():
        verify(dest, digest)
        return
    verify(src, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    shutil.copyfile(src, tmp)
    tmp.replace(dest)


def prepare_drugbank(output):
    """Join DrugChat answers locally in the original benchmark order."""
    import pandas as pd

    source = json.loads((output / "source.json").read_text())
    bank = output / "protocol/drugbank"
    for name, digest in source["sha256"].items():
        if not name.startswith("drugbank/"):
            continue
        src = get_dataset_file(source["repo"], source["revision"], name)
        if name == "drugbank/QA.parquet":
            verify(src, digest)
            qa = pd.read_parquet(src)
        else:
            install(src, bank / Path(name).name, digest)
    keys = ["compound_idx", "question_idx"]
    splits = pd.read_csv(bank / "splits.csv")
    if not qa[keys].equals(splits[keys]):
        raise ValueError("DrugBank row identity mismatch")
    qa["split"] = splits["split"]
    qa.to_parquet(bank / "QA.parquet", index=False)

    rows = pd.read_csv(bank / "evaluation.csv")
    joined = rows.merge(qa[qa.split == "test"], how="left", on=keys, validate="one_to_one")
    for file, key in [
        ("compound_smiles", "compound_idx"),
        ("question_idx", "question_idx"),
        ("label2text", "label"),
    ]:
        table = pd.read_parquet(bank / (file + ".parquet"))
        if key not in table:
            table = table.rename_axis(key).reset_index()
        joined = joined.merge(table, on=key, how="left", validate="many_to_one")
    if len(joined) != 835 or joined[["smiles", "question", "text"]].isna().any().any():
        raise ValueError("Incomplete DrugBank benchmark")
    samples = {}
    for row in joined.itertuples():
        samples.setdefault(row.smiles, []).append([row.question, row.text])
    dest = output / "protocol/benchmarks/drugbank_free_text_test.json"
    dest.write_text(json.dumps(dict(sorted(samples.items())), indent=2), encoding="utf-8")


def prepare(name, output, images=False):
    manifest = json.loads(get_dataset_file(REPO, DATA_REVISION, "checksums.json").read_text())
    for path, digest in manifest.items():
        if not path.startswith(name + "/"):
            continue
        if name == "vision" and path.endswith(".parquet"):
            continue
        dest = output / Path(path).relative_to(name)
        install(get_dataset_file(REPO, DATA_REVISION, path), dest, digest)
    if name == "molecule":
        prepare_drugbank(output)
    if name == "vision":
        # Only the upstream files contain every original conversation.
        source = json.loads((output / "source.json").read_text())
        for spec in source.values():
            file = spec["file"]
            dest = output / "text_files" / file
            if dest.exists():
                verify(dest, spec["sha256"])
            else:
                install(
                    get_dataset_file(spec["repo"], spec["revision"], file), dest, spec["sha256"]
                )
        if images:
            from vision.fetch_images import prepare_images

            prepare_images(output, source)
        else:
            print("Annotations verified. Add --images to download missing training images.")
    print(f"Prepared {name} in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["weights", "data"])
    parser.add_argument("name", choices=[*WEIGHTS, "vision"])
    parser.add_argument(
        "--images",
        action="store_true",
        help="Also fetch vision training images from upstream archives.",
    )
    parser.add_argument(
        "--data", type=Path, help="Destination for one modality. Defaults to data/<name>."
    )
    args = parser.parse_args()
    if args.images and (args.action, args.name) != ("data", "vision"):
        parser.error("--images applies only to data vision")
    if args.action == "weights":
        if args.name not in WEIGHTS or args.data:
            parser.error("Choose qwen, stablelm, phi, protein or molecule without --data")
        snapshot_download(
            REPO,
            repo_type="model",
            revision="4261c585eefa022dbc1bb98354ab8ba01b76401a",
            allow_patterns=[WEIGHTS[args.name] + "/**"],
            local_dir=ROOT / "weights",
        )
    else:
        if args.name not in ("vision", "protein", "molecule"):
            parser.error("Choose vision, protein or molecule")
        prepare(args.name, (args.data or ROOT / "data" / args.name).resolve(), args.images)
