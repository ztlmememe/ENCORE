"""Fetch training images from LLaVA's sources and keep only referenced files."""

import json
import shutil
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from tqdm import tqdm

# LLaVA annotations use different directories for images with identical filenames.
ARCHIVES = {
    "pretrain": (
        "liuhaotian/LLaVA-Pretrain",
        "70f9d1e5e1a697fe35830875cfc7de1dd590d727",
        "images.zip",
    ),
    "coco/train2017": (
        "https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip",
        19336861798,
    ),
    "gqa/images": ("https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip", 21817965542),
    "ocr_vqa/images": (
        "weizhiwang/llava_v15_instruction_images",
        "3497ab84b6059214a443a41e80ce98d46f2d67cf",
        "ocr_vqa_images_llava_v15.zip",
    ),
    "textvqa/train_images": (
        "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip",
        7072297970,
    ),
    "vg/VG_100K": ("https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip", 9731705982),
    "vg/VG_100K_2": ("https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip", 5471658058),
}


def archive(spec, cache):
    if len(spec) == 3:
        name, revision, file = spec
        return Path(hf_hub_download(name, file, repo_type="dataset", revision=revision))
    url, size = spec
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.split("/")[-1]
    if path.exists() and path.stat().st_size == size:
        return path
    part = path.with_suffix(".zip.part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(url, headers=headers, stream=True, timeout=(20, 180)) as response:
        response.raise_for_status()
        if response.status_code == 200:
            offset = 0
        elif not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise ValueError(f"Unexpected download range for {url}")
        with (
            part.open("ab" if offset else "wb") as out,
            tqdm(total=size, initial=offset, unit="B", unit_scale=True, desc=path.name) as progress,
        ):
            for chunk in response.iter_content(4 << 20):
                out.write(chunk)
                progress.update(len(chunk))
    if part.stat().st_size != size:
        raise ValueError(f"Incomplete or changed archive {url}. Expected {size} bytes.")
    part.replace(path)
    return path


def extract(file, missing):
    with zipfile.ZipFile(file) as z:
        for entry in z.infolist():
            dest = missing.get(entry.filename.rsplit("/", 1)[-1])
            if dest is None or entry.is_dir() or "__MACOSX" in entry.filename:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".jpg.part")
            with z.open(entry) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)
            del missing[dest.name]
    if missing:
        raise ValueError(f"{file.name} lacks {len(missing)} required images")


def prepare_images(root, source):
    for stage, spec in source.items():
        groups = {}
        rows = json.loads((root / "text_files" / spec["file"]).read_bytes())
        for row in rows:
            if "image" not in row:
                continue
            relative = Path(row["image"])
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".jpg":
                raise ValueError("Unexpected image path")
            group = "pretrain" if stage == "pretrain" else relative.parent.as_posix()
            base = root / "llava/llava_pretrain/images" if stage == "pretrain" else root
            names = groups.setdefault(group, {})
            dest = base / relative
            if names.setdefault(dest.name, dest) != dest:
                raise ValueError(f"Conflicting filenames in {group}")
        del rows
        for group, paths in groups.items():
            missing = {
                name: p for name, p in paths.items() if not p.is_file() or not p.stat().st_size
            }
            if missing:
                extract(archive(ARCHIVES[group], root / ".archives" / group), missing)
            print(f"{group} has {len(paths)} referenced files")
