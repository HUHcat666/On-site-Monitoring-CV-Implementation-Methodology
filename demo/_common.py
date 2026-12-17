"""Shared helpers for the demo scripts.

The demo only uses public material: the Ultralytics Construction-PPE dataset
(downloaded from its GitHub release; images and labels are CC BY 4.0 according
to the README inside the archive) and the public yolo26n weights.
Everything heavy (dataset, runs, weights, exported models) lives under the work
directory, which is git-ignored. Result files written to demo/results/ contain
numbers only: no absolute paths, no images.

Three papers, never mixed: train (learn), val (tune and pick best.pt), test
(read once, after training). If the archive ships no test split, one is carved
out of train with near-duplicate groups kept whole, so no near-identical image
can sit on both sides.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sitecv.infer import Letterbox, decode, letterbox, to_input  # noqa: E402

RESULTS = REPO / "demo" / "results"
DATA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
DATASET = "Ultralytics Construction-PPE (Ultralytics team, CC BY 4.0)"
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TEST_FRACTION = 0.2
MAX_HAMMING = 6


def work_dir(arg: str | None) -> Path:
    """Work directory: --work, else $SITECV_WORK, else <repo>/work (git-ignored)."""
    path = Path(arg or os.environ.get("SITECV_WORK") or (REPO / "work")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def download(url: str, target: Path, retries: int = 6) -> None:
    """Resumable download (HTTP Range) with retries; honours HTTPS_PROXY."""
    part = target.with_name(target.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                with open(part, mode) as out:
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
            part.replace(target)
            return
        except OSError as exc:  # URLError, timeouts and resets are all OSError
            print(f"download interrupted ({exc}); retry {attempt}/{retries}", flush=True)
            time.sleep(3)
    raise SystemExit(f"download failed; put the zip at {target} by hand and rerun")


def _find_root(base: Path) -> Path | None:
    for candidate in [base / "construction-ppe", base, *base.glob("*/")]:
        if (candidate / "images" / "train").is_dir():
            return candidate
    return None


def ensure_dataset(work: Path) -> Path:
    """Download and unpack Construction-PPE into <work>/datasets once."""
    base = work / "datasets"
    root = _find_root(base) if base.exists() else None
    if root:
        return root
    base.mkdir(parents=True, exist_ok=True)
    archive = base / "construction-ppe.zip"
    if not archive.exists():
        print(f"downloading {DATA_URL}", flush=True)
        download(DATA_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(base)
    root = _find_root(base)
    if root is None:
        raise SystemExit(f"unexpected archive layout in {base}")
    return root


def class_names(work: Path) -> list[str]:
    """Class names in id order, read from the data.yaml shipped inside the archive.

    The archive is the source of truth: dataset versions differ in class count and
    order, and a hard-coded list silently mislabels every class after the first
    difference (and drops images whose ids fall outside the list).
    """
    import yaml
    names = yaml.safe_load((ensure_dataset(work) / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    return [str(n) for n in names]


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _gray(path: Path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((256, 256))
        return np.asarray(im)


def ensure_splits(work: Path) -> dict:
    """Return {'train': [...], 'val': [...], 'test': [...], 'info': {...}} with image paths."""
    root = ensure_dataset(work)
    images = root / "images"
    if (images / "test").is_dir():
        lists = {s: _images_in(images / s) for s in SPLITS}
        return {**lists, "info": {"test_split": "shipped with the dataset"}}
    split_dir = work / "datasets" / "splits"
    info_file = split_dir / "info.json"
    if not info_file.exists():
        from sitecv.mining import group_near_duplicates, phash
        pool = _images_in(images / "train")
        hashes = [phash(_gray(p)) for p in pool]
        groups = group_near_duplicates(hashes, MAX_HAMMING)
        # deterministic order that does not depend on file listing order
        groups.sort(key=lambda g: hashlib.sha1(pool[g[0]].name.encode()).hexdigest())
        target = round(len(pool) * TEST_FRACTION)
        test_idx: list[int] = []
        for g in groups:
            if len(test_idx) >= target:
                break
            test_idx += g
        chosen = set(test_idx)
        split_dir.mkdir(parents=True, exist_ok=True)
        for name, idx in (("train", [i for i in range(len(pool)) if i not in chosen]), ("test", sorted(chosen))):
            (split_dir / f"{name}.txt").write_text("\n".join(pool[i].as_posix() for i in idx) + "\n", encoding="utf-8")
        info = {"test_split": f"carved from the shipped train split: {TEST_FRACTION:.0%} of images, "
                              f"pHash near-duplicate groups (hamming <= {MAX_HAMMING}) kept whole",
                "train_pool": len(pool), "groups": len(groups),
                "multi_image_groups": sum(1 for g in groups if len(g) > 1),
                "largest_group": max(len(g) for g in groups)}
        info_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
    info = json.loads(info_file.read_text(encoding="utf-8"))
    read = lambda name: [Path(x) for x in (split_dir / f"{name}.txt").read_text(encoding="utf-8").split()]  # noqa: E731
    return {"train": read("train"), "val": _images_in(images / "val"), "test": read("test"), "info": info}


def dataset_yaml(work: Path) -> Path:
    """Write a dataset yaml with absolute paths, so no global settings are touched."""
    root = ensure_dataset(work)
    splits = ensure_splits(work)
    split_dir = work / "datasets" / "splits"
    train = (split_dir / "train.txt").as_posix() if (split_dir / "train.txt").exists() else "images/train"
    test = (split_dir / "test.txt").as_posix() if (split_dir / "test.txt").exists() else "images/test"
    lines = [f"path: {root.as_posix()}", f"train: {train}", "val: images/val", f"test: {test}", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(class_names(work))]
    target = work / "datasets" / "construction-ppe.local.yaml"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert splits["test"], "test split is empty"
    return target


def split_images(work: Path, split: str) -> list[Path]:
    return ensure_splits(work)[split]


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_yolo_labels(image: Path, width: int, height: int):
    """Ground-truth boxes as (cls, x1, y1, x2, y2) in pixels."""
    path = label_path(image)
    boxes = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
            boxes.append((cls, (cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def read_image(path: Path) -> np.ndarray:
    """BGR image; imdecode also copes with non-ASCII paths on Windows."""
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {path.name}")
    return img


@dataclass
class Sample:
    """One evaluation image, letterboxed once and kept in memory."""
    name: str
    canvas: np.ndarray
    lb: Letterbox
    width: int
    height: int
    gt: np.ndarray  # (M, 5) cls, x1, y1, x2, y2 in original pixels

    def tensor(self) -> np.ndarray:
        return to_input(self.canvas)


def load_samples(paths: list[Path], imgsz: int = 640) -> list[Sample]:
    samples = []
    for path in paths:
        img = read_image(path)
        h, w = img.shape[:2]
        canvas, lb = letterbox(img, imgsz)
        gt = np.array(read_yolo_labels(path, w, h), dtype=np.float64).reshape(-1, 5)
        samples.append(Sample(path.name, canvas, lb, w, h, gt))
    return samples


def run_model(compiled, samples: list[Sample], conf: float) -> list[np.ndarray]:
    """Detections (N, 6) per sample from a compiled OpenVINO model."""
    request = compiled.create_infer_request()
    preds = []
    for s in samples:
        request.infer({0: s.tensor()})
        preds.append(decode(request.get_output_tensor(0).data, s.lb, s.width, s.height, conf=conf))
    return preds


def by_name(report: dict, names: list[str]) -> dict:
    """evaluate() report with class ids replaced by class names."""
    return {**report, "per_class": {names[int(k)]: v for k, v in report["per_class"].items()}}


def load_result(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save_result(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO).as_posix()}")
    return path
