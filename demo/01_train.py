"""Step 1 - train a small detector on the public Construction-PPE dataset.

    python demo/01_train.py --work work --epochs 100

Weights stay in <work>/models (git-ignored). The summary with validation and
test metrics is written to demo/results/train_summary.json.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
from pathlib import Path

import _common as C


def _best_epoch(results_csv: Path) -> tuple[int, int]:
    rows = list(csv.DictReader(results_csv.read_text(encoding="utf-8").splitlines()))
    key = next(k for k in rows[0] if k.strip() == "metrics/mAP50-95(B)")
    best = max(range(len(rows)), key=lambda i: float(rows[i][key]))
    return len(rows), best + 1


def _metrics(model, data_yaml: Path, split: str, args, work: Path) -> dict:
    m = model.val(data=str(data_yaml), split=split, imgsz=args.imgsz, batch=args.batch,
                  plots=False, verbose=False, project=str(work / "runs"), name=f"val_{split}", exist_ok=True)
    names = model.names
    return {
        "mAP50": round(float(m.box.map50), 4),
        "mAP50-95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "per_class_mAP50-95": {names[int(c)]: round(float(v), 4)
                               for c, v in zip(m.box.ap_class_index, m.box.ap)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    ap.add_argument("--model", default="yolo26n.pt", help="public pretrained weights to start from")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    work = C.work_dir(args.work)
    data_yaml = C.dataset_yaml(work)
    counts = {s: len(C.split_images(work, s)) for s in C.SPLITS}
    print(f"dataset images: {counts}", flush=True)

    import torch
    import ultralytics
    from ultralytics import YOLO

    # Ultralytics downloads helper weights (start weights, AMP check) into the current
    # directory; working inside <work> keeps every weight file out of the repository.
    os.chdir(work)

    # a fresh run: Ultralytics appends to an existing results.csv when the run folder is reused
    shutil.rmtree(work / "runs" / "ppe", ignore_errors=True)
    for cache in (work / "datasets").rglob("*.cache"):  # label caches remember the old class count
        cache.unlink()

    model = YOLO(args.model)
    started = time.time()
    model.train(data=str(data_yaml), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                batch=args.batch, seed=args.seed, deterministic=True, project=str(work / "runs"),
                name="ppe", exist_ok=True, plots=False, device=args.device, verbose=False)
    minutes = round((time.time() - started) / 60, 1)

    run_dir = Path(model.trainer.save_dir)
    (work / "models").mkdir(exist_ok=True)
    best_pt = work / "models" / "best.pt"
    shutil.copy2(run_dir / "weights" / "best.pt", best_pt)
    epochs_run, best_epoch = _best_epoch(run_dir / "results.csv")

    best = YOLO(str(best_pt))
    summary = {
        "dataset": C.DATASET,
        "images": counts,
        "split": C.ensure_splits(work)["info"],
        "classes": C.class_names(work),
        "start_weights": args.model,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "epochs_run": epochs_run,
        "best_epoch_by_val_mAP50-95": best_epoch,
        "train_minutes": minutes,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "val": _metrics(best, data_yaml, "val", args, work),
        "test": _metrics(best, data_yaml, "test", args, work),
        "note": "best.pt = the epoch with the highest validation mAP50-95; test is only read after training.",
    }
    C.save_result("train_summary.json", summary)
    print(f"best.pt -> {best_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
