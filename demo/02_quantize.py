"""Step 2 - best.pt -> OpenVINO FP32 -> INT8 with accuracy control -> release gate.

    python demo/02_quantize.py --work work

- calibration:      300 train images (activation statistics only, labels unused)
- accuracy control: the val split; NNCF keeps the mAP50-95 drop within 0.01 (absolute)
                    by returning the most sensitive layers to floating point
- release gate:     FP32 vs INT8 on the test split, which neither training nor
                    quantization ever saw

Models stay in <work>/models (git-ignored); numbers go to demo/results/quantize_report.json.
"""
from __future__ import annotations

import argparse
import random
import time

import _common as C
from sitecv.gates import release_gate
from sitecv.metrics import box_consistency, evaluate
from sitecv.quantize import export_openvino, ir_size_mb, quantize_accuracy_aware, save_ir

CRITICAL = ["Person", "helmet", "vest"]  # the classes the PPE rule pack depends on


def _short(report: dict) -> dict:
    return {"mAP50": report["mAP50"], "mAP50-95": report["mAP50-95"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--max-drop", type=float, default=0.01)
    ap.add_argument("--max-iter", type=int, default=50)
    args = ap.parse_args()

    work = C.work_dir(args.work)
    best_pt = work / "models" / "best.pt"
    if not best_pt.exists():
        raise SystemExit("models/best.pt not found - run demo/01_train.py first")
    names = C.class_names(work)

    import nncf
    import openvino as ov

    t0 = time.time()
    fp32_xml = export_openvino(best_pt, args.imgsz, work / "models" / "fp32")
    export_s = time.time() - t0

    train = C.split_images(work, "train")
    calib = C.load_samples(random.Random(0).sample(train, min(args.calib, len(train))), args.imgsz)
    val = C.load_samples(C.split_images(work, "val"), args.imgsz)
    test = C.load_samples(C.split_images(work, "test"), args.imgsz)
    print(f"calibration {len(calib)} / val {len(val)} / test {len(test)} images", flush=True)

    def validate(compiled, items) -> float:
        items = list(items)
        return evaluate(C.run_model(compiled, items, conf=0.001), [s.gt for s in items])["mAP50-95"]

    t0 = time.time()
    int8_model = quantize_accuracy_aware(fp32_xml, calib, val, to_input=lambda s: s.tensor(), validate=validate,
                                         max_drop=args.max_drop, max_iterations=args.max_iter,
                                         subset_size=len(calib))
    quantize_s = time.time() - t0
    int8_xml = save_ir(int8_model, work / "models" / "int8" / "model.xml", metadata_from=fp32_xml)

    core = ov.Core()
    compiled = {"fp32": core.compile_model(str(fp32_xml), "CPU"), "int8": core.compile_model(str(int8_xml), "CPU")}
    reports, consistency = {}, None
    for split, samples in (("val", val), ("test", test)):
        preds = {k: C.run_model(m, samples, conf=0.001) for k, m in compiled.items()}
        gts = [s.gt for s in samples]
        reports[split] = {k: C.by_name(evaluate(p, gts, class_ids=range(len(names))), names) for k, p in preds.items()}
        if split == "test":
            consistency = box_consistency(preds["fp32"], preds["int8"], iou_thr=0.5, conf=0.25)

    test_fp32, test_int8 = reports["test"]["fp32"], reports["test"]["int8"]
    gate = release_gate(test_fp32, test_int8, consistency, critical_classes=CRITICAL)
    report = {
        "openvino": ov.__version__,
        "nncf": nncf.__version__,
        "method": (f"nncf.quantize_with_accuracy_control, preset MIXED, drop_type ABSOLUTE, max_drop {args.max_drop}, "
                   f"max_iterations {args.max_iter}; box arithmetic of the detection head kept in floating point"),
        "calibration_images": len(calib),
        "accuracy_control_split": f"val ({len(val)} images), metric mAP50-95 from sitecv.metrics",
        "gate_split": f"test ({len(test)} images), never seen by training or quantization",
        "size_mb": {"fp32": ir_size_mb(fp32_xml), "int8": ir_size_mb(int8_xml)},
        "seconds": {"export": round(export_s, 1), "quantize": round(quantize_s, 1)},
        "val": {k: _short(v) for k, v in reports["val"].items()},
        "test": {**{k: _short(v) for k, v in reports["test"].items()}, "box_consistency": round(consistency, 4)},
        "critical_classes_test_AP50-95": {n: {"fp32": test_fp32["per_class"][n]["AP50-95"],
                                              "int8": test_int8["per_class"][n]["AP50-95"]} for n in CRITICAL},
        "release_gate": gate.to_dict(),
        "per_class_test_AP50-95": {n: {"fp32": test_fp32["per_class"][n]["AP50-95"],
                                       "int8": test_int8["per_class"][n]["AP50-95"]} for n in names},
        "note": ("mAP comes from sitecv.metrics (COCO 101-point) on both sides of every comparison; "
                 "it differs slightly from the Ultralytics numbers in train_summary.json."),
    }
    C.save_result("quantize_report.json", report)
    print(f"test mAP50-95 fp32 {test_fp32['mAP50-95']} -> int8 {test_int8['mAP50-95']}, "
          f"consistency {consistency:.3f}, gate: {gate.verdict} {list(gate.reasons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
