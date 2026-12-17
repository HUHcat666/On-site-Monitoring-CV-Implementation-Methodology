"""Step 3 - how fast is it on an ordinary computer: FP32 vs INT8, CPU (and Intel GPU if present).

    python demo/03_benchmark.py --work work

Two timings per model, each 50 warm-up runs then 300 timed runs, LATENCY hint
(one request at a time, the way one inference loop serves several cameras):

- model_ms:       the network alone, on a fixed input
- end_to_end_ms:  letterbox + inference + decoding on real decoded test images
                  (JPEG decoding is left out: the grabber already hands over decoded frames)

Writes demo/results/benchmark.json.
"""
from __future__ import annotations

import argparse
import platform
import statistics
import time

import numpy as np

import _common as C
from sitecv.infer import decode, letterbox, to_input
from sitecv.stream import estimate_load


def _stats(ms: list[float]) -> dict:
    q = np.percentile(ms, [50, 95])
    return {"p50": round(float(q[0]), 2), "p95": round(float(q[1]), 2), "mean": round(statistics.fmean(ms), 2)}


def _model_only(compiled, size: int, warmup: int, runs: int) -> dict:
    request = compiled.create_infer_request()
    x = np.random.default_rng(0).random((1, 3, size, size), dtype=np.float32)
    times = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        request.infer({0: x})
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return _stats(times)


def _end_to_end(compiled, size: int, images: list[np.ndarray], warmup: int, runs: int) -> dict:
    request = compiled.create_infer_request()
    times = []
    for i in range(warmup + runs):
        img = images[i % len(images)]
        t0 = time.perf_counter()
        canvas, lb = letterbox(img, size)
        request.infer({0: to_input(canvas)})
        decode(request.get_output_tensor(0).data, lb, img.shape[1], img.shape[0], conf=0.25)
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return _stats(times)


def _integrated_gpus(core) -> list[str]:
    """Intel integrated graphics only: what a typical site PC has besides the CPU."""
    found = []
    for device in core.available_devices:
        if device.startswith("GPU"):
            try:
                if str(core.get_property(device, "DEVICE_TYPE")).endswith("INTEGRATED"):
                    found.append(device)
            except RuntimeError:
                pass
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second per camera for the capacity estimate")
    args = ap.parse_args()

    import openvino as ov

    work = C.work_dir(args.work)
    models = {"fp32": work / "models" / "fp32", "int8": work / "models" / "int8"}
    xmls = {k: next(v.glob("*.xml"), None) for k, v in models.items()}
    if not all(xmls.values()):
        raise SystemExit("exported models not found - run demo/02_quantize.py first")
    images = [C.read_image(p) for p in C.split_images(work, "test")]

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(work / "ov_cache")})
    devices = ["CPU"] + _integrated_gpus(core)
    results: dict = {}
    for device in devices:
        per_device: dict = {"name": core.get_property(device, "FULL_DEVICE_NAME")}
        for kind, xml in xmls.items():
            model = core.read_model(str(xml))
            size = int(model.inputs[0].get_partial_shape()[2].get_length())
            compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
            per_device[kind] = {"model_ms": _model_only(compiled, size, args.warmup, args.runs),
                                "end_to_end_ms": _end_to_end(compiled, size, images, args.warmup, args.runs)}
            print(device, kind, per_device[kind], flush=True)
        for part in ("model_ms", "end_to_end_ms"):
            per_device[f"int8_speedup_{part[:-3]}_p50"] = round(
                per_device["fp32"][part]["p50"] / per_device["int8"][part]["p50"], 2)
        results[device] = per_device

    int8_ms = results["CPU"]["int8"]["end_to_end_ms"]["p50"]
    per_camera = estimate_load([(args.fps, [int8_ms])])
    report = {
        "machine": {"cpu": results["CPU"]["name"], "os": f"{platform.system()} {platform.release()}"},
        "openvino": ov.__version__,
        "hint": "LATENCY",
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "results": results,
        "capacity_estimate": {
            "assumption": (f"one inference loop on the CPU, INT8 end-to-end p50, {args.fps:g} frames per second per "
                           "camera, one model; stream decoding, rule evaluation and alert delivery not included"),
            "load_per_camera": round(per_camera, 4),
            "cameras_below_warn_60pct": int(0.60 // per_camera),
            "cameras_below_reject_70pct": int(0.70 // per_camera),
        },
        "note": ("Developer laptop measurement on the public demo model; site computers and models differ. "
                 "On the integrated GPU OpenVINO computes the 'fp32' model in FP16 by default."),
    }
    C.save_result("benchmark.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
