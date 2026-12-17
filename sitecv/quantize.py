"""INT8 with accuracy control (NNCF), the way a release pipeline should do it.

Plain post-training quantization squeezes every layer to 8 bits and hopes for
the best. Accuracy-aware quantization keeps a validation metric in the loop:
after quantizing, it measures the metric, ranks the layers that hurt most and
puts them back to floating point one group at a time, until the drop is within
`max_drop` (absolute) or the iteration budget runs out.

The decision to ship is NOT made here: run the release gate (sitecv.gates) on a
test set the quantizer never saw.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable


def export_openvino(weights: str | Path, imgsz: int, out_dir: str | Path) -> Path:
    """best.pt -> FP32 OpenVINO IR (.xml structure + .bin weights) via the Ultralytics exporter."""
    from ultralytics import YOLO
    exported = Path(YOLO(str(weights)).export(format="openvino", imgsz=imgsz, half=False, int8=False,
                                               dynamic=False, verbose=False))
    target = Path(out_dir)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(exported, target)
    return next(target.glob("*.xml"))


def head_ignored_scope(model: Any) -> Any:
    """Keep the detection head's box arithmetic in floating point.

    The last numbered block of the network decodes boxes (additions, scaling,
    sigmoid); 8-bit rounding there moves box edges, so those ops are excluded.
    """
    import nncf
    indices = [int(m.group(1)) for op in model.get_ops()
               for m in [re.search(r"model\.(\d+)", op.get_friendly_name())] if m]
    if not indices:
        return nncf.IgnoredScope(types=["Sigmoid"], validate=False)
    head = f"model.{max(indices)}"
    return nncf.IgnoredScope(
        patterns=[rf".*{head}/.*/Add", rf".*{head}/.*/Sub.*", rf".*{head}/.*/Mul.*", rf".*{head}/.*/Div.*",
                  rf".*{head}\.dfl.*"],
        types=["Sigmoid"], validate=False)


def quantize_accuracy_aware(fp32_xml: str | Path, calibration_items: Iterable, validation_items: Iterable,
                            to_input: Callable[[Any], Any], validate: Callable[[Any, Iterable], float],
                            max_drop: float = 0.01, max_iterations: int = 50, subset_size: int = 300,
                            preset: str = "mixed") -> Any:
    """Return the quantized ov.Model.

    calibration_items: raw items, turned into model inputs by `to_input`.
    validation_items:  raw items handed to `validate(compiled_model, items) -> metric`
                       (higher is better, e.g. mAP50-95).
    """
    import nncf
    import openvino as ov
    from nncf.quantization.advanced_parameters import AdvancedAccuracyRestorerParameters

    model = ov.Core().read_model(str(fp32_xml))
    calibration = nncf.Dataset(list(calibration_items), to_input)
    validation = nncf.Dataset(list(validation_items))
    return nncf.quantize_with_accuracy_control(
        model,
        calibration_dataset=calibration,
        validation_dataset=validation,
        validation_fn=validate,
        max_drop=max_drop,
        drop_type=nncf.DropType.ABSOLUTE,
        preset=nncf.QuantizationPreset.MIXED if preset == "mixed" else nncf.QuantizationPreset.PERFORMANCE,
        subset_size=subset_size,
        ignored_scope=head_ignored_scope(model),
        advanced_accuracy_restorer_parameters=AdvancedAccuracyRestorerParameters(max_num_iterations=max_iterations),
    )


def save_ir(model: Any, xml_path: str | Path, metadata_from: str | Path | None = None) -> Path:
    """Write the IR (and copy the exporter's metadata.yaml so class names travel with it)."""
    import openvino as ov
    xml_path = Path(xml_path)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(xml_path), compress_to_fp16=False)
    if metadata_from:
        meta = Path(metadata_from).with_name("metadata.yaml")
        if meta.exists():
            shutil.copy2(meta, xml_path.with_name("metadata.yaml"))
    return xml_path


def ir_size_mb(xml_path: str | Path) -> float:
    p = Path(xml_path)
    return round((p.stat().st_size + p.with_suffix(".bin").stat().st_size) / 1e6, 2)
