"""sitecv - a reference implementation of an on-site monitoring CV methodology.

The package is deliberately small and dependency-light (numpy + PyYAML):

- rules:     turn detections into hazard alerts (rule packs, k-of-n voting, cooldown)
- stream:    one grabber thread per camera, a capacity-1 hand-off slot, one inference loop
- metrics:   mAP50 / mAP50-95 and FP32-vs-INT8 box consistency
- gates:     release gate for quantized models and the non-regression gate for retraining
- mining:    hard-sample mining from video (evidence fusion, disagreement rules, rate limits)
- infer / quantize: OpenVINO inference and NNCF accuracy-aware INT8 (optional extras)
"""
__version__ = "0.1.0"
