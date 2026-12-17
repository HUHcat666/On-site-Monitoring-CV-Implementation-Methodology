# On-site Monitoring CV Implementation Methodology

[![tests](https://github.com/HUHcat666/On-site-Monitoring-CV-Implementation-Methodology/actions/workflows/tests.yml/badge.svg)](https://github.com/HUHcat666/On-site-Monitoring-CV-Implementation-Methodology/actions/workflows/tests.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

[中文](README.md) · How a construction-site camera system recognises hazards, gets better with use, and runs on an ordinary PC — written up as a methodology (docs are in Chinese) with a tested reference implementation and a public-data demo.

> **In one paragraph**: the detector only answers *what is in the picture and where* (person, helmet, suspended load ...). A rule pack, like a safety officer's checklist, decides *whether that is a hazard*, and only alerts when it holds over several frames. False alarms and misses from the site flow back as new training data, and a new model ships only if it passes a non-regression gate. The model is quantized to INT8 so a PC with just a CPU or integrated graphics can watch several cameras.

## What is inside

| Question | Short answer | Docs | Code |
| --- | --- | --- | --- |
| How does a camera find a hazard? | model = eyes, rule pack = checklist; k-of-n voting against flicker, cooldown against floods, rules switch off when the model lacks a class | [04](docs/04-规则层：从认出东西到报出隐患.md) | `sitecv/rules/` |
| How does the model improve with use? | field false alarms / misses become hard samples; train / val / test never mix; a non-regression gate guards every release | [01](docs/01-总览与数据飞轮.md), [02](docs/02-数据：分卷防泄题与难样本.md) | `sitecv/gates.py`, `sitecv/mining.py` |
| How does it run on an ordinary PC? | OpenVINO + NNCF accuracy-aware INT8 behind a release gate; one inference loop serves all cameras, sheds secondary work under overload | [03](docs/03-模型：best.pt与INT8.md), [05](docs/05-部署：一台电脑盯多路.md) | `sitecv/quantize.py`, `sitecv/infer.py`, `sitecv/stream/` |

## Demo results

Public [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) data on a developer laptop (Intel Core Ultra 9 285HX). **Not a statement about any real site.** Every number comes from [`demo/results/`](demo/results/).

| Item | Result |
| --- | --- |
| Training: yolo26n, 640 train images, 100 epochs | test mAP50 0.753, mAP50-95 0.539 |
| Accuracy-aware INT8 | test mAP50-95 0.5367 → 0.5303 (−0.0064), box consistency with FP32 0.957, release gate: pass |
| Model size | 10.0 MB → 3.35 MB |
| Model-only latency p50, CPU / iGPU | 8.95 → 4.31 ms / 9.91 → 4.07 ms |
| Rule layer, "no helmet", per image | recall 0.90, precision 0.81 (the model's own no_helmet class: 0.77 / 0.98) |

## Quick start

```bash
git clone https://github.com/HUHcat666/On-site-Monitoring-CV-Implementation-Methodology.git
cd On-site-Monitoring-CV-Implementation-Methodology
pip install -e ".[test]"
python -m pytest                      # pure-Python unit tests, no model or GPU needed
python demo/00_rules_quickstart.py    # 1 second: recorded detections -> rule layer -> alerts
```

Full demo (downloads the ~650 MB public dataset; an NVIDIA GPU is recommended for training):

```bash
pip install -e ".[train,deploy]"
python demo/01_train.py    --work work
python demo/02_quantize.py --work work
python demo/03_benchmark.py --work work
python demo/04_rules_eval.py --work work
```

## Not included

This is a methodology, a general reference implementation and a public-data demo — not a subset of any project's code. No site images, videos or weights; no site rule packs, thresholds, camera configurations, customer or personal data. Rule values are examples or starting points and must be recalibrated per site. Developed with VS Code + Claude Code (AI coding assistant); requirements, architecture and acceptance by the author.

Related: [leakfree-split](https://github.com/HUHcat666/yolo-train-val-test-), a leak-free train / val / test splitter.

## License and credits

- Code: [AGPL-3.0](LICENSE). The demo uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Demo data: *Ultralytics Construction-PPE Dataset*, Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Downloaded at run time from the official URL; no images are redistributed. The demo carves 20 % of its train split (near-duplicate groups kept whole) into a test split; nothing else is changed.
- Pretrained yolo26n.pt weights by Ultralytics, downloaded at run time.
- [OpenVINO](https://github.com/openvinotoolkit/openvino) and [NNCF](https://github.com/openvinotoolkit/nncf) (Apache-2.0).
