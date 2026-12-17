# 工地监控 CV 落地方法论

[![tests](https://github.com/HUHcat666/On-site-Monitoring-CV-Implementation-Methodology/actions/workflows/tests.yml/badge.svg)](https://github.com/HUHcat666/On-site-Monitoring-CV-Implementation-Methodology/actions/workflows/tests.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

**On-site Monitoring CV Implementation Methodology** · [English](README.en.md)

把「工地摄像头怎么认出隐患、模型怎么越用越准、普通电脑怎么跑得动」写成公开教程和可运行代码。

> **一段话版本**：工地摄像头的画面先交给模型，模型只负责认出「有什么、在哪」（人、安全帽、吊物……）；再由规则包像安全员的检查表一样判断「算不算隐患」，连续多帧都成立才报警。现场的误报和漏报会回流成新的训练数据，新模型必须通过「不退步闸门」才能上线，所以越用越准。模型最后被压缩成 INT8，普通电脑只用 CPU 或核显也能同时盯多路摄像头。

## 三个问题，三个答案

| 问题 | 白话答案 | 文档 | 代码 |
| --- | --- | --- | --- |
| 摄像头怎么认出隐患？ | 模型是「眼睛」，规则包是「检查表」；多帧投票防误报，冷却防刷屏，模型缺哪类标签对应规则自动停用 | [04 规则层](docs/04-规则层：从认出东西到报出隐患.md) | `sitecv/rules/` |
| 模型怎么越用越准？ | 现场误报、漏报回流成难样本；训练题和考试题严格分开；新模型过「不退步闸门」才上线 | [01 数据飞轮](docs/01-总览与数据飞轮.md)、[02 分卷与难样本](docs/02-数据：分卷防泄题与难样本.md) | `sitecv/gates.py`、`sitecv/mining.py` |
| 普通电脑怎么跑得动？ | 转成 OpenVINO + INT8 精度感知量化，过出厂门槛才放行；一个识别循环轮流服务多路摄像头，过载先保主业务 | [03 模型与 INT8](docs/03-模型：best.pt与INT8.md)、[05 多路部署](docs/05-部署：一台电脑盯多路.md) | `sitecv/quantize.py`、`sitecv/infer.py`、`sitecv/stream/` |

## 演示结果

公开数据集 [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) + 开发笔记本（Intel Core Ultra 9 285HX）实测，**不代表任何现场效果**。全部数字来自 [`demo/results/`](demo/results/)，可以按下面的步骤复现。

| 项目 | 结果 |
| --- | --- |
| 训练：yolo26n，640 张训练图，100 轮 | test mAP50 0.753，mAP50-95 0.539 |
| INT8 精度感知量化 | test mAP50-95 0.5367 → 0.5303（掉 0.0064），与原模型框一致性 0.957，出厂门槛：通过 |
| 模型大小 | 10.0 MB → 3.35 MB |
| 纯推理耗时 p50：CPU / 核显 | 8.95 → 4.31 ms / 9.91 → 4.07 ms |
| 规则层判「未戴安全帽」（按图） | 召回 0.90，精确率 0.81（直接训练的 no_helmet 类别：0.77 / 0.98） |

规则层漏得少、误报多，直接类别正相反——原因和现场对策见 [04 规则层](docs/04-规则层：从认出东西到报出隐患.md#演示规则层-vs-直接训练违规类别)。

## 快速开始

```bash
git clone https://github.com/HUHcat666/On-site-Monitoring-CV-Implementation-Methodology.git
cd On-site-Monitoring-CV-Implementation-Methodology
pip install -e ".[test]"
python -m pytest                      # 纯 Python 单元测试，不需要模型和 GPU
python demo/00_rules_quickstart.py    # 1 秒：录好的检测序列 → 规则层 → 告警
```

完整演示（会下载约 650 MB 的公开数据集；训练建议用 NVIDIA GPU）：

```bash
pip install -e ".[train,deploy]"
python demo/01_train.py    --work work   # 下载数据集、分卷、训练（RTX 5090 Laptop 约 7 分钟）
python demo/02_quantize.py --work work   # 导出 OpenVINO、INT8 精度感知量化、出厂门槛
python demo/03_benchmark.py --work work  # CPU / 核显测速
python demo/04_rules_eval.py --work work # 规则层 vs 直接类别
```

数据集、模型和中间文件都放在 `work/`（已被 git 忽略），`demo/results/` 里只有数字。

## 目录

```text
sitecv/
  geometry.py      框的几何：IoU、头部 / 躯干区域、点在多边形内、框间距离
  rules/           规则层：YAML 规则包、五种通用规则、多帧投票与冷却、规则引擎
  stream/          多路取流：取流线程、单格槽、识别循环、过载降频、准入控制
  metrics.py       mAP50 / mAP50-95、FP32 与 INT8 的框一致性
  gates.py         出厂门槛、不退步闸门
  mining.py        多证据融合、分歧原因、感知哈希去重与限流
  infer.py         OpenVINO 推理（缩放、解码、非极大值抑制）
  quantize.py      导出 OpenVINO、NNCF 精度感知量化
configs/rules/     演示规则包（数值为示例值）
examples/          不含图片的检测序列，用于 1 秒演示
demo/              00–04 演示脚本与结果
docs/              五篇方法论文档
tests/             130 项单元测试
```

## 不包含什么

本仓库是**方法论 + 通用的参考实现 + 公开数据演示**，不是任何项目源码的子集：

- 不含任何项目现场的图片、视频和模型权重；
- 不含现场规则包、阈值、点位与摄像头配置，以及任何客户和人员信息；
- 仓库里的规则与阈值都是示例值或方法论的起点，换场景必须重新标定。

开发方式：VS Code + Claude Code 插件（AI 编程助手）；需求、架构与验收由作者把关。

## 相关仓库

- [leakfree-split](https://github.com/HUHcat666/yolo-train-val-test-)：train / val / test 防泄漏分卷工具（整组不拆、合成图只进 train）。

## 许可与致谢

- 代码：[AGPL-3.0](LICENSE)。演示调用 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（AGPL-3.0）。
- 演示数据：*Ultralytics Construction-PPE Dataset*, Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。运行时从官方地址下载，本仓库不分发任何图片；演示从其 train 中按近重复整组划出 20% 作为 test，其余未做改动。
- 预训练权重 yolo26n.pt 由 Ultralytics 提供，运行时下载。
- 推理与量化：[OpenVINO](https://github.com/openvinotoolkit/openvino)、[NNCF](https://github.com/openvinotoolkit/nncf)（Apache-2.0）。
