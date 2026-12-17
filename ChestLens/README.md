---
title: ChestLens Research Workbench
emoji: 🩻
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
---

# ChestLens Research Workbench

A working chest X-ray research project with trained weights, an offline-capable interview demo, reproducible training code, a FastAPI service and a React dashboard. It scores four findings on de-identified frontal radiographs. It also shows how often those scores produced false alarms and missed findings. The outputs are research scores. Clinical use would require independent validation.

[Open the private hosted demo](https://chestlens-research-workbench.mauvehake4096.chatgpt.site) from the owning ChatGPT account, or present the offline copy below. The public-hosting instructions use your own account.

## Open it on Windows

1. Download the complete release ZIP. Right-click **Extract All** and choose a folder, such as Documents. Open the extracted **ChestLens** folder.
2. Double-click **Start-ChestLens.cmd**. This mode only needs Python 3.10 or newer and a modern browser such as Edge or Chrome. It serves all files from your computer, including the trained model. The first upload loads approximately 26 MB of local model weights and the inference runtime.
3. Select an example, click a finding to show its heatmap, then open **Validation lab**. To try a file yourself, use a de-identified frontal chest X-ray in PNG or JPEG format. The five examples in `public/research/case-*.png` can also be uploaded.
4. Keep the command window open while using the demo. Press Ctrl+C in that window to stop. If the browser does not open automatically, use the local address printed in the window.

To run from a terminal on Linux or macOS, use `python3 scripts/serve_demo.py`. The release includes the built dashboard. A fresh Git clone requires the frontend build in the deployment guide.

## Measured release

| Partition | Unique scans | Patients |
|---|---:|---:|
| Training | 6,638 | 2,142 |
| Validation | 1,472 | 469 |
| Held-out test | 2,559 | 128 |

There are 10,669 scans and 2,739 distinct patients. All images from one patient stay in one partition. Two identical resized image arrays were removed. Source shards are fixed by revision and SHA-256 in `data/sources.json`. The fold is a subset of the NIH collection. The selected test shard has many follow-up scans per patient.

| Finding | Positive test scans | Baseline AP | DenseNet AP | ROC AUC | Precision | Recall | False alarms | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Atelectasis | 346 | .187 | .205 | .636 | 18.9% | 57.2% | 848 | 148 |
| Cardiomegaly | 73 | .074 | .069 | .707 | 5.6% | 57.5% | 708 | 31 |
| Effusion | 503 | .313 | .349 | .713 | 33.7% | 55.3% | 548 | 225 |
| Pneumothorax | 217 | .144 | .138 | .647 | 14.2% | 27.2% | 356 | 158 |

Average precision (AP) summarizes precision across recall levels. Higher is better. The average across the four findings was **0.190** for DenseNet and **0.180** for the baseline. Their paired difference was **+0.011** with a 95% patient-bootstrap interval of **−0.014 to +0.038**. The interval includes zero. This sample leaves uncertainty about which model would be better on new patients. Macro ROC AUC was **0.676** and **0.652** respectively. AUC and AP are different from the percentage of scans correctly classified.

### The requested 85–90% accuracy target

On the untouched test scans, thresholds chosen on validation data to maximize per-finding accuracy produce **88.5% average accuracy**. The same settings have only **3.9% average recall**. The model detects 79 of 503 effusion labels and misses every held-out atelectasis, cardiomegaly, and pneumothorax positive. The high accuracy comes from predicting “no finding” for nearly every scan. This is a measured result, but it is not evidence of a useful detector. The demo shows this accuracy-only operating point beside the recall, precision, and missed-case counts.

![Held-out precision–recall curves comparing DenseNet121 and logistic regression for four findings](docs/test-performance.png)

## How it works

| Part | Code | Job |
|---|---|---|
| Data | `scripts/fetch.py`, `scripts/prepare.py` | Verify four pinned shards, deduplicate images, preserve patient separation and write the cohort manifest. |
| Baseline | `src/chestlens/baseline.py` | Use 256 local brightness, contrast and gradient features with one logistic regression per finding. |
| Deep model | `src/chestlens/model.py`, `scripts/train.py` | Resize to 160 × 160, expand grayscale into three normalized channels, cache the frozen ImageNet features and fine-tune the final DenseNet121 block and head. Four independent sigmoid outputs support co-occurring findings. |
| Evaluation | `src/chestlens/evaluation.py`, `scripts/audit.py` | Select the epoch by validation macro AP and each threshold by validation F1. Assess the frozen model on held-out patients. Bootstrap entire patients to account for repeated scans. |
| Explanation | `ChestNet.scores_maps` | Compute class-specific Grad-CAM on the final 5 × 5 feature map. A regression test compares it with explicit gradient computation. |
| Deployment | `backend/app.py`, `scripts/export.py`, `frontend/src/` | Serve predictions in FastAPI or run the same learned model in the browser using ONNX. Compare exported scores and maps against PyTorch. |
| Verification | `tests/test_release.py`, `.github/workflows/check.yml` | Exercise patient separation, saved scores, thresholds, input validation, API output, Grad-CAM equivalence and exported model inference. |

## Guides

- [Deployment, Windows setup and pushing to GitHub](docs/DEPLOYMENT.md)
- [Reproduce data preparation and training](docs/TRAINING.md)
- [Interview walkthrough and study order](docs/INTERVIEW.md)

The source dataset is distributed separately. The release includes the trained checkpoint, five examples, the cohort manifest, reference labels, per-scan prediction arrays and metrics. `frontend/dist` is included in the ZIP and ignored by Git. Uploads are processed in memory in FastAPI mode and on-device in browser mode.

## Data and model credits

The NIH Clinical Center provided the original images. Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri and Ronald Summers. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, CVPR 2017. Labels were derived from reports and may contain errors. The training run used the pinned public `timm/nih-chest-xray-14` redistribution and torchvision's ImageNet DenseNet121 initialization.

[Original NIH collection](https://nihcc.app.box.com/v/ChestXray-NIHCC) · [Dataset attribution](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) · [Pinned data mirror](https://huggingface.co/datasets/timm/nih-chest-xray-14/tree/c1bf579641b3256b4d49924436984b82bee5834d) · [DenseNet121 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.densenet121.html)
