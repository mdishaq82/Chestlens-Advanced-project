# Reproduce this experiment

The ZIP already includes the trained model. For a new experiment, extract a **second copy** of the project. These commands write new artifacts in that copy.

## 1. Install and fetch

Use Python 3.12 (64-bit), a stable internet connection and several GB of free space for the environment, four source shards and intermediate arrays. The source files together are about 2.08 GB. In PowerShell, start in the project root:

```powershell
.\Setup-Windows.ps1 -Training
.\.venv\Scripts\python.exe -m scripts.fetch
.\.venv\Scripts\python.exe -m scripts.prepare
```

The downloader checks the SHA-256 of every source file, pins the source revision and supports resuming partial files. Preparation uses real NIH radiographs, normalized to 160 × 160 uint8 grayscale. The original test shard is reserved. A fixed hash of patient ID allocates development patients to training or validation. The code checks that no patient or image ID crosses partitions, removes repeated pixel arrays and enforces at least 5,000 distinct training images. The exact membership is in `artifacts/cohort.csv`.

## 2. Fit, evaluate, export and test

```powershell
.\.venv\Scripts\python.exe -m scripts.train --device cpu --threads 4 --epochs 3 --batch 40
.\.venv\Scripts\python.exe -m scripts.audit
.\.venv\Scripts\python.exe -m scripts.accuracy_audit
.\.venv\Scripts\python.exe -m scripts.plot_results
.\.venv\Scripts\python.exe -m scripts.export
cd frontend
npm ci
npm run build
cd ..
.\.venv\Scripts\python.exe -m pytest -q
```

The first training run downloads the torchvision ImageNet initialization. Training caches the frozen encoder features, updates the last dense block, norm layer and linear head, and uses binary cross-entropy with square-root inverse-frequency positive weights. AdamW uses different learning rates for the final block and head. No geometric augmentation was used in this release. Seed 42 controls repeatable sampling. Numerical results can vary across hardware and library versions.

The model candidate with the best validation macro average precision wins. Thresholds are selected separately per label by validation F1. The test set measures performance after that selection. The bootstrap resamples whole test patients and evaluates paired predictions. Its interval measures cohort sampling variability, conditional on the fitted models. It does not account for all sources of uncertainty.

## 3. Inspect artifacts

| File | Contents |
|---|---|
| `data/sources.json` | Pinned filenames, expected sizes and SHA-256 checksums |
| `artifacts/cohort.csv` | Image ID, de-identified patient ID, split, projection and four binary labels |
| `artifacts/model.pt` | Trained PyTorch state dictionary |
| `artifacts/baseline.npz` | Baseline standardization and logistic-regression coefficients |
| `artifacts/predictions.npz` | Validation and test scores and labels, plus baseline test scores |
| `artifacts/metrics.json` | Training history, selected epoch, per-finding results and AP/PA subgroup results |
| `artifacts/bootstrap.json` | Patient-bootstrap intervals for both models and their paired difference |
| `artifacts/accuracy_operating_point.json` | Thresholds chosen on validation accuracy and their separately measured test accuracy, recall, precision, and missed cases |
| `public/research/` | Browser weights, hash, validation data and five public examples |
| `frontend/dist/` | Ready-to-serve browser build after export and frontend build |

## 4. A personal experiment you can discuss

On the validation set, compare the saved F1 cutoff for effusion with a cutoff chosen to reach at least 80% recall. Write down how many more positive labels you catch and how many extra false alarms those decisions create. Record the thresholds before looking at held-out outcomes. For a new unbiased test of a change developed after examining this release, reserve a new group of patients. The original held-out results are already visible in the demo.
