# How to present ChestLens

## A two-minute demonstration

1. Open **Scan review**. Show an included NIH scan and explain that one image can have several findings. Four independent scores allow them to coexist.
2. Select **Effusion** to show its heatmap. The final feature map has only 25 spatial locations. The colors show which regions influenced the model's score. A highlighted area alone cannot establish a lesion's location.
3. Open **Validation lab** and lower the cutoff. Watch caught findings, missed findings and false alarms change. Reset to the selected F1 cutoff to reproduce the original decision rule.
4. Open **Model card**. Explain how 128 held-out patients contributed 2,559 scans. Point to the baseline and DenseNet results, including the findings where the baseline did better.

## Questions you should be able to answer

| Interview question | Answer grounded in this release |
|---|---|
| Is the dataset real? | Yes. The NIH Clinical Center released de-identified frontal X-rays. Finding labels were extracted from reports and can be noisy. |
| How much data actually trained the model? | 6,638 distinct scans from 2,142 patients. Another 1,472 scans were used for validation and 2,559 for testing. |
| What is the accuracy? | There are four decisions per scan. The test accuracy for effusion was 69.8%; precision was 33.7% and recall was 55.3%. Across all four findings, macro ROC AUC was 0.676. Identify the metric before giving a number. |
| Can you report 88.5% accuracy? | Only with context. Choosing each threshold to maximize validation accuracy gives 88.5% average accuracy on the held-out test scans, but only 3.9% average recall. It detects 79 of 503 effusion labels and misses every positive test label for the other three findings. The negative class dominates. I would report the misses and recall alongside this accuracy. |
| Why use a patient split? | Two scans from the same person can be very similar. Testing on a patient seen during training can give an optimistic result. |
| Why did you compare with logistic regression? | It provides a cheap benchmark using brightness, contrast and gradients. DenseNet improved AP for effusion and atelectasis. Logistic regression had higher AP for the other two findings. |
| How convincing is the improvement? | The measured improvement in macro AP was about 0.011. The 95% patient-bootstrap interval spanned zero. Additional patients and an external cohort would be necessary for a stronger conclusion. |
| What does the worst failure look like? | At the chosen pneumothorax cutoff, the model caught 59 of 217 positive labels, missed 158, and raised 356 false alarms. |
| Is it suitable for an actual patient? | It can score a compatible image. Reliability for clinical decisions is unproven. The evaluation covers one institution and report-derived labels. |
| Does it process images in real time? | It scores an upload on demand. Training uses historical scans. The browser version runs locally after downloading its runtime and weights. |
| Where are the different engineering pieces? | The Python service exposes health and inference endpoints. The browser deployment runs the exported neural network locally. The CI workflow builds the dashboard and checks model, API and data integrity. |
| What did you contribute? | Describe the pieces you personally reproduced, changed, tested or explained. The original build was AI-assisted. After performing your own threshold experiment, use its actual counts. |

## Study order

Start with `artifacts/cohort.json` and the label counts. Next read `scripts/prepare.py`, `src/chestlens/baseline.py`, `src/chestlens/model.py` and `scripts/train.py`. Recalculate one precision and recall pair from `artifacts/metrics.json`. Finish with `scripts/export.py`, `backend/app.py` and `frontend/src/main.jsx`.

## Résumé wording

After personally reviewing and reproducing the work, a factual project description is:

**ChestLens | AI-assisted chest X-ray research workbench.** Compared DenseNet121 and logistic regression across four NIH findings using patient-separated data. Evaluated 2,559 held-out scans, explored threshold-dependent errors, and presented model scores and Grad-CAM visualizations in a React workbench.

Add your personal contribution and measured result after completing it. State the hosting method you actually used during the interview.
