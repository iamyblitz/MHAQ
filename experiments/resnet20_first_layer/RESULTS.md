# Pilot results — 2 December 2026

Kaggle version 1: **COMPLETE**. Code commit: `e1012e6`, branch `feature/mixed-precision`.

- [Kaggle job](https://www.kaggle.com/code/ssaammm/mhaq-resnet20-first-layer-pilot)
- [W&B TermPaper run 9m9zmcs1](https://forge.coreweave.com/wandb/iamyblitz-saint-petersburg-state-university/TermPaper/runs/9m9zmcs1)
- [Raw results.csv](results/kaggle-v1/first-layer-output/results.csv)
- [Protocol and weight provenance](results/kaggle-v1/first-layer-output/protocol.json)
- [Saved calibration/evaluation indices](results/kaggle-v1/first-layer-output/indices.json)
- [Code diagnostics](results/kaggle-v1/first-layer-output/diagnostics.json)
- [Predictions and targets](results/kaggle-v1/first-layer-output/predictions.json)

Base: trained **float** pytorchcv ResNet20 teacher extracted from the historical v5 checkpoint. The historical quantized student was not verified W1A1 and was not used. All 128 state-dict tensors loaded strictly; the classifier has 10 outputs. Weight SHA256: `0f3b282d0024dedb3507dd87c66505ac26593a6a711878ab59083e93a6d3f27f`.

One Tesla T4 was used. No optimizer steps. Calibration: 256 CIFAR-10 train images. Evaluation: 1000 other train images, exactly 100/class, seed 42. The official test split was not evaluated. All variants start from the same base; B/C change only `features.init_block.conv` weights and its input, preserving all other state tensors.

| Variant (float base) | Correct / 1000 | Top-1, % | Delta vs A, pp | Changed predictions vs A | Evaluation, s |
|---|---:|---:|---:|---:|---:|
| A: original | 991 | 99.1 | 0.0 | 0 | 0.139783 |
| B: first conv + input W8A8 | 989 | 98.9 | -0.2 | 2 | 0.106889 |
| C: first conv + input W4A4 | 958 | 95.8 | -3.3 | 40 | 0.081879 |

The common activation range was `[-1.9894737005233765, 2.130864143371582]`, measured after MHAQ normalization. No evaluation input values fell outside it. One-batch input diagnostics found codes 0..255 (256 distinct) and 0..15 (16 distinct). Each of the 16 weight output channels passed the corresponding limit independently: at most 27 distinct codes at 8 bits, at most 13 at 4 bits. Per-channel weight bounds are identical across B/C. All evaluated outputs were finite.

Downloaded predictions were independently used to recompute correct counts, changed predictions and accuracy deltas. Index disjointness, class balance, shared weight bounds, and the evaluation-source SHA256 were checked locally against the saved artifacts.

On this train subset, first-layer W8A8 loses 0.2 pp and W4A4 loses 3.3 pp. These are evaluation-only float-base pilot results, not final test accuracy or full-model W1A1 results. Timing includes transfers and is a single measurement after one warm-up batch; the shorter B/C times do not establish acceleration.
