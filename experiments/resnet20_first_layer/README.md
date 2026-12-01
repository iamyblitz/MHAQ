# ResNet20: first-layer fixed-grid evaluation pilot

Architecture is exactly the pytorchcv `resnet20_cifar10` returned by MHAQ's `resnet20_cifar10_new`. No optimizer, calibration training or QAT is performed.

The historical student checkpoint did not converge to W1A1. This pilot therefore uses its frozen pretrained **float teacher**, extracted by prefix `tmodel.model.`. The private weights dataset records SHA256 of both the original checkpoint and extracted state dict. Loading must be strict and the classifier must have 10 outputs; no random weights are accepted in the result.

A is the float base. B/C replace only `features.init_block.conv` with a copy whose weights and input are fake-quantized to 8/4 bits. Every other state tensor is compared against the base. Weights use one min/max pair per output channel; input uses a single min/max pair measured after normalization on 256 calibration images. Both bit widths share the same bounds. The endpoint affine grid has real-valued offset and unsigned codes 0..255 / 0..15, so negative real inputs are supported. This is an evaluation prototype, not an integer-only deployment kernel. Bias is unchanged.

Seed 42 selects 256 train images for calibration, then 100 different train images per class for evaluation, in the same fixed order across variants. Normalization matches the MHAQ CIFAR10 data module: mean `[0.4914,0.4822,0.4465]`, std `[0.247,0.243,0.261]`. No augmentations, model.eval() and inference_mode(). Official test is unused.

One batch validates finite 10-class outputs and code bounds before evaluation of each variant. Per-channel weight code counts and input code counts are saved. The full evaluation uses batches of 100 on cuda:0, including host/device transfer and prediction transfer in timed evaluation. Timing is a pilot measurement, not an inference benchmark. Accuracy below 25% stops interpretation and raises a diagnostic error.

Build and submit with the existing CLI workflow:

```bash
python3 experiments/resnet20_first_layer/build.py
kaggle kernels push -p experiments/resnet20_first_layer/kaggle --accelerator NvidiaTeslaT4 --timeout 1800
```

Kaggle currently offers T4 x2; the notebook exposes only device 0 and uses one GPU. PyTorch is already provided by Kaggle. Only pytorchcv and W&B are installed remotely. A private credential-bearing copy can be built with `--out /tmp/... --wandb-key-file /tmp/...` and is never committed or uploaded as an artifact.

Outputs: results.csv (three rows), indices.json, protocol.json, diagnostics.json, predictions.json, console.log, and the evaluation source. All three evaluations are logged to one W&B TermPaper run. The new kernel ID does not overwrite the historical baseline kernel.
