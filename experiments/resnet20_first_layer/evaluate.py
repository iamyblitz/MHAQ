"""Evaluation-only first-convolution fake-quantization pilot. No optimizer or QAT."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

LAYER = "features.init_block.conv"
SEED = 42
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.247, 0.243, 0.261)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_quantize(x, low, high, bits):
    """Affine endpoint grid: both precisions share exactly the same real bounds.

    Integer codes are unsigned; negative values are represented by the real offset.
    This prototype uses a real-valued offset, not an integer-only deployment kernel.
    """
    levels = (1 << bits) - 1
    step = (high - low) / levels
    safe_step = torch.where(step > 0, step, torch.ones_like(step))
    codes = torch.round((x - low) / safe_step).clamp(0, levels).to(torch.int32)
    result = low + codes.to(x.dtype) * safe_step
    return result, codes


def code_diagnostics(codes, bits, per_channel=False):
    assert torch.isfinite(codes.float()).all()
    assert int(codes.min()) >= 0 and int(codes.max()) <= (1 << bits) - 1
    groups = codes.flatten(1) if per_channel else codes.reshape(1, -1)
    counts = [int(torch.unique(group).numel()) for group in groups]
    assert max(counts) <= (1 << bits)
    return {"bits": bits, "code_min": int(codes.min()), "code_max": int(codes.max()),
            "grid_positions": 1 << bits, "unique_codes_per_channel" if per_channel else "unique_codes": counts}


class QuantizedFirstConv(nn.Module):
    def __init__(self, conv, bits, input_low, input_high):
        super().__init__()
        assert isinstance(conv, nn.Conv2d) and conv.in_channels == 3
        self.conv = copy.deepcopy(conv)
        self.bits = bits
        self.register_buffer("input_low", torch.as_tensor(input_low, dtype=conv.weight.dtype))
        self.register_buffer("input_high", torch.as_tensor(input_high, dtype=conv.weight.dtype))
        weight = conv.weight.detach()
        low = weight.amin(dim=(1, 2, 3), keepdim=True).clamp(max=0)
        high = weight.amax(dim=(1, 2, 3), keepdim=True).clamp(min=0)
        quantized, codes = fake_quantize(weight, low, high, bits)
        self.weight_diagnostics = code_diagnostics(codes, bits, per_channel=True)
        self.weight_diagnostics.update(low=low.flatten().tolist(), high=high.flatten().tolist())
        with torch.no_grad():
            self.conv.weight.copy_(quantized)

    def forward(self, x):
        quantized, _ = fake_quantize(x, self.input_low, self.input_high, self.bits)
        return self.conv(quantized)


def select_indices(targets):
    rng = np.random.default_rng(SEED)
    calibration = rng.choice(len(targets), size=256, replace=False)
    available = np.ones(len(targets), dtype=bool)
    available[calibration] = False
    evaluation = np.concatenate([rng.choice(np.flatnonzero((targets == label) & available), 100,
                                          replace=False) for label in range(10)])
    rng.shuffle(evaluation)
    assert not set(calibration) & set(evaluation)
    assert np.bincount(targets[evaluation], minlength=10).tolist() == [100] * 10
    return calibration.tolist(), evaluation.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU requested but unavailable")
    device = torch.device("cuda:0")  # Only one device is used even on Kaggle T4 x2.
    from pytorchcv.model_provider import get_model
    from torchvision.datasets import CIFAR10
    from torchvision import transforms
    import wandb

    provenance = json.loads(args.provenance.read_text())
    assert args.weights.stat().st_size > 100_000, "Missing/LFS-pointer weights"
    assert sha256(args.weights) == provenance["weights_sha256"]
    base = get_model("resnet20_cifar10", pretrained=False)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    base.load_state_dict(state, strict=True)
    assert base.output.out_features == 10
    assert isinstance(base.get_submodule(LAYER), nn.Conv2d)
    base.eval().requires_grad_(False)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = CIFAR10(str(args.data), train=True, transform=transform, download=False)
    assert len(dataset) == 50_000
    calibration, evaluation = select_indices(np.asarray(dataset.targets))
    (output / "indices.json").write_text(json.dumps({"seed": SEED, "split": "train",
                "calibration": calibration, "evaluation": evaluation}, indent=2))
    calibration_images = torch.stack([dataset[i][0] for i in calibration])
    low, high = float(calibration_images.min()), float(calibration_images.max())
    assert low < 0 < high
    images = torch.stack([dataset[i][0] for i in evaluation])
    labels = torch.tensor([dataset.targets[i] for i in evaluation])
    config = {"seed": SEED, "base_type": "float", "layer": LAYER, "source": provenance,
              "normalization_mean": MEAN, "normalization_std": STD,
              "calibration_count": 256, "evaluation_count": 1000, "split": "train",
              "activation_bounds": [low, high], "quantization": "per-output-channel weight minmax; per-tensor input minmax; affine endpoint grids",
              "script_sha256": sha256(__file__), "device": torch.cuda.get_device_name(0),
              "torch_version": torch.__version__, "optimizer_steps": 0,
              "other_quantized_layers_width_checked": "not_applicable_float_base"}
    (output / "protocol.json").write_text(json.dumps(config, indent=2))
    run = wandb.init(project="TermPaper", entity="iamyblitz-saint-petersburg-state-university",
                     name="resnet20-first-conv-fixed-grid-pilot", job_type="evaluation",
                     config=config, tags=["resnet20", "cifar10", "first-layer", "no-training"])
    print("WANDB_RUN_URL:", run.url, flush=True)
    rows, diagnostics, predictions = [], {}, {}
    try:
        with torch.inference_mode():
            for variant, bits in (("A_float", None), ("B_W8A8", 8), ("C_W4A4", 4)):
                model = copy.deepcopy(base)
                diagnostic = {"layer": LAYER, "base_load_strict": True, "output_classes": 10}
                if bits:
                    wrapped = QuantizedFirstConv(model.get_submodule(LAYER), bits, low, high)
                    parent = model.get_submodule("features.init_block")
                    parent.conv = wrapped
                    # Check all non-target parameters/buffers against the shared base.
                    candidate = model.state_dict()
                    assert all(torch.equal(value, candidate[name]) for name, value in base.state_dict().items()
                               if not name.startswith(LAYER + "."))
                    diagnostic["weight"] = wrapped.weight_diagnostics
                    _, input_codes = fake_quantize(images[:100], torch.tensor(low), torch.tensor(high), bits)
                    diagnostic["input_one_batch"] = code_diagnostics(input_codes, bits)
                    diagnostic["evaluation_values_clipped"] = int(((images < low) | (images > high)).sum())
                model.eval().to(device)
                check = model(images[:100].to(device))
                assert check.shape == (100, 10) and torch.isfinite(check).all()
                torch.cuda.synchronize()
                start = time.perf_counter()
                batches = []
                for batch in images.split(100):
                    logits = model(batch.to(device))
                    assert torch.isfinite(logits).all()
                    batches.append(logits.argmax(dim=1).cpu())
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                pred = torch.cat(batches)
                predictions[variant] = pred.tolist()
                correct = int((pred == labels).sum())
                accuracy = correct / 10
                if bits is None:
                    baseline_accuracy = accuracy
                    baseline_predictions = pred.clone()
                    if accuracy < 25:
                        raise RuntimeError(f"Base accuracy {accuracy}% suspicious: strict load passed; check weight provenance/class labels/normalization before interpreting")
                row = {"base_type": "float", "variant": variant, "correct": correct, "total": 1000,
                       "top1_percent": accuracy, "delta_pp_vs_A": accuracy - baseline_accuracy,
                       "changed_predictions_vs_A": int((pred != baseline_predictions).sum()),
                       "evaluation_seconds": seconds, "layer": LAYER, "seed": SEED,
                       "weights_source": provenance["source"], "weights_sha256": provenance["weights_sha256"],
                       "other_quantized_layers_width_checked": "not_applicable_float_base",
                       "codes_diagnostic": json.dumps(diagnostic, sort_keys=True)}
                rows.append(row)
                diagnostics[variant] = diagnostic
                print(json.dumps(row), flush=True)
                del model
            with (output / "results.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
            (output / "predictions.json").write_text(json.dumps({"targets": labels.tolist(), **predictions}))
            run.log({"results": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
            run.summary["status"] = "completed"
            run.summary["results"] = rows
    except Exception:
        import traceback
        (output / "error.txt").write_text(traceback.format_exc())
        run.summary["status"] = "failed"
        raise
    finally:
        artifact = wandb.Artifact(f"first-conv-{run.id}", type="evaluation")
        artifact.add_dir(str(output))
        run.log_artifact(artifact).wait()
        run.finish(exit_code=0 if len(rows) == 3 else 1)


if __name__ == "__main__":
    main()
