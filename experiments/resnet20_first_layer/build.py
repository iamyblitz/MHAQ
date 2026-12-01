"""Build the evaluation notebook using the existing Kaggle CLI push workflow."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def cell(kind, text):
    text = textwrap.dedent(text).strip() + "\n"
    result = dict(cell_type=kind, id=hashlib.sha256(text.encode()).hexdigest()[:12], metadata={}, source=text)
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build(out, key_file=None):
    if key_file and out.resolve().is_relative_to(ROOT):
        raise ValueError("Build a credential-containing private notebook outside the repository")
    setup = '''
        import os
        from pathlib import Path
        import subprocess
        import sys
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ.update(WANDB_MODE="online", WANDB_DISABLE_CODE="true", WANDB_SAVE_CODE="false")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "pytorchcv==0.0.73"], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "wandb==0.31.2"], check=True)
    '''
    setup = textwrap.dedent(setup)
    if key_file:
        key = key_file.read_text().strip()
        assert key and not any(c.isspace() for c in key)
        setup += 'os.environ["WANDB_API_KEY"] = ' + repr(key) + '\n'
    else:
        setup += 'from kaggle_secrets import UserSecretsClient\nos.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")\n'
    source = base64.b64encode((HERE / "evaluate.py").read_bytes()).decode()
    execute = '''
        import base64
        output = Path("/kaggle/working/first-layer-output")
        output.mkdir(exist_ok=True)
        script = output / "evaluate.py"
        script.write_bytes(base64.b64decode(SOURCE))
        weights = list(Path("/kaggle/input").rglob("float_teacher.pt"))
        datasets = [p for p in Path("/kaggle/input").rglob("cifar-10-batches-py") if p.is_dir()]
        assert len(weights) == len(datasets) == 1
        command = [sys.executable, "-u", str(script), "--weights", str(weights[0]),
                   "--provenance", str(weights[0].parent / "provenance.json"),
                   "--data", str(datasets[0].parent), "--output", str(output)]
        with (output / "console.log").open("w") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            assert process.wait() == 0, "Evaluation failed; inspect console.log"
        print((output / "results.csv").read_text())
    '''
    execute = textwrap.dedent(execute).replace("SOURCE", repr(source))
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        cells=[cell("markdown", "# ResNet20: fixed first-layer grid pilot\n\nOne evaluation job, no training. A: trained float base; B: first conv and its input W8A8; C: same W4A4. 256 train calibration images and 1000 disjoint train evaluation images, 100/class, seed 42. Official test is unused. Built-in Kaggle PyTorch is retained. Only cuda:0 is used. See protocol.json for provenance and diagnostics."),
               cell("code", setup), cell("code", execute)])
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    metadata = dict(id="ssaammm/mhaq-resnet20-first-layer-pilot", title="MHAQ ResNet20 First Layer Pilot",
        code_file="pilot.ipynb", language="python", kernel_type="notebook", is_private=True,
        enable_gpu=True, enable_internet=True,
        dataset_sources=["pankrzysiu/cifar10-python", "ssaammm/mhaq-resnet20-first-layer-float-base"],
        competition_sources=[], kernel_sources=[])
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Built notebook:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "kaggle")
    parser.add_argument("--wandb-key-file", type=Path)
    args = parser.parse_args()
    build(args.out, args.wandb_key_file)
