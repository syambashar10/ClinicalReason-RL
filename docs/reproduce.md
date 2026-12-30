# Reproduction guide

Run commands from the project root. Python 3.12 on Linux x86-64 was used for the CPU study. The [reference versions](../configs/reference.txt) pin direct dependencies. The two backbone downloads and datasets total about 1.4 GB. Leave extra room for packages and caches. CPU performance depends on hardware support for BF16. The NF4 run used the standard bitsandbytes CPU fallback.

## Recompute the published results offline

Install NumPy and SciPy, then run the following. This step requires no weights. The second command writes the per-seed data into a fresh folder.

```bash
python -m clinicalreason.bench.snapshot check
python -m clinicalreason.bench.snapshot unpack --folder runs/inspect
python -m clinicalreason.bench.analyze runs/inspect/qwen
python -m clinicalreason.bench.audit runs/inspect/qwen
python -m clinicalreason.bench.dashboard
```

The scorecard is written to docs/scorecard.html. The separate training archive adds runs/final with 63 trained adapters. On a Git clone, run the study to create fresh adapters. Each adapter requires its matching backbone and precision. The optional SQLite tracker is rebuilt on a new study run.

## Run the three configurations

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c configs/reference.txt -e '.[bench,tracking,nf4,dev]'
python -m pytest -q
python -m clinicalreason.bench.study --out runs/reproduction
mlflow ui --backend-store-uri sqlite:///runs/reproduction/study.db --host 127.0.0.1
```

Use Windows PowerShell activation with `.venv\Scripts\Activate.ps1`. On Windows, the archived score audit is the simplest entry point. The training guide targets Linux. For a fresh output folder, the study command downloads and verifies inputs, extracts representations, trains the adapters, computes tables and checks replay. It leaves the archived research snapshot untouched. Full-model and cached predictions can differ as described in [the protocol](design.md).

## Run Qwen alone

```bash
python -m clinicalreason.bench.data --model qwen
python -m clinicalreason.bench.extract --model qwen --threads 5 --out runs/qwen.pt
python -m clinicalreason.bench.fit --cache runs/qwen.pt --out runs/local --cpu
python -m clinicalreason.bench.analyze runs/local
python -m clinicalreason.bench.verify runs/local/7/grpo
python -m clinicalreason.bench.rotate --cache runs/qwen.pt
python -m clinicalreason.bench.rotate --apply runs/local
python -m clinicalreason.bench.audit runs/local --flag-from sources
```

Use new output directories between studies. For SmolLM2 change the model flag to smol for both data and extraction, use a different cache path and omit the rotation audit. Add --nf4 to extraction to quantize that backbone. The training step reads the cache and needs no model download. The adapter replay step needs the original model files.

## Additional order test

The [24-order follow-up](order-study.md) has its own data selection and inference command. It is separate from the three-configuration study. The Git download includes scores and scripts. The adapter files are part of the separate archive distribution only.

## Optional hardware paths

These commands are provided for validation on compatible hardware. The local reference run used one CPU process. Gloo could not initialize sockets in the build environment. Docker, vLLM, CUDA and DeepSpeed execution remain unverified.

With a CUDA PyTorch install, add --device cuda to extraction. Accelerate can distribute the small adapter phase over GPUs. Each rank samples separate minibatches. The effective batch size increases with worker count. Sharding the frozen backbone is outside the scope of this implementation. A single device will usually be preferable for such small adapters.

```bash
accelerate launch --config_file configs/ddp.yaml -m clinicalreason.bench.fit --cache runs/qwen.pt --out runs/ddp-study --method grpo --seeds 7
python -m pip install deepspeed
accelerate launch --config_file configs/zero2.yaml -m clinicalreason.bench.fit --cache runs/qwen.pt --out runs/zero-study --method grpo --seeds 7
```

For batched vLLM scoring use a separate CUDA environment with vLLM, NumPy and PyArrow. Install the local project there with `python -m pip install -e . --no-deps` so vLLM can manage its own PyTorch version. The runner requires the BF16 backbone, tokenizer, data and adapter. It uses a one-token decoding constraint and reports wall time including prompt processing. It rejects NF4 exports.

```bash
python -m clinicalreason.bench.serve runs/local/7/grpo --batch 32 --tp 1
```

The Docker image defaults to a short offline synthetic training run. The workflow runs tests and a container smoke check. A version tag push triggers container publishing to GitHub Container Registry when the repository grants package write access. No image was published during development.

```bash
docker build -t clinicalreason:cpu .
docker run --rm clinicalreason:cpu
```
