# Self-Correcting Small Language Models Through Iterative Feedback Learning

Can a small language model learn to revise its math answers? Build and evaluate a feedback loop with Qwen2.5-0.5B-Instruct, GSM8K, and LoRA training on a 6 GB RTX 4050.

The experiment compares original answers, generic review, arithmetic-checker feedback, and trained revisions. A targeted second training round is compared with random continuation to measure whether selecting persistent mistakes helps beyond additional training alone.

## Current progress

The scripts in `src/` cover the GPU check, reproducible dataset preparation, and first-answer validation baseline (phases 1–3). The remaining feedback, training, and held-out evaluation work is described in the [phase guide](docs/PHASES.md), with a separate [reference implementation](examples/reference/README.md).

The saved local 200-question validation run scored **0/200 correct, with 200 malformed answers** under the strict final-answer parser. This is a baseline output-format result, not evidence that training improves correction. Inspect the raw drafts before interpreting accuracy or proceeding to revision experiments. Run artifacts are generated locally and are excluded from Git.

## Setup

Use Python 3.10 on Windows with an NVIDIA CUDA GPU that supports BF16. The target hardware is an RTX 4050 Laptop GPU with 6 GB VRAM. Run the following PowerShell commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/check_gpu.py runs/phase-01/gpu-check.json
```

PyTorch is installed separately from the pinned dependencies in `requirements.txt`. The GPU check records software versions, GPU memory, and whether a BF16 backward pass succeeds. Passing this check does not establish that a full training run fits in VRAM; the phase guide includes a training smoke test.

## Prepare GSM8K

```powershell
.\.venv\Scripts\python.exe src/prepare_dataset.py
```

This writes the split manifest to `data/processed/gsm8k-splits.json`, downloads the pinned training parquet into `data/raw/` when needed, verifies its SHA-256, and saves five parsed training examples to `runs/phase-02/training-preview.json`.

All selections use seed 42. The three groups drawn from the official training split are disjoint:

| Group | Official split | Rows | Purpose |
| --- | --- | ---: | --- |
| Validation | Train | 200 | Compare prompts and adapters |
| Initial pool | Train | 1,024 | Build first-round training examples |
| Fresh pool | Train | 512 | Select targeted and random continuation examples |
| Held-out test | Test | 300 | Final evaluation after settings are frozen |

The preparation script reserves test IDs without loading test questions. Keep those questions reserved until the final benchmark.

To create only the manifest without downloading data:

```powershell
.\.venv\Scripts\python.exe src/prepare_dataset.py --splits-only
```

For a manual download, use the pinned training-file link in [phase 2](docs/PHASES.md#2-gather-and-inspect-the-dataset) and save it as `data/raw/gsm8k-main-train.parquet`. Both dataset preparation and baseline generation also accept `--train-file <path>` for an existing copy of that file.

## Run the validation baseline

Start with five questions and inspect the printed drafts and reference answers:

```powershell
.\.venv\Scripts\python.exe -m src.run_baseline --limit 5
```

After checking the scores by hand, extend the same run to all 200 validation questions:

```powershell
.\.venv\Scripts\python.exe -m src.run_baseline --limit 200
```

The runner uses a pinned model revision, BF16, greedy decoding, and a 192-token generation cap. The initial run needs access to download the model unless it is already cached. It requests `Calc: expression = number` lines and a final line of `Final answer: number`. The scorer compares numeric values, normalizes commas and equivalent decimal forms, and counts missing or malformed final answers separately; malformed answers contribute zero to accuracy.

Outputs are saved under `runs/phase-03/`:

| File | Contents |
| --- | --- |
| `drafts.json` | Run configuration, question IDs, raw drafts, reference answers, and per-question scores |
| `metrics-5.json` | Pilot accuracy and correct, incorrect, and malformed counts |
| `metrics-200.json` | Full validation accuracy and counts |

Drafts are saved after each question. Rerunning resumes matching saved work, and the 200-question run reuses the five pilot drafts. Use `--output <directory>` for a separate run; incompatible saved configurations or question IDs are rejected.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m pytest examples/reference -q
```

The main tests cover reference parsing, deterministic disjoint splits, verified parquet loading, numeric scoring, and reuse of saved pilot drafts. They do not require model downloads or GPU inference.

## Repository layout

```text
src/                  GPU check, dataset preparation, and validation baseline
tests/                Tests for the main scripts
docs/PHASES.md        Eight-phase experiment guide and checkpoints
examples/reference/   Arithmetic feedback, LoRA experiment runner, and reporting
requirements.txt      Pinned Python dependencies; install PyTorch separately
data/raw/             Local dataset files and download cache (ignored)
data/processed/       Generated split manifest (ignored)
runs/                 Local outputs and metrics (ignored)
```

Continue with [phase 4](docs/PHASES.md#4-check-arithmetic-and-measure-revision) to implement arithmetic feedback and compare repairs against regressions. The final benchmark evaluates all six conditions on the same 300 held-out questions and reports accuracy, repair and regression rates, malformed counts, and paired bootstrap intervals.
