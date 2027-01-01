# Hands-on experiment guide

Create `src/` for your scripts and `tests/` when you write your first checks. Start with a handful of examples and inspect the output before increasing the sample size. Give each run its own directory under `runs/` and record the command, settings, and observed results there.

## 1. Environment and GPU check

**Build.** Create a Python 3.10 virtual environment on Windows and install the CUDA wheel and dependencies below. Write a small Python script that prints the PyTorch version, CUDA availability, GPU name, and BF16 support. Run a tiny tensor operation on the GPU to verify it can execute.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Checkpoint.** Record the GPU and software versions. Explain the difference between PyTorch seeing the GPU and your eventual training job fitting in VRAM.

## 2. Gather and inspect the dataset

**Build.** Load the GSM8K `main` configuration with its download cache under `data/raw/`. Read five training rows and identify the question, worked solution, calculator annotations, and number after `####`. Write the reference parser and verify it against those rows by hand. Save the dataset revision and deterministic row IDs in `data/processed/` using seed 42. Reserve 200 rows from the official training split for validation, then reserve disjoint pools of 1,024 initial and 512 fresh training rows. Reserve 300 official test IDs for the final benchmark.

**Checkpoint.** Recreate the same IDs in a second run and verify that the three groups drawn from the training split do not overlap. Explain which group can affect training and which one measures final performance. [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k)

```powershell
.\.venv\Scripts\python.exe src/prepare_dataset.py
```

The command writes `data/processed/gsm8k-splits.json` and saves the inspected rows in `runs/phase-02/training-preview.json`. Run with `--splits-only` to regenerate the split manifest offline. If the workspace cannot download the data, save the [pinned training file](https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet) as `data/raw/gsm8k-main-train.parquet` and rerun the same command. The loader checks the file's SHA-256 before reading it.

The first five answers in the official training source were checked by hand. The local preview should reproduce these values. [OpenAI training data](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl)

| Row | Calculation | Final answer |
| --- | --- | ---: |
| `train:0` | `48 + 48 / 2` | 72 |
| `train:1` | `12 / 60 * 50` | 10 |
| `train:2` | `100 - 50 - 15 - 2 * 15` | 5 |
| `train:3` | `(120 - 12 - 2 * 12) / 2` | 42 |
| `train:4` | `3 * 2 * 2 * 52` | 624 |

## 3. Generate first answers and score them

**Build.** Load Qwen2.5-0.5B-Instruct and generate answers for five validation questions. Ask for explicit calculation lines and a final numeric answer. Write a scorer that extracts the final number, normalizes equivalent numeric forms, and counts malformed answers separately. Save the raw outputs and reuse the same base drafts in later phases.

**Checkpoint.** Manually score all five answers and compare your scores with the script. Run all 200 validation rows after they agree. Record both accuracy and the number of answers the scorer could not parse. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

```powershell
.\.venv\Scripts\python.exe -m src.run_baseline --limit 5
.\.venv\Scripts\python.exe -m src.run_baseline --limit 200
```

Review the first command's five draft and reference pairs before running the second command. Both commands use the pinned Phase 2 data and save raw answers to `runs/phase-03/drafts.json`. The 200-question run reuses the five pilot drafts. Each run writes a separate metrics file with exact numeric accuracy and the malformed count.

## 4. Check arithmetic and measure revision

**Build.** Start with multiplication and add other operations once your first checker works. Give it only the model's draft. Try an incorrect equation, a correct equation, a malformed equation, and a correct equation that uses the wrong quantity from the question. Have the model revise the same base drafts once with a generic review prompt and once with checker feedback.

**Checkpoint.** Compare first answers, generic revisions, and checker-guided revisions. Count repairs among originally wrong drafts and regressions among originally correct drafts. Save a trace that shows what your checker can verify and where it falls short.

## 5. Turn mistakes into training examples

**Build.** Use only the initial training pool. Construct a small set of records containing the question, first draft, checker feedback, and target revision. Use the worked reference solution for wrong or malformed drafts. Include correct drafts as preservation examples when they pass the checker. Tokenize a record and mask prompt tokens in the training labels so the loss applies only to the target revision. Expand to 384 examples after inspection, with initially correct drafts capped at 25%.

**Checkpoint.** Print one decoded prompt and its target separately. Verify that the reference solution appears only in the target and that the prompt labels use `-100`. Save the training records in `data/processed/` and record how many examples each rule kept.

## 6. Train and evaluate the first adapter

**Build.** Load the base model and attach a LoRA adapter. Start with BF16, rank 8 on `q_proj` and `v_proj`, batch size 1, gradient accumulation 8, gradient checkpointing, and a 512-token training sequence limit. Run 16 examples. Confirm finite loss, save the adapter, reload it, and generate a revision. If training exceeds VRAM, try 384 tokens and record the examples excluded by the shorter limit.

**Checkpoint.** After the smoke test, train one epoch on the 384 examples with AdamW at `1e-4`. Open a separate log entry for each attempt. Record loss, optimizer steps, elapsed time, peak VRAM, and checkpoint path. Compare the trained reviser with the base model using the same checker and validation drafts. Explain what the loss tells you and what your validation metrics tell you.

## 7. Run a targeted second round and a control

**Build.** Generate drafts from the fresh 512-question pool and revise them with round 1. Choose 256 eligible examples for the targeted branch, prioritizing cases the first adapter still gets wrong. Choose 256 eligible examples at random from the same pool for the control. Start both branches from the same round 1 checkpoint with a fresh optimizer, the same settings, and one epoch each.

**Checkpoint.** Log each run on its own. Record how many persistent errors each branch received and compare the two checkpoints on validation. Explain why comparing targeted round 2 only with round 1 would leave the effect of additional training unresolved.

## 8. Evaluate once on the held-out test and write the report

**Build.** Freeze checkpoints, prompts, and scoring rules after validation. On all 300 held-out questions, evaluate six conditions using the same original drafts and a 192-token generation cap with greedy decoding. Include first answers, generic review, untrained checker feedback, round 1, random continuation, and targeted continuation.

**Checkpoint.** Write up the benchmark results in `docs/` once you have measured them. Include numeric accuracy, repair and regression rates, and malformed answer counts. Report paired accuracy differences and 95% bootstrap intervals for round 1 versus checker feedback, and targeted versus random continuation. Annotate a repair, an answer preserved, and a failed revision when those cases occur. Include your settings and per-question predictions so readers can check what the evidence supports.
