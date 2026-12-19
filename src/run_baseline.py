"""Generate and score the first Qwen answers on the GSM8K validation split."""

import argparse
import json
import sys
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from src.prepare_dataset import (
    DOWNLOAD_URL, FINAL_NUMBER, ROOT, make_manifest, read_training_rows,
    resolve_training_file, save_json,
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SYSTEM = ("Solve grade-school math word problems. Write calculations as "
          "Calc: expression = number. End with Final answer: number.")
MAX_NEW_TOKENS = 192


def score_draft(draft, expected):
    lines = draft.strip().splitlines()
    prefix = "Final answer:"
    parsed = lines[-1][len(prefix):].strip() if lines and lines[-1].startswith(prefix) else ""
    if not FINAL_NUMBER.fullmatch(parsed):
        return None, "malformed"
    answer = parsed.replace(",", "")
    return answer, "correct" if Decimal(answer) == Decimal(expected) else "incorrect"


def summarize(rows):
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("correct", "incorrect", "malformed")}
    return {"total": len(rows), **counts, "accuracy": counts["correct"] / len(rows)}


def generate_drafts(questions):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The baseline requires CUDA with BF16. Run src/check_gpu.py first.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REVISION, dtype=torch.bfloat16, use_safetensors=True
    ).to("cuda").eval()
    for question in questions:
        chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        inputs = tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            result = model.generate(
                input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                temperature=1.0, top_p=1.0, top_k=50,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = result[0, inputs.input_ids.shape[1]:]
        yield tokenizer.decode(new_tokens, skip_special_tokens=True)


def run_baseline(rows, expected_ids, config, output):
    draft_path = output / "drafts.json"
    drafts = []
    if draft_path.exists():
        saved = json.loads(draft_path.read_text(encoding="utf-8"))
        drafts = saved["rows"]
        if (saved["config"] != config or
                [row["id"] for row in drafts] != expected_ids[:len(drafts)]):
            raise ValueError("Saved drafts do not match this run. Use a different --output directory.")

    remaining = rows[len(drafts):]
    questions = (row["question"] for row in remaining)
    if remaining:
        for row, draft in zip(remaining, generate_drafts(questions), strict=True):
            answer, status = score_draft(draft, row["final_answer"])
            drafts.append({"id": row["id"], "question": row["question"],
                           "draft": draft, "reference_answer": row["final_answer"],
                           "parsed_answer": answer, "status": status})
            save_json(draft_path, {"config": config, "rows": drafts})
            if len(drafts) == len(rows) or len(drafts) % 20 == 0:
                print(f"Generated {len(drafts)}/{len(rows)} drafts.", flush=True)

    selected = drafts[:len(rows)]
    metrics = summarize(selected)
    save_json(output / f"metrics-{len(rows)}.json", metrics)
    if len(rows) == 5:
        for row in selected:
            print(f"\n{row['id']}\n{row['question']}\n{row['draft']}\n"
                  f"Reference: {row['reference_answer']}  Score: {row['status']}")
    print(f"Accuracy: {metrics['correct']}/{metrics['total']} ({metrics['accuracy']:.1%}), "
          f"malformed: {metrics['malformed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=(5, 200), default=5)
    parser.add_argument("--train-file", type=Path, help="Use the verified GSM8K training parquet on disk.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "phase-03")
    args = parser.parse_args()

    try:
        manifest_file = ROOT / "data" / "processed" / "gsm8k-splits.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest != make_manifest():
            raise ValueError("Split manifest has changed. Regenerate it with src/prepare_dataset.py.")
        indices = manifest["splits"]["validation"]["indices"]
        try:
            train_file = resolve_training_file(args.train_file)
        except OSError as error:
            raise OSError(f"Could not load GSM8K. Save {DOWNLOAD_URL} as "
                          "data/raw/gsm8k-main-train.parquet.") from error
        rows = read_training_rows(train_file, indices[:args.limit])
        config = {
            "model": MODEL, "model_revision": MODEL_REVISION,
            "dataset_revision": manifest["revision"], "split": "validation",
            "system_prompt": SYSTEM, "max_new_tokens": MAX_NEW_TOKENS,
            "decoding": "greedy", "precision": "bfloat16",
            "torch": version("torch"), "transformers": version("transformers"),
        }
        run_baseline(rows, [f"train:{index}" for index in indices], config, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Baseline could not run: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
