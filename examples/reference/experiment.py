"""Run the local GSM8K correction experiment from a single CLI."""

import argparse
import json
import math
import platform
import random
import time
from contextlib import contextmanager
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from feedback import check_draft, extract_answer, reference_target

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = "openai/gsm8k"
SEED = 42
NEW_TOKENS = 192
FORMAT = "Write calculations as Calc: expression = number. End with Final answer: number."
SYSTEM = "Solve grade-school math word problems. " + FORMAT


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_splits(train_size, test_size):
    train = random.Random(SEED).sample(range(train_size), train_size)
    test = random.Random(SEED).sample(range(test_size), 300)
    return {
        "validation": train[:200],
        "initial_pool": train[200:1224],
        "fresh_pool": train[1224:1736],
        "test": test,
    }


def messages(question, draft=None, feedback=None):
    context = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    if draft is not None:
        context.extend([
            {"role": "assistant", "content": draft},
            {"role": "user", "content": feedback + " Solve the original problem again. " + FORMAT},
        ])
    return context


def pick_initial(records):
    correct = [row for row in records if row["draft_correct"]][:96]
    wrong = [row for row in records if not row["draft_correct"]]
    result = correct + wrong[:384 - len(correct)]
    if len(result) < 384:
        raise ValueError("Not enough eligible initial examples under the sequence budget.")
    random.Random(SEED).shuffle(result)
    return result


def pick_continuation(records, first_revisions):
    rng = random.Random(SEED)
    shuffled = records.copy()
    rng.shuffle(shuffled)
    if len(shuffled) < 256:
        raise ValueError("Not enough eligible fresh examples under the sequence budget.")
    targeted = sorted(shuffled, key=lambda row: extract_answer(first_revisions[row["id"]])
                      == extract_answer(row["reference"]))[:256]
    rng.shuffle(targeted)
    return targeted, shuffled[:256]


class Experiment:
    def __init__(self, args):
        import torch
        from datasets import load_dataset, load_dataset_builder
        from huggingface_hub import HfApi
        from transformers import AutoTokenizer, set_seed

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This profile requires a CUDA GPU with BF16 support.")
        self.torch = torch
        self.root = args.output
        self.sequence_length = args.seq_length
        self.batch_size = args.batch_size
        set_seed(SEED)

        manifest_path = self.root / "manifest.json"
        if manifest_path.exists():
            self.manifest = read_json(manifest_path)
            for key, value in (("seq_length", self.sequence_length),
                               ("model_revision", args.model_revision),
                               ("dataset_revision", args.dataset_revision)):
                if value is not None and self.manifest[key] != value:
                    raise ValueError(f"Use a new output directory to change {key}.")
        else:
            api = HfApi()
            self.manifest = {
                "model": MODEL, "dataset": DATASET, "seed": SEED,
                "model_revision": args.model_revision or api.model_info(MODEL, timeout=20).sha,
                "dataset_revision": args.dataset_revision or api.dataset_info(DATASET, timeout=20).sha,
                "seq_length": self.sequence_length, "max_new_tokens": NEW_TOKENS,
                "python": platform.python_version(),
                "packages": {name: version(name) for name in
                             ("torch", "transformers", "peft", "datasets", "accelerate")},
                "gpu": torch.cuda.get_device_name(),
                "cuda": torch.version.cuda,
            }
            save_json(manifest_path, self.manifest)
        self.dataset_revision = self.manifest["dataset_revision"]
        builder = load_dataset_builder(DATASET, "main", revision=self.dataset_revision)
        splits = builder.info.splits
        self.ids = make_splits(splits["train"].num_examples, splits["test"].num_examples)
        save_json(self.root / "splits.json", self.ids)
        self.load_dataset = load_dataset
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=self.manifest["model_revision"])
        self.tokenizer.padding_side = "left"

    @contextmanager
    def model(self, adapter=None, training=False):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=self.manifest["model_revision"], dtype=self.torch.bfloat16
        ).to("cuda")
        try:
            if adapter:
                model = PeftModel.from_pretrained(model, adapter, is_trainable=training)
            elif training:
                model = get_peft_model(model, LoraConfig(
                    task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]
                ))
            yield model
        finally:
            model.to("cpu")
            del model
            self.torch.cuda.empty_cache()

    def rows(self, group):
        split = "test" if group == "test" else "train"
        dataset = self.load_dataset(DATASET, "main", revision=self.dataset_revision, split=split)
        return [{
            "id": f"{split}:{index}",
            "question": dataset[index]["question"],
            "reference": reference_target(dataset[index]["answer"]),
        } for index in self.ids[group]]

    def generate(self, model, prompts, cache):
        texts = read_json(cache) if cache.exists() else []
        if len(texts) > len(prompts):
            raise ValueError(f"Invalid generation cache: {cache}")
        batch_size = self.batch_size
        model.eval()
        while len(texts) < len(prompts):
            chunk = prompts[len(texts):len(texts) + batch_size]
            rendered = [self.tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            ) for chat in chunk]
            try:
                inputs = self.tokenizer(
                    rendered, padding=True, add_special_tokens=False, return_tensors="pt"
                ).to("cuda")
                with self.torch.inference_mode():
                    output = model.generate(
                        **inputs, max_new_tokens=NEW_TOKENS, do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
                    )
                texts.extend(self.tokenizer.batch_decode(
                    output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
                ))
                del inputs, output
            except self.torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                if "inputs" in locals():
                    del inputs
                self.torch.cuda.empty_cache()
                continue
            save_json(cache, texts)
            if len(texts) == len(prompts) or len(texts) % 128 == 0:
                print(f"{cache.stem}: {len(texts)}/{len(prompts)}", flush=True)
        return texts

    def draft(self, model, rows, group):
        return self.generate(model, [messages(row["question"]) for row in rows],
                             self.root / "generations" / f"{group}-draft.json")

    def revise(self, model, rows, drafts, name, generic=False):
        prompts = [messages(row["question"], draft,
                            "Review your answer for mistakes." if generic else check_draft(draft))
                   for row, draft in zip(rows, drafts, strict=True)]
        return self.generate(model, prompts, self.root / "generations" / f"{name}.json")

    def training_records(self, rows, drafts):
        records = []
        for row, draft in zip(rows, drafts, strict=True):
            correct = extract_answer(draft) == extract_answer(row["reference"])
            feedback = check_draft(draft)
            preserve = correct and feedback.startswith("No arithmetic errors detected.")
            target = draft.strip() if preserve else row["reference"]
            context = messages(row["question"], draft, feedback)
            prefix = self.tokenizer.apply_chat_template(context, tokenize=True, add_generation_prompt=True)
            target_ids = self.tokenizer.encode(target, add_special_tokens=False)
            tokens = prefix + target_ids + [self.tokenizer.eos_token_id]
            if len(tokens) <= self.sequence_length:
                records.append({**row, "draft": draft, "feedback": feedback, "target": target,
                                "draft_correct": correct, "input_ids": tokens,
                                "labels": [-100] * len(prefix) + tokens[len(prefix):]})
        return records

    def train(self, records, name, initial=None):
        from transformers import Trainer, TrainingArguments, set_seed

        output = self.root / "adapters" / name
        metrics = output / "run.json"
        if metrics.exists():
            return output
        if not records:
            raise ValueError("Training requires at least one eligible record.")
        save_json(self.root / "training" / f"{name}.json", [
            {k: v for k, v in row.items() if k not in ("input_ids", "labels")} for row in records
        ])
        set_seed(SEED)
        with self.model(initial, training=True) as model:
            model.config.use_cache = False
            def collate(batch):
                row, = batch
                return {"input_ids": self.torch.tensor([row["input_ids"]]),
                        "labels": self.torch.tensor([row["labels"]]),
                        "attention_mask": self.torch.ones(1, len(row["input_ids"]), dtype=self.torch.long)}

            args = TrainingArguments(
                output_dir=str(output), num_train_epochs=1, per_device_train_batch_size=1,
                gradient_accumulation_steps=8, learning_rate=1e-4, bf16=True,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                optim="adamw_torch", seed=SEED, report_to="none", save_strategy="no",
                logging_steps=10, dataloader_pin_memory=False, remove_unused_columns=False,
            )
            trainer = Trainer(model=model, args=args, train_dataset=records, data_collator=collate)
            self.torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = trainer.train()
            self.torch.cuda.synchronize()
            training = {
                "examples": len(records), "seconds": time.perf_counter() - start,
                "peak_allocated_mib": self.torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": self.torch.cuda.max_memory_reserved() / 2**20,
                "training_loss": result.training_loss, "optimizer_steps": result.global_step,
            }
            if not math.isfinite(result.training_loss):
                raise RuntimeError("Training loss is not finite.")
            trainer.save_model()
            del trainer
        save_json(metrics, training)
        return output

    def smoke(self):
        rows = self.rows("initial_pool")[:64]
        records = self.training_records(rows, ["Calc: 3 * 3 = 8\nFinal answer: 8"] * len(rows))[:16]
        if len(records) != 16:
            raise ValueError("The smoke test requires 16 encodable examples.")
        adapter = self.train(records, "smoke")
        with self.model(adapter) as model:
            self.draft(model, rows[:1], "smoke")
        print("GPU smoke test and adapter reload passed.")

    def baseline(self):
        rows = self.rows("validation")
        with self.model() as model:
            drafts = self.draft(model, rows, "validation")
            results = {"draft": drafts,
                       "generic_review": self.revise(model, rows, drafts, "validation-generic", True),
                       "checker_only": self.revise(model, rows, drafts, "validation-checker")}
        self.save_predictions("validation", rows, results)

    def fit(self):
        initial, fresh = self.rows("initial_pool"), self.rows("fresh_pool")
        with self.model() as model:
            initial_drafts = self.draft(model, initial, "initial_pool")
            fresh_drafts = self.draft(model, fresh, "fresh_pool")
        eligible_initial = self.training_records(initial, initial_drafts)
        eligible_fresh = self.training_records(fresh, fresh_drafts)
        save_json(self.root / "training" / "eligible_counts.json",
                  {"initial": len(eligible_initial), "fresh": len(eligible_fresh)})
        first = self.train(pick_initial(eligible_initial), "round1")
        with self.model(first) as model:
            revisions = self.revise(model, fresh, fresh_drafts, "fresh-round1")
        targeted, control = pick_continuation(
            eligible_fresh, {row["id"]: text for row, text in zip(fresh, revisions, strict=True)}
        )
        self.train(targeted, "round2_targeted", first)
        self.train(control, "round2_random", first)

    def save_predictions(self, group, rows, results):
        from report import score, summarize

        predictions = [
            {**row, "feedback": check_draft(results["draft"][i]),
             "outputs": {key: values[i] for key, values in results.items()}}
            for i, row in enumerate(rows)
        ]
        flags, malformed = score(predictions)
        save_json(self.root / f"{group}_predictions.json", predictions)
        if group == "validation":
            save_json(self.root / "validation_metrics.json", {
                name: summarize(flags["draft"], outcome, malformed[name])
                for name, outcome in flags.items()
            })

    def evaluate_group(self, group):
        for name in ("round1", "round2_random", "round2_targeted"):
            if not (self.root / "adapters" / name / "run.json").exists():
                raise RuntimeError("Complete training before opening the held-out test split.")
        rows = self.rows(group)
        with self.model() as model:
            drafts = self.draft(model, rows, group)
            results = {"draft": drafts,
                       "generic_review": self.revise(model, rows, drafts, f"{group}-generic", True),
                       "checker_only": self.revise(model, rows, drafts, f"{group}-checker")}
        for name in ("round1", "round2_random", "round2_targeted"):
            with self.model(self.root / "adapters" / name) as model:
                results[name] = self.revise(model, rows, drafts, f"{group}-{name}")
        self.save_predictions(group, rows, results)

    def validate(self):
        self.evaluate_group("validation")

    def evaluate(self):
        validation = self.root / "validation_predictions.json"
        if not validation.exists() or "round2_targeted" not in read_json(validation)[0]["outputs"]:
            raise RuntimeError("Run the full validation benchmark before evaluating the test split.")
        self.evaluate_group("test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "baseline", "fit", "validate", "evaluate", "report"])
    parser.add_argument("--output", type=Path, default=Path("runs/rtx4050"))
    parser.add_argument("--seq-length", type=int, choices=[384, 512], default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model-revision")
    parser.add_argument("--dataset-revision")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.stage == "report":
        from report import build_report
        build_report(args.output)
        return
    missing = [name for name in ("torch", "transformers", "peft", "datasets", "accelerate")
               if find_spec(name) is None]
    if missing:
        parser.error(f"Missing packages: {', '.join(missing)}. Follow the setup in README.md.")
    getattr(Experiment(args), args.stage)()


if __name__ == "__main__":
    main()
