"""Pin GSM8K, reserve experiment splits, and inspect five training rows."""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
TRAIN_FILE = "main/train-00000-of-00001.parquet"
TRAIN_SHA256 = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"
DOWNLOAD_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{TRAIN_FILE}"
SEED = 42
TRAIN_SIZE = 7473
TEST_SIZE = 1319
ROOT = Path(__file__).resolve().parents[1]
LOCAL_TRAIN_FILE = ROOT / "data" / "raw" / "gsm8k-main-train.parquet"
FINAL_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")


def parse_reference(answer):
    reasoning, separator, final = answer.rpartition("\n#### ")
    final = final.strip()
    if not separator or not FINAL_NUMBER.fullmatch(final):
        raise ValueError("Expected a trailing GSM8K line of the form #### <number>.")
    return {
        "worked_solution": reasoning.strip(),
        "calculations": re.findall(r"<<([^<>]+)>>", reasoning),
        "final_answer": final.replace(",", ""),
    }


def make_manifest():
    train = random.Random(SEED).sample(range(TRAIN_SIZE), TRAIN_SIZE)
    test = random.Random(SEED).sample(range(TEST_SIZE), 300)
    return {
        "dataset": DATASET,
        "configuration": "main",
        "revision": REVISION,
        "seed": SEED,
        "source_rows": {"train": TRAIN_SIZE, "test": TEST_SIZE},
        "training_file": {"path": TRAIN_FILE, "sha256": TRAIN_SHA256},
        "splits": {
            "validation": {"official_split": "train", "indices": train[:200]},
            "initial_pool": {"official_split": "train", "indices": train[200:1224]},
            "fresh_pool": {"official_split": "train", "indices": train[1224:1736]},
            "test": {"official_split": "test", "indices": test},
        },
    }


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def download_training_file():
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id=DATASET, repo_type="dataset", revision=REVISION, filename=TRAIN_FILE,
        cache_dir=ROOT / "data" / "raw" / "hub", etag_timeout=5,
    ))


def resolve_training_file(explicit_path):
    if explicit_path is not None:
        return explicit_path
    if LOCAL_TRAIN_FILE.is_file():
        return LOCAL_TRAIN_FILE
    return download_training_file()


def read_training_rows(path, indices):
    import pyarrow.parquet as parquet

    if hashlib.sha256(path.read_bytes()).hexdigest() != TRAIN_SHA256:
        raise ValueError("Training file does not match the pinned GSM8K SHA-256.")
    with parquet.ParquetFile(path) as table:
        if table.metadata.num_rows != TRAIN_SIZE:
            raise ValueError(f"Expected {TRAIN_SIZE} training rows.")
        rows = table.read(columns=["question", "answer"]).take(list(indices)).to_pylist()
    return [
        {"id": f"train:{index}", "question": row["question"], **parse_reference(row["answer"])}
        for index, row in zip(indices, rows, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--splits-only", action="store_true", help="Write split IDs without downloading data.")
    source.add_argument("--train-file", type=Path, help="Use the pinned training parquet already on disk.")
    args = parser.parse_args()

    manifest = make_manifest()
    save_json(ROOT / "data" / "processed" / "gsm8k-splits.json", manifest)
    counts = ", ".join(f"{name}={len(group['indices'])}" for name, group in manifest["splits"].items())
    print(f"Saved data/processed/gsm8k-splits.json ({counts}).", flush=True)
    if args.splits_only:
        return 0
    try:
        preview = read_training_rows(resolve_training_file(args.train_file), range(5))
    except (OSError, ValueError) as error:
        print(f"Could not inspect the training data: {error}", file=sys.stderr)
        print(f"Download {DOWNLOAD_URL} and save it as data/raw/{LOCAL_TRAIN_FILE.name}.",
              file=sys.stderr)
        return 1
    save_json(ROOT / "runs" / "phase-02" / "training-preview.json", preview)
    for example in preview:
        print(f"\n{example['id']}\n{example['question']}\n{example['worked_solution']}")
        print(f"Calculations: {', '.join(example['calculations'])}")
        print(f"Final answer: {example['final_answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
