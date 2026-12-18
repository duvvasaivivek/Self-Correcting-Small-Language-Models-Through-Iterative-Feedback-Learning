import pytest

from src import prepare_dataset
from src.prepare_dataset import make_manifest, parse_reference


def test_gsm8k_reference_keeps_calculations_and_normalizes_final_answer():
    assert parse_reference("After the refund, 300-1500=<<300-1500=-1200>>-1200.\n#### -1,200") == {
        "worked_solution": "After the refund, 300-1500=<<300-1500=-1200>>-1200.",
        "calculations": ["300-1500=-1200"],
        "final_answer": "-1200",
    }


@pytest.mark.parametrize("answer", ["Reasoning only", "Reasoning\n#### 1,2", "Reasoning\n#### 12 dollars"])
def test_gsm8k_reference_rejects_missing_or_malformed_final_answer(answer):
    with pytest.raises(ValueError):
        parse_reference(answer)


def test_split_manifest_is_reproducible_and_keeps_training_groups_disjoint():
    manifest = make_manifest()
    assert manifest == make_manifest()
    seen = set()
    for name, size in (("validation", 200), ("initial_pool", 1024), ("fresh_pool", 512), ("test", 300)):
        group = manifest["splits"][name]
        official = "test" if name == "test" else "train"
        assert group["official_split"] == official
        ids = {(official, index) for index in group["indices"]}
        assert len(group["indices"]) == len(ids) == size
        assert all(0 <= index < manifest["source_rows"][official] for _, index in ids)
        assert seen.isdisjoint(ids)
        seen.update(ids)


def test_local_training_file_takes_precedence_over_download(tmp_path, monkeypatch):
    cached = tmp_path / "gsm8k-main-train.parquet"
    cached.touch()
    monkeypatch.setattr(prepare_dataset, "LOCAL_TRAIN_FILE", cached)
    assert prepare_dataset.resolve_training_file(None) == cached
    explicit = tmp_path / "downloaded.parquet"
    assert prepare_dataset.resolve_training_file(explicit) == explicit
