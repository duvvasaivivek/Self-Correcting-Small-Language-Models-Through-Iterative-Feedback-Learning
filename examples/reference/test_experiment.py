import pytest

from experiment import make_splits, messages, pick_continuation, read_json, save_json
from feedback import arithmetic, check_draft, extract_answer, reference_target
from report import CONDITIONS, build_report, paired_interval, score, summarize


def test_checker_flags_math_and_format_errors_without_providing_gold():
    draft = "Calc: 8 * 7 = 54\nCalc: 5 / 0 = 2\nThe answer is 54."
    feedback = check_draft(draft)
    assert "Recheck `8 * 7 = 54`." in feedback
    assert "valid arithmetic equation" in feedback
    assert "Final answer:" in feedback
    assert "56" not in feedback
    assert check_draft("Calc: 0.1 + 0.2 = 0.3\nFinal answer: 0.3").startswith(
        "No arithmetic errors detected."
    )


@pytest.mark.parametrize("expression", ["2**32", "7//2", "__import__('os')", "[1][0]"])
def test_arithmetic_accepts_only_basic_operations(expression):
    with pytest.raises(ValueError):
        arithmetic(expression)


def test_reference_conversion_and_numeric_scoring():
    target = reference_target("They bought 200 extra: <<1000+200=1200>>.\n#### 1,200")
    assert "Calc: 1000+200=1200" in target
    assert extract_answer(target) == extract_answer("Final answer: +1200.00") == 1200
    assert extract_answer("Final answer: 1,2,00") is None
    assert extract_answer("Final answer: 1200\nMore text") is None


def test_splits_and_revision_prompt_boundaries():
    splits = make_splits(7473, 1319)
    assert splits == make_splits(7473, 1319)
    train = splits["validation"] + splits["initial_pool"] + splits["fresh_pool"]
    assert len(set(train)) == len(train) == 1736
    assert len(set(splits["test"])) == 300
    chat = messages("A question", "A draft", "One issue")
    assert [entry["role"] for entry in chat] == ["system", "user", "assistant", "user"]
    assert chat[-1]["content"].startswith("One issue")


def test_targeted_selection_prioritizes_remaining_errors():
    rows = [{"id": i, "reference": "Final answer: 10"} for i in range(512)]
    revisions = {i: f"Final answer: {9 if i < 256 else 10}" for i in range(512)}
    targeted, control = pick_continuation(rows, revisions)
    assert {row["id"] for row in targeted} == set(range(256))
    assert len({row["id"] for row in control}) == 256
    assert any(row["id"] >= 256 for row in control)


def test_metrics_distinguish_repairs_from_regressions():
    rows = [
        {"id": i, "reference": "Final answer: 4",
         "outputs": {"draft": initial, "round1": revised}}
        for i, (initial, revised) in enumerate([
            ("Final answer: 4", "unknown"), ("Final answer: 5", "Final answer: 4"),
            ("Final answer: 4", "Final answer: 4"),
        ])
    ]
    flags, malformed = score(rows)
    observed = summarize(flags["draft"], flags["round1"], malformed["round1"])
    assert observed["repaired"] == observed["regressed"] == observed["malformed"] == 1
    assert observed["initial_correct"] == 2
    assert observed["initial_wrong"] == 1
    assert paired_interval([True] * 5, [False] * 5, draws=100) == (1, 1, 1)


def test_report_writes_artifacts_for_complete_fixture(tmp_path):
    save_json(tmp_path / "manifest.json",
              {"model_revision": "fixture", "dataset_revision": "fixture",
               "gpu": "fixture", "seq_length": 512})
    rows = [{"id": i, "question": "Test question", "reference": "Final answer: 4",
             "feedback": "Fixture", "outputs": {
                 name: "Final answer: 4" if name == "round2_targeted" else "Final answer: 3"
                 for name in CONDITIONS}}
            for i in range(300)]
    save_json(tmp_path / "test_predictions.json", rows)
    build_report(tmp_path)
    assert read_json(tmp_path / "metrics.json")["conditions"]["round2_targeted"]["repaired"] == 300
    assert "300/300" in (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert (tmp_path / "revisions.png").stat().st_size > 0
