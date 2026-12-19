import json

import pytest

from src import run_baseline


@pytest.mark.parametrize(("draft", "expected", "status"), [
    ("Calc: 1250 + 0 = 1250\nFinal answer: +1,250.00\n", "1250", "correct"),
    ("Final answer: -4.75", "-4.750", "correct"),
    ("Final answer: -5", "5", "incorrect"),
    ("Final answer: 1,2", "12", "malformed"),
    ("Final answer: 12 dollars", "12", "malformed"),
    ("Final answer: 12\nSome other text", "12", "malformed"),
    ("The total is 12.", "12", "malformed"),
])
def test_score_draft(draft, expected, status):
    assert run_baseline.score_draft(draft, expected)[1] == status


def test_full_run_reuses_saved_pilot_drafts(tmp_path, monkeypatch):
    rows = [{"id": f"train:{i}", "question": f"Question {i}", "final_answer": "7"}
            for i in range(6)]
    ids = [row["id"] for row in rows]
    sent_questions = []

    def generate(questions):
        for question in questions:
            sent_questions.append(question)
            yield "Final answer: 7" if question != "Question 5" else "No answer"

    monkeypatch.setattr(run_baseline, "generate_drafts", generate)
    config = {"model_revision": "test"}
    run_baseline.run_baseline(rows[:5], ids, config, tmp_path)
    initial = json.loads((tmp_path / "drafts.json").read_text(encoding="utf-8"))
    run_baseline.run_baseline(rows, ids, config, tmp_path)
    extended = json.loads((tmp_path / "drafts.json").read_text(encoding="utf-8"))
    metrics = json.loads((tmp_path / "metrics-6.json").read_text(encoding="utf-8"))
    assert sent_questions == [row["question"] for row in rows]
    assert extended["rows"][:5] == initial["rows"]
    assert metrics == {"total": 6, "correct": 5, "incorrect": 0, "malformed": 1, "accuracy": 5 / 6}
