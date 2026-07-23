from __future__ import annotations

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from website.backend import feedback_store


def _redirect_storage(monkeypatch, tmp_path):
    monkeypatch.setattr(feedback_store, "_FEEDBACK_DIR", tmp_path)
    monkeypatch.setattr(feedback_store, "_FEEDBACK_FILE", tmp_path / "reviewed.jsonl")


def test_summary_is_empty_before_any_feedback(tmp_path, monkeypatch):
    _redirect_storage(monkeypatch, tmp_path)
    summary = feedback_store.feedback_summary()
    assert summary == {"total": 0, "agreed": 0, "corrected": 0, "file": summary["file"]}


def test_record_and_summarize_feedback(tmp_path, monkeypatch):
    _redirect_storage(monkeypatch, tmp_path)

    # Model said AI, reviewer says human -> disagreement (a correction)
    feedback_store.record_feedback(
        text="This is a human-written sentence about gardening.",
        label=0,
        model_verdict="Likely AI-Generated",
        model_probability=0.81,
    )
    # Model said AI, reviewer confirms AI -> agreement
    feedback_store.record_feedback(
        text="Furthermore, this comprehensive analysis demonstrates significant findings.",
        label=1,
        model_verdict="Likely AI-Generated",
        model_probability=0.81,
    )

    summary = feedback_store.feedback_summary()
    assert summary["total"] == 2
    assert summary["corrected"] == 1
    assert summary["agreed"] == 1


def test_feedback_file_is_loadable_by_data_hc3(tmp_path, monkeypatch):
    """The whole point of storing feedback as {"text","label"} JSONL is that
    it's directly reusable as training data — verify that claim is true."""
    _redirect_storage(monkeypatch, tmp_path)
    feedback_file = tmp_path / "reviewed.jsonl"

    feedback_store.record_feedback(
        text="A perfectly ordinary human sentence with some personality to it.",
        label=0,
        model_verdict="Likely Human",
        model_probability=0.2,
    )
    feedback_store.record_feedback(
        text="Consequently, the implementation yields substantial improvements across the board.",
        label=1,
        model_verdict="Likely AI-Generated",
        model_probability=0.9,
    )

    from prism_text_detector.data_hc3 import load_hc3

    frame = load_hc3(feedback_file, min_chars=1)
    assert sorted(frame["label"].unique().tolist()) == [0, 1]
    assert len(frame) == 2
