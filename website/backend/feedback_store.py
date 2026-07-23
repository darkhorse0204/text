"""Human-in-the-loop feedback storage for the PRISM web application.

Every analysis result the model produces can be confirmed or corrected by a
human reviewer through /api/feedback. Corrections are appended to a JSONL
file using the same {"text", "label"} shape data_hc3.py already knows how to
read — so the accumulated feedback log is a drop-in --data source for the
next training run, with zero extra tooling.

This is intentionally *not* a full active-learning pipeline (no automatic
retraining trigger, no scheduling): the human confirms/corrects, the file
grows, and a person decides when there's enough to retrain on. Automating
that decision is future work, not something to fake here.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

_FEEDBACK_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts" / "feedback"
_FEEDBACK_FILE = _FEEDBACK_DIR / "reviewed.jsonl"


def record_feedback(
    text: str,
    label: int,
    model_verdict: str,
    model_probability: float,
    note: str | None = None,
) -> dict[str, Any]:
    """Append one human-reviewed row to the feedback log.

    *label* follows the project-wide convention: 0 = human, 1 = synthetic.
    """
    _FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)

    model_agreed = (label == 1) == ("ai" in model_verdict.lower())
    entry = {
        "text": text,
        "label": label,
        "source": "human_feedback",
        "model_verdict": model_verdict,
        "model_probability": model_probability,
        "model_agreed": model_agreed,
        "note": note,
        "timestamp": time.time(),
    }

    with _FEEDBACK_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")

    return entry


def feedback_summary() -> dict[str, Any]:
    """Aggregate counts over the feedback log so far."""
    if not _FEEDBACK_FILE.exists():
        return {"total": 0, "agreed": 0, "corrected": 0, "file": str(_FEEDBACK_FILE)}

    total = 0
    agreed = 0
    with _FEEDBACK_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            total += 1
            if json.loads(line).get("model_agreed"):
                agreed += 1

    return {
        "total": total,
        "agreed": agreed,
        "corrected": total - agreed,
        "file": str(_FEEDBACK_FILE),
    }
