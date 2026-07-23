from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from prism_text_detector import train_baseline


def test_choose_threshold_respects_target_fpr():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.9, 0.6, 0.7, 0.8, 0.95])

    threshold = train_baseline.choose_threshold(y_true, y_prob, target_fpr=0.0)
    predictions = (y_prob >= threshold).astype(int)
    false_positives = int(((predictions == 1) & (y_true == 0)).sum())
    assert false_positives == 0


def test_group_split_falls_back_for_tiny_group_count():
    frame = pd.DataFrame(
        {
            "text": [f"text {i}" for i in range(8)],
            "label": [0, 1, 0, 1, 0, 1, 0, 1],
            "_group": ["q0", "q0", "q1", "q1", "q2", "q2", "q3", "q3"],
        }
    )
    train, holdout = train_baseline._group_split(frame, test_size=0.25, random_state=0)
    assert len(train) + len(holdout) == len(frame)


def test_group_split_falls_back_further_when_stratify_infeasible():
    # Only 1 sample of each class in a 2-row frame: stratified splitting is
    # mathematically impossible and must not raise.
    frame = pd.DataFrame({"text": ["a", "b"], "label": [0, 1], "_group": ["q0", "q1"]})
    train, holdout = train_baseline._group_split(frame, test_size=0.5, random_state=0)
    assert len(train) + len(holdout) == len(frame)


def test_group_split_keeps_groups_disjoint_with_enough_groups():
    rows = []
    for q in range(20):
        rows.append({"text": f"human answer {q}", "label": 0, "_group": f"q{q}"})
        rows.append({"text": f"ai answer {q}", "label": 1, "_group": f"q{q}"})
    frame = pd.DataFrame(rows)

    train, holdout = train_baseline._group_split(frame, test_size=0.3, random_state=0)

    assert set(train["_group"]).isdisjoint(set(holdout["_group"]))
    assert len(train) + len(holdout) == len(frame)


def test_end_to_end_baseline_training(tmp_path):
    """Full CLI training run on a synthetic dataset large enough to exercise
    the real grouped split (not the tiny-fixture fallback)."""
    data_path = tmp_path / "synthetic_hc3.jsonl"
    records = []
    for i in range(40):
        records.append(
            json.dumps(
                {
                    "question": f"question {i}",
                    "human_answers": [
                        f"People often say things casually, like number {i}, without much structure."
                    ],
                    "chatgpt_answers": [
                        f"It is important to note that, regarding topic {i}, several factors "
                        "contribute significantly to the outcome."
                    ],
                }
            )
        )
    data_path.write_text("\n".join(records), encoding="utf-8")

    out_dir = tmp_path / "artifacts"
    argv = [
        "train_baseline",
        "--data", str(data_path),
        "--out", str(out_dir),
        "--mode", "baseline",
        "--min-chars", "1",
        "--min-df", "1",
        "--max-features", "500",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_baseline.main()
    finally:
        sys.argv = old_argv

    assert (out_dir / "model.pkl").exists()
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["mode"] == "baseline"
    assert metrics["total_rows"] == 80
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_end_to_end_enhanced_training_writes_learned_combiner(tmp_path, monkeypatch):
    """The enhanced-mode CLI must fit and save a learned combiner instead of
    the old hardcoded 0.45/0.30/0.25 weights."""
    from prism_text_detector import ensemble as ensemble_module

    # Force the perplexity-free path: keeps this test fast/deterministic and
    # exercises the same fit_combiner() code path regardless of whether
    # torch/transformers happen to be installed in the test environment.
    monkeypatch.setattr(ensemble_module, "perplexity_available", lambda: False)

    import random

    rng = random.Random(0)
    human_words = ["honestly", "kinda", "stuff", "thing", "guess", "maybe", "pretty",
                   "really", "basically", "sorta", "went", "said", "looked", "felt"]
    ai_words = ["furthermore", "consequently", "comprehensive", "significant", "utilize",
                "facilitate", "optimal", "framework", "methodology", "implementation",
                "substantial", "fundamental", "strategic", "enhance"]

    records = []
    for i in range(30):
        human_text = " ".join(rng.choices(human_words, k=10)) + f" about topic {i}."
        ai_text = " ".join(rng.choices(ai_words, k=10)) + f" regarding case {i}."
        records.append(
            json.dumps({"question": f"q{i}", "human_answers": [human_text], "chatgpt_answers": [ai_text]})
        )
    data_path = tmp_path / "synthetic_hc3.jsonl"
    data_path.write_text("\n".join(records), encoding="utf-8")

    out_dir = tmp_path / "artifacts"
    argv = [
        "train_baseline",
        "--data", str(data_path),
        "--out", str(out_dir),
        "--mode", "enhanced",
        "--min-chars", "1",
        "--min-df", "1",
        "--combiner-max-rows", "10",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_baseline.main()
    finally:
        sys.argv = old_argv

    meta = json.loads((out_dir / "ensemble_meta.json").read_text(encoding="utf-8"))
    assert "combiner" in meta
    assert meta["combiner"]["type"] == "logistic_regression"
    assert meta["combiner"]["signals"] == ["stylometric", "linguistic"]
    assert meta["combiner"]["requires_perplexity"] is False
    assert meta["combiner"]["fitted_rows"] <= 10
    # The old hardcoded constants must be gone, not just superseded.
    assert "weights" not in meta or meta.get("weights") != {
        "stylometric": 0.45, "perplexity": 0.30, "linguistic": 0.25,
    }
