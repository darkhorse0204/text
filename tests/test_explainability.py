from __future__ import annotations

import numpy as np
import pytest

from prism_text_detector.explainability import (
    build_explanation,
    confidence_level,
    highlight_sentences,
    verdict_from_probability,
)


def test_verdict_thresholds():
    assert verdict_from_probability(0.9, word_count=100) == "Likely AI-Generated"
    assert verdict_from_probability(0.6, word_count=100) == "Possibly AI-Generated"
    assert verdict_from_probability(0.1, word_count=100) == "Likely Human"
    assert verdict_from_probability(0.5, word_count=100) == "Uncertain — Needs Review"
    assert verdict_from_probability(0.9, word_count=10) == "Text Too Short"


def test_confidence_level_thresholds():
    assert confidence_level(0.95, word_count=100) == "very high"
    assert confidence_level(0.5, word_count=100) == "low"
    assert confidence_level(0.9, word_count=10) == "very low (insufficient data)"


def test_build_explanation_short_text_fallback():
    text = build_explanation(0.5, 0.5, False, 0.0, None, [], 0.5, word_count=10)
    assert "too short" in text.lower()


def test_highlight_sentences_heuristic_path_without_model():
    text = "This is one sentence. This is another sentence. And a third one here."
    results = highlight_sentences(text, model=None)
    assert len(results) == 3
    assert all(0.0 <= r["ai_score"] <= 1.0 for r in results)


class _FakeModel:
    """Duck-typed sklearn-like model: longer text -> higher AI score."""

    def predict_proba(self, texts):
        scores = [min(1.0, len(t) / 200.0) for t in texts]
        return np.array([[1 - s, s] for s in scores])


def test_highlight_sentences_model_path_batches_correctly():
    text = (
        "Short one. "
        "This is a noticeably longer sentence that should shift the score more. "
        "Another short one. "
        "Yet another moderately sized sentence goes here."
    )
    results = highlight_sentences(text, model=_FakeModel())
    assert len(results) == 4
    assert all(0.0 <= r["ai_score"] <= 1.0 for r in results)


def test_highlight_sentences_matches_manual_leave_one_out():
    """The batched refactor must reproduce the original per-sentence math exactly."""
    sentences = [
        "Alpha bravo charlie.",
        "Delta echo foxtrot golf.",
        "Hotel india juliet kilo lima.",
    ]
    text = " ".join(sentences)
    model = _FakeModel()

    results = highlight_sentences(text, model=model)

    full_prob = model.predict_proba([" ".join(sentences)])[:, 1][0]
    for i, r in enumerate(results):
        reduced = " ".join(s for j, s in enumerate(sentences) if j != i)
        reduced_prob = model.predict_proba([reduced])[:, 1][0]
        expected = max(0.0, min(1.0, 0.5 + (full_prob - reduced_prob) * 3))
        assert r["ai_score"] == pytest.approx(round(expected, 3), abs=1e-9)


def test_highlight_sentences_few_sentences_scores_directly():
    text = "Only one sentence here."
    results = highlight_sentences(text, model=_FakeModel())
    assert len(results) == 1
