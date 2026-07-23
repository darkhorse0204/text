from __future__ import annotations

import math

from prism_text_detector.features import TextStatsTransformer, _stats, build_text_baseline


def test_stats_output_length_and_finite():
    values = _stats("This is a simple test sentence. It has two sentences!")
    assert len(values) == 14
    assert all(math.isfinite(v) for v in values)


def test_stats_handles_empty_string():
    values = _stats("")
    assert len(values) == 14
    assert all(math.isfinite(v) for v in values)


def test_text_stats_transformer_shape():
    texts = ["Hello world.", "Another example sentence here!", ""]
    transformed = TextStatsTransformer().fit_transform(texts)
    assert transformed.shape == (3, 14)


def test_build_text_baseline_end_to_end():
    texts = [
        "People exercise to stay healthy and reduce stress.",
        "Physical activity supports cardiovascular health and improves mood regulation significantly.",
    ] * 6
    labels = [0, 1] * 6

    model = build_text_baseline(max_features=200, min_df=1)
    model.fit(texts, labels)

    probs = model.predict_proba(texts)[:, 1]
    assert probs.shape == (len(texts),)
    assert ((probs >= 0) & (probs <= 1)).all()
