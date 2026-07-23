from __future__ import annotations

import math

import pytest

from prism_text_detector.advanced_features import (
    AdvancedFeaturesTransformer,
    FEATURE_NAMES,
    extract_advanced_features,
)

SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog. It was a sunny afternoon, "
    "and the dog did not seem to mind. Moreover, the fox continued on its way, "
    "unaware of the dog's indifference.\n\n"
    "Later that day, the fox returned. This time, the dog barked twice."
)


def test_extract_advanced_features_length_matches_names():
    values = extract_advanced_features(SAMPLE_TEXT)
    assert len(values) == len(FEATURE_NAMES) == 30


def test_extract_advanced_features_no_nan_or_inf():
    values = extract_advanced_features(SAMPLE_TEXT)
    assert all(math.isfinite(v) for v in values)


def test_extract_advanced_features_empty_text_is_all_zero():
    values = extract_advanced_features("")
    assert values == [0.0] * len(FEATURE_NAMES)


def test_mattr_50_incremental_matches_naive_reference():
    # >= 50 words forces the windowed branch rather than the short-text path.
    words = [f"word{i % 20}" for i in range(120)]
    text = " ".join(words) + "."

    values = dict(zip(FEATURE_NAMES, extract_advanced_features(text)))

    window_size = 50
    naive_ttrs = [
        len(set(words[i : i + window_size])) / window_size
        for i in range(len(words) - window_size + 1)
    ]
    expected = sum(naive_ttrs) / len(naive_ttrs)

    assert values["mattr_50"] == pytest.approx(expected, rel=1e-9)


def test_advanced_features_transformer_shape():
    texts = [SAMPLE_TEXT, "Short.", ""]
    transformed = AdvancedFeaturesTransformer().fit_transform(texts)
    assert transformed.shape == (3, len(FEATURE_NAMES))
