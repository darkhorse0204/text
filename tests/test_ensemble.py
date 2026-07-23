from __future__ import annotations

from prism_text_detector.ensemble import PrismEnsemble


def test_analyze_empty_text_returns_invalid_input():
    ensemble = PrismEnsemble()
    result = ensemble.analyze("")
    assert result["verdict"] == "Invalid Input"


def test_analyze_short_text_flagged_too_short():
    ensemble = PrismEnsemble()
    result = ensemble.analyze("Too short.")
    assert result["verdict"] == "Text Too Short"


def test_analyze_batch_summary_counts():
    ensemble = PrismEnsemble()
    texts = ["Too short.", "Also short."]
    result = ensemble.analyze_batch(texts)
    assert result["summary"]["total"] == 2
    assert len(result["results"]) == 2


def test_analyze_long_text_produces_bounded_probability():
    long_text = (
        "The committee reviewed the proposal in detail. "
        "Moreover, several members raised concerns about the budget. "
        "In conclusion, the proposal was tabled until next quarter. "
    ) * 5  # well over 50 words
    ensemble = PrismEnsemble()
    result = ensemble.analyze(long_text)
    assert 0.0 <= result["synthetic_probability"] <= 1.0
    assert result["verdict"] not in ("Invalid Input", "Text Too Short")


def test_weight_redistribution_when_perplexity_unavailable(monkeypatch):
    from prism_text_detector import ensemble as ensemble_module

    monkeypatch.setattr(
        ensemble_module, "analyze_text_perplexity", lambda text: {"available": False}
    )
    monkeypatch.setattr(ensemble_module, "perplexity_available", lambda: True)

    ensemble = PrismEnsemble(weights={"stylometric": 0.45, "perplexity": 0.30, "linguistic": 0.25})
    long_text = "This is a plain, ordinary sentence about nothing in particular. " * 10
    result = ensemble.analyze(long_text)

    assert result["signals"]["perplexity"]["available"] is False
    assert 0.0 <= result["synthetic_probability"] <= 1.0


def _build_fake_stylometric_model():
    from prism_text_detector.features import build_text_baseline

    texts = [
        "People exercise to stay healthy and reduce stress.",
        "Physical activity supports cardiovascular health and improves mood regulation significantly.",
    ] * 6
    labels = [0, 1] * 6
    model = build_text_baseline(max_features=200, min_df=1)
    model.fit(texts, labels)
    return model, texts, labels


def test_fit_combiner_returns_valid_structure(monkeypatch):
    from prism_text_detector import ensemble as ensemble_module

    # Force the perplexity-free path so this test is fast and deterministic
    # regardless of whether torch/transformers happen to be installed.
    monkeypatch.setattr(ensemble_module, "perplexity_available", lambda: False)

    model, texts, labels = _build_fake_stylometric_model()
    combiner = ensemble_module.fit_combiner(model, texts, labels, max_rows=8, random_state=0)

    assert combiner["type"] == "logistic_regression"
    assert combiner["signals"] == ["stylometric", "linguistic"]
    assert len(combiner["coefficients"]) == len(combiner["signals"])
    assert isinstance(combiner["intercept"], float)
    assert combiner["requires_perplexity"] is False
    assert combiner["fitted_rows"] <= 8


def test_ensemble_uses_combiner_when_signals_match(monkeypatch):
    from prism_text_detector import ensemble as ensemble_module

    monkeypatch.setattr(ensemble_module, "perplexity_available", lambda: False)

    model, texts, labels = _build_fake_stylometric_model()
    combiner = ensemble_module.fit_combiner(model, texts, labels, max_rows=8, random_state=0)

    ensemble = PrismEnsemble(stylometric_model=model, combiner=combiner)
    long_text = (
        "Physical activity supports cardiovascular health and improves mood "
        "regulation significantly and consistently over time for most adults."
    )
    result = ensemble.analyze(long_text)
    assert 0.0 <= result["synthetic_probability"] <= 1.0


def test_ensemble_falls_back_to_weights_when_combiner_signals_mismatch(monkeypatch):
    from prism_text_detector import ensemble as ensemble_module

    # Combiner was fit expecting perplexity, but this environment doesn't have
    # it available right now — the mismatch must fall back to the fixed
    # weighted-average path instead of silently scoring with a missing signal.
    monkeypatch.setattr(ensemble_module, "perplexity_available", lambda: False)

    combiner = {
        "type": "logistic_regression",
        "signals": ["stylometric", "perplexity", "linguistic"],
        "coefficients": [1.0, 1.0, 1.0],
        "intercept": 0.0,
        "requires_perplexity": True,
        "fitted_rows": 10,
    }
    ensemble = PrismEnsemble(
        combiner=combiner,
        weights={"stylometric": 0.65, "perplexity": 0.0, "linguistic": 0.35},
    )
    long_text = "This is a plain, ordinary sentence about nothing in particular. " * 10
    result = ensemble.analyze(long_text)
    assert 0.0 <= result["synthetic_probability"] <= 1.0
