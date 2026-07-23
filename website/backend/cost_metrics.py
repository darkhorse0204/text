"""Real, measured cost/resource metrics for the text detection pipeline.

Every number here is either measured live on this process (timing, memory,
model file size) or explicitly labeled as an order-of-magnitude estimate.
Nothing is fabricated to look more or less impressive than the pipeline
actually is — this feeds a dashboard Samsung mentors use to evaluate
progress, so honesty matters more than polish here.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

# Long enough to clear the 50-word "too short" floor in explainability.py,
# short enough to keep the cost dashboard responsive.
BENCHMARK_TEXT = (
    "The committee reviewed the quarterly proposal in considerable detail. "
    "Moreover, several stakeholders raised concerns about the allocated budget "
    "and its long-term sustainability. Ultimately, the proposal was tabled "
    "until additional data could be gathered and presented at the next meeting."
) * 2

# Rough single-core CPU package power draw for a typical laptop/workstation
# doing this kind of inference. Used only to turn a latency measurement into
# an order-of-magnitude energy figure — it is an assumption, not a sensor
# reading, and is labeled as such everywhere it's surfaced.
_ASSUMED_CPU_WATTS = 15.0


def measure_signal_latencies(ensemble: Any) -> dict[str, Any]:
    """Time each of the three ensemble signals independently, in milliseconds."""
    from prism_text_detector.linguistic_patterns import analyze_patterns

    timings: dict[str, Any] = {}

    if ensemble.stylometric_model is not None:
        start = time.perf_counter()
        ensemble.stylometric_model.predict_proba([BENCHMARK_TEXT])
        timings["stylometric_ms"] = (time.perf_counter() - start) * 1000
    else:
        timings["stylometric_ms"] = 0.0

    start = time.perf_counter()
    analyze_patterns(BENCHMARK_TEXT)
    timings["linguistic_ms"] = (time.perf_counter() - start) * 1000

    perplexity_ms = 0.0
    perplexity_ran = False
    try:
        from prism_text_detector.perplexity import analyze_text_perplexity, is_available

        if is_available():
            start = time.perf_counter()
            analyze_text_perplexity(BENCHMARK_TEXT)
            perplexity_ms = (time.perf_counter() - start) * 1000
            perplexity_ran = True
    except ImportError:
        pass
    timings["perplexity_ms"] = perplexity_ms
    timings["perplexity_available"] = perplexity_ran

    return timings


def model_artifact_size(model_dir: Path) -> dict[str, float]:
    """Real on-disk size of the trained model artifact."""
    model_path = model_dir / "model.pkl"
    if not model_path.exists():
        return {"size_bytes": 0, "size_mb": 0.0}
    size_bytes = model_path.stat().st_size
    return {"size_bytes": size_bytes, "size_mb": round(size_bytes / (1024 * 1024), 3)}


def process_memory_mb() -> float | None:
    """Real resident memory of this server process, or None if psutil is absent."""
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except ImportError:
        return None


def estimate_energy_joules(latency_ms: float) -> float:
    """Order-of-magnitude estimate only: CPU-seconds x an assumed TDP."""
    return round((latency_ms / 1000.0) * _ASSUMED_CPU_WATTS, 4)


def build_cost_report(ensemble: Any, model_dir: Path, mode: str) -> dict[str, Any]:
    """Assemble the full cost/resource report served by /api/cost."""
    timings = measure_signal_latencies(ensemble)

    cheap_path_ms = timings["stylometric_ms"] + timings["linguistic_ms"]
    full_path_ms = cheap_path_ms + timings["perplexity_ms"]

    return {
        "model": {
            **model_artifact_size(model_dir),
            "feature_dimensionality": ensemble.model_info.get("features_count", 0),
            "classifier": mode,
        },
        "compute": {
            "cpu_only": True,
            "gpu_used": False,
            "gpu_note": (
                "Not required. This pipeline runs entirely on CPU by design, "
                "in line with the project's cost-aware objective."
            ),
            "process_memory_mb": process_memory_mb(),
        },
        "latency_ms": {
            "stylometric_signal": round(timings["stylometric_ms"], 3),
            "linguistic_signal": round(timings["linguistic_ms"], 3),
            "perplexity_signal": round(timings["perplexity_ms"], 3),
            "perplexity_available": timings["perplexity_available"],
            "cheap_path_total": round(cheap_path_ms, 3),
            "full_ensemble_total": round(full_path_ms, 3),
        },
        "throughput_estimate_per_second": {
            "cheap_path": round(1000.0 / cheap_path_ms, 1) if cheap_path_ms > 0 else None,
            "full_ensemble": round(1000.0 / full_path_ms, 1) if full_path_ms > 0 else None,
        },
        "energy_estimate_joules_per_request": {
            "method": (
                f"order-of-magnitude estimate: CPU-seconds x an assumed "
                f"{_ASSUMED_CPU_WATTS:g}W single-core TDP - not a hardware measurement"
            ),
            "cheap_path": estimate_energy_joules(cheap_path_ms),
            "full_ensemble": estimate_energy_joules(full_path_ms),
        },
        "design_rationale": (
            "The stylometric and linguistic signals run in single-digit "
            "milliseconds with no GPU and form the 'cheap path'. The "
            "perplexity signal (a local DistilGPT-2 forward pass) is the "
            "most expensive component and the one best suited to being made "
            "optional or routed selectively in a future cost-aware router, "
            "rather than always running on every request."
        ),
    }
