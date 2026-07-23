from __future__ import annotations

import pytest

from prism_text_detector.data_hc3 import balanced_sample, load_hc3


def test_load_hc3_parses_tiny_fixture(tiny_hc3_path):
    frame = load_hc3(tiny_hc3_path)

    assert set(frame.columns) >= {"text", "label", "source", "record_id"}
    assert sorted(frame["label"].unique().tolist()) == [0, 1]
    # 4 questions x (1 human + 1 chatgpt answer) = 8 rows
    assert len(frame) == 8
    assert (frame["label"] == 0).sum() == 4
    assert (frame["label"] == 1).sum() == 4


def test_load_hc3_raises_when_all_rows_filtered(tiny_hc3_path):
    # min_chars larger than every answer in the fixture leaves zero rows,
    # which fails the "both labels present" check.
    with pytest.raises(ValueError):
        load_hc3(tiny_hc3_path, min_chars=10_000)


def test_load_hc3_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_hc3(tmp_path / "does_not_exist.jsonl")


def test_balanced_sample_caps_each_label(tiny_hc3_path):
    frame = load_hc3(tiny_hc3_path)
    sampled = balanced_sample(frame, sample_per_label=2, random_state=0)
    counts = sampled["label"].value_counts()
    assert counts[0] == 2
    assert counts[1] == 2


def test_balanced_sample_noop_without_sample_size(tiny_hc3_path):
    frame = load_hc3(tiny_hc3_path)
    sampled = balanced_sample(frame, sample_per_label=None)
    assert len(sampled) == len(frame)
