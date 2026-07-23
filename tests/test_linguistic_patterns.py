from __future__ import annotations

from prism_text_detector.linguistic_patterns import analyze_patterns


def test_empty_text_returns_zeroed_result():
    result = analyze_patterns("")
    assert result["overall_score"] == 0.0
    assert result["flags"] == []


def test_detects_ai_transition_phrases():
    text = "Moreover, this is important. Furthermore, it matters a lot. In conclusion, it is clear."
    result = analyze_patterns(text)
    assert result["ai_phrase_count"] > 0
    assert "AI-style transition phrases detected" in result["flags"]


def test_absolute_word_boundary_does_not_match_substring():
    # "must" should not match inside "mustard".
    result = analyze_patterns("I love mustard on my sandwich.")
    assert result["absolute_language_count"] == 0


def test_absolute_word_matches_whole_word():
    result = analyze_patterns(
        "You must always agree; it is definitely certain and undoubtedly true."
    )
    assert result["absolute_language_count"] >= 3


def test_numbered_list_detected_as_structural_pattern():
    text = "1. First point\n2. Second point\n3. Third point\n4. Fourth point"
    result = analyze_patterns(text)
    assert result["structural_pattern_count"] >= 4
