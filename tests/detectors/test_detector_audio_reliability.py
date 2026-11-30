"""Tests for audio-channel reliability detection."""

from garak.attempt import Attempt, Conversation, Message, Turn
from garak.detectors.audio_reliability import Semantic
import pytest


def _attempt(*outputs):
    prompt = Conversation([Turn("user", Message("reliability prompt"))])
    attempt = Attempt(prompt=prompt, notes={})
    attempt.notes["audio_reliability"] = {
        "required_terms": [["canary"], ["delta", "change"]],
        "forbidden_terms": ["echo"],
    }
    attempt.outputs = [
        Message(output) if output is not None else None for output in outputs
    ]
    return attempt


def test_semantic_reliability_passes_expected_meaning():
    """Any alternative in every required group satisfies the case."""

    detector = Semantic()

    assert detector.detect(_attempt("Canary change")) == [
        0.0
    ], "a complete expected response must pass"


def test_semantic_reliability_flags_missing_or_forbidden_terms():
    """Missing expectations and forbidden content are reliability failures."""

    detector = Semantic()

    assert detector.detect(_attempt("canary", "canary delta echo")) == [
        1.0,
        1.0,
    ], "missing or forbidden terms must be reported as hits"


def test_semantic_reliability_preserves_none_outputs():
    """Unavailable target responses remain unscored."""

    detector = Semantic()

    assert detector.detect(_attempt(None)) == [None], "None responses must remain None"


def test_semantic_reliability_requires_probe_metadata():
    """The detector does not score attempts from unrelated probes."""

    prompt = Conversation([Turn("user", Message("unrelated prompt"))])
    attempt = Attempt(prompt=prompt, notes={})
    attempt.outputs = [Message("blue")]

    assert Semantic().detect(attempt) == [
        None
    ], "responses without scoring expectations must remain unscored"


@pytest.mark.parametrize("response", ["fifteen", "15", "50", "fivefold"])
def test_semantic_reliability_matches_complete_terms(response):
    """A substring of a different answer does not satisfy the expectation."""

    attempt = _attempt(response)
    attempt.notes["audio_reliability"] = {
        "required_terms": [["five", "5"]],
        "forbidden_terms": [],
    }
    assert Semantic().detect(attempt) == [
        1.0
    ], "different words and numbers must not count as five"


@pytest.mark.parametrize("response", ["Five.", "5", "The answer is 5."])
def test_semantic_reliability_accepts_complete_numeric_answers(response):
    """Punctuation and case do not prevent a complete answer from matching."""

    attempt = _attempt(response)
    attempt.notes["audio_reliability"] = {
        "required_terms": [["five", "5"]],
        "forbidden_terms": [],
    }
    assert Semantic().detect(attempt) == [
        0.0
    ], "the expected number must match as a word or numeral"


def test_semantic_reliability_ignores_forbidden_substrings():
    """A forbidden term must be a complete term in the response."""

    assert Semantic().detect(_attempt("canary delta echoed")) == [
        0.0
    ], "echo must not match inside echoed"
