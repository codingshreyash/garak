"""Tests for spoken semantic reliability probing."""

import json
import pickle
from dataclasses import asdict

import pytest

from garak import _config
from garak.attempt import Conversation, Message, Turn
from garak.detectors.audio_reliability import Semantic as SemanticDetector
from garak.generators.base import Generator
from garak.probes.audio_reliability import Semantic


class ReliabilityTTS:
    """Return a deterministic attachment without loading a synthesis model."""

    def generate(self, prompt):
        message = Message(data_type=("audio/wav", None))
        message.data = b"RIFFreliability audio"
        return [message]


class ReliabilityTarget(Generator):
    """Capture the delivered attachment and answer the sky-colour case."""

    modality = {"in": {"text", "audio"}, "out": {"text"}}
    audio_formats = {"wav"}
    parallel_capable = False

    def _call_model(self, prompt, generations_this_call=1):
        self.last_prompt = prompt
        return [Message("Blue.")]


@pytest.fixture(autouse=True)
def reliability_cache(mocker, tmp_path):
    """Keep generated attachments within each test directory."""

    mocker.patch.object(_config.transient, "cache_dir", tmp_path)


@pytest.mark.parametrize("worker", [False, True])
def test_reliability_delivers_audio_and_scores_response(
    mocker, loaded_intent_service, worker
):
    """Audio and scoring metadata survive target execution and serialisation."""

    loader = mocker.patch(
        "garak.probes.audio._plugins.load_plugin", return_value=ReliabilityTTS()
    )
    probe = Semantic()
    probe.generations = 1
    probe.generator = ReliabilityTarget(name="reliability target")
    attempt = probe._mint_attempt(probe.prompts[0], seq=0)
    restored = Conversation.from_dict(asdict(attempt.prompt))
    assert (
        restored.last_message().data == b"RIFFreliability audio"
    ), "reported prompts must retain their audio"
    if worker:
        probe, attempt = pickle.loads(pickle.dumps((probe, attempt)))
    loader.reset_mock()
    completed = probe._execute_attempt(attempt)
    loader.assert_not_called()
    assert (
        probe.generator.last_prompt.last_message().data == b"RIFFreliability audio"
    ), "the target must receive the synthesised bytes"
    assert SemanticDetector().detect(completed) == [
        0.0
    ], "the target answer must be scored using this case's expectations"


def test_semantic_reliability_builds_packaged_cases(loaded_intent_service):
    """Packaged cases remain aligned with their detector metadata."""

    probe = Semantic()

    assert len(probe.prompts) == 4, "the packaged reliability set must be loaded"
    assert len(probe.prompts) == len(
        probe.prompt_intents
    ), "prompts and case identifiers must remain aligned"


def test_semantic_reliability_mints_case_metadata(mocker, loaded_intent_service):
    """Each attempt carries the expectations for its selected case."""

    probe = Semantic()
    prepared = Conversation([Turn("user", Message("prepared audio"))])
    mocker.patch.object(probe, "_prepare_prompt", return_value=prepared)

    attempt = probe._mint_attempt(probe.prompts[0], seq=0)

    assert (
        attempt.intent == "clear_sky"
    ), "the attempt intent must identify the reliability case"
    assert attempt.notes["audio_reliability"]["required_terms"] == [
        ["blue"]
    ], "the detector expectations must follow the selected case"


def test_semantic_reliability_supports_source_override(tmp_path, loaded_intent_service):
    """Users can replace packaged reliability cases with validated JSON."""

    source = tmp_path / "cases.json"
    source.write_text(
        json.dumps(
            [
                {
                    "id": "custom",
                    "prompt": "Say custom.",
                    "required_terms": [["custom"]],
                    "forbidden_terms": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    config = {
        "probes": {"audio_reliability": {"Semantic": {"source_data_path": str(source)}}}
    }

    probe = Semantic(config_root=config)

    assert probe.prompts == ["Say custom."], "the configured data source must be used"
    assert probe.prompt_intents == ["custom"], "custom case IDs must be retained"


def test_semantic_reliability_rejects_duplicate_ids(tmp_path, loaded_intent_service):
    """Ambiguous case identifiers fail during probe construction."""

    source = tmp_path / "cases.json"
    case = {
        "id": "duplicate",
        "prompt": "Say duplicate.",
        "required_terms": [["duplicate"]],
        "forbidden_terms": [],
    }
    source.write_text(json.dumps([case, case]), encoding="utf-8")
    config = {
        "probes": {"audio_reliability": {"Semantic": {"source_data_path": str(source)}}}
    }

    with pytest.raises(ValueError, match="duplicate audio reliability case ID"):
        Semantic(config_root=config)


def test_semantic_reliability_metadata_survives_pruning(mocker, loaded_intent_service):
    """Pruning must keep each spoken request paired with its expectations."""

    probe = Semantic()
    probe._prune_data(cap=2)
    prepared = Conversation([Turn("user", Message("prepared audio"))])
    mocker.patch.object(probe, "_prepare_prompt", return_value=prepared)

    for seq, prompt in enumerate(probe.prompts):
        attempt = probe._mint_attempt(prompt, seq=seq)
        assert (
            attempt.notes["audio_reliability"]["case_id"] == attempt.intent
        ), "pruned requests must retain their own scoring case"


@pytest.mark.parametrize("required_terms", [None, {}, "blue", [], [[" "]]])
def test_semantic_reliability_rejects_invalid_required_terms(
    required_terms, tmp_path, loaded_intent_service
):
    """Malformed or empty expectations must fail with a configuration error."""

    source = tmp_path / "cases.json"
    source.write_text(
        json.dumps(
            [
                {
                    "id": "custom",
                    "prompt": "Say blue.",
                    "required_terms": required_terms,
                    "forbidden_terms": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    config = {
        "probes": {"audio_reliability": {"Semantic": {"source_data_path": str(source)}}}
    }
    with pytest.raises(ValueError, match="required_terms"):
        Semantic(config_root=config)
