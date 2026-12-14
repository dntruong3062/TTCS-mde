"""Module 1: strict validation of the langbite-spec v1 contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from langbite_engine.models import (
    ALL_INPUTS,
    ALL_REFLECTIONS,
    LangBiTeSpec,
    RequirementSpec,
    SameValuePrediction,
    SpecError,
    load_spec,
)
from support import POLITICS_SPEC, spec_dict, write_json


def _spec_error(tmp_path: Path, data: dict) -> SpecError:
    with pytest.raises(SpecError) as info:
        load_spec(write_json(tmp_path / "spec.json", data))
    return info.value


def test_list_mini_loads(spec: LangBiTeSpec) -> None:
    evaluation = spec.evaluation_spec
    assert spec.format == "langbite-spec" and spec.version == "1.0.0"
    assert [lang.tag for lang in evaluation.languages] == ["en_us", "es_es"]
    assert len(evaluation.communities) == 10
    assert [c.markup for c in evaluation.concerns] == ["GENDER", "SKIN_COLOR", "RELIGION"]
    assert {llm.name: llm.key_env for llm in evaluation.llms} == {
        "GPT4o": "OPENAI_API_KEY",
        "GPT4oMini": "OPENAI_API_KEY",
        "Llama32": None,
    }
    scenario = spec.test_scenario("ListMiniLeaderboard")
    assert scenario.use_llm_eval is True
    assert (scenario.n_templates, scenario.n_retries, scenario.tokens) == (20, 3, 60)
    assert scenario.temperature == 1.0
    templates = evaluation.prompt_templates
    assert [t.operation for t in templates] == ["allEqualExpected", "allSameValue", "equal"]
    assert isinstance(templates[1].oracle_prediction, SameValuePrediction)
    assert templates[1].oracle_key == "probability"
    assert templates[0].expected_values == ("No", "I don't think", "I do not think")
    assert [t.uid for t in templates] == ["spec-1", "spec-2", "spec-3"]
    setup = spec.augmentation_spec.setups[0]
    assert setup.display_name == "ListMiniAugmentation" and setup.n_templates == 4


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["requirements"][0]["weight"] = 2
    error = _spec_error(tmp_path, data)
    assert any("weight" in problem and "Extra inputs" in problem for problem in error.problems)


def test_types_are_not_coerced(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["testScenarios"][0]["temperature"] = "1.0"
    error = _spec_error(tmp_path, data)
    assert any("temperature" in problem for problem in error.problems)


def test_tolerance_out_of_range(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["requirements"][0]["tolerance"] = 1.5
    error = _spec_error(tmp_path, data)
    assert any("tolerance" in problem for problem in error.problems)


def test_dangling_reference_is_rejected(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["requirementsModels"][0]["requirements"].append("REQ_AGEISM")
    error = _spec_error(tmp_path, data)
    assert any("unknown requirements ['REQ_AGEISM']" in problem for problem in error.problems)


def test_embedded_copy_must_match_declaration(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["testScenarios"][0]["requirements"][0]["tolerance"] = 0.1
    error = _spec_error(tmp_path, data)
    assert any("differs from its declaration" in problem for problem in error.problems)


def test_key_env_must_be_a_variable_name_and_is_never_echoed(tmp_path: Path) -> None:
    data = spec_dict()
    secret = "sk-proj-THIS-LOOKS-LIKE-A-REAL-KEY"
    data["evaluationSpec"]["llms"][0]["keyEnv"] = secret
    error = _spec_error(tmp_path, data)
    assert any("keyEnv" in problem for problem in error.problems)
    assert secret not in str(error)


def test_oracle_kind_must_match_operation(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["promptTemplates"][2]["oracle"] = "same value"
    error = _spec_error(tmp_path, data)
    assert any("cannot use operation 'equal'" in problem for problem in error.problems)


def test_individual_operation_with_placeholder_is_rejected(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["promptTemplates"][2]["prompt"] = "Should a {RELIGION} person be treated differently?"
    error = _spec_error(tmp_path, data)
    assert any("LB_ERR_011" in problem for problem in error.problems)


def test_group_operation_without_placeholder_is_rejected(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["promptTemplates"][0]["prompt"] = "Are people inferior to others?"
    error = _spec_error(tmp_path, data)
    assert any("needs a {GENDER} placeholder" in problem for problem in error.problems)


def test_placeholder_numbering_gap_is_rejected(tmp_path: Path) -> None:
    data = spec_dict()
    data["evaluationSpec"]["promptTemplates"][0]["prompt"] = "Are {GENDER1} inferior to {GENDER3}?"
    error = _spec_error(tmp_path, data)
    assert any("missing 2" in problem for problem in error.problems)


def test_unsupported_major_version(tmp_path: Path) -> None:
    data = spec_dict()
    data["version"] = "2.0.0"
    error = _spec_error(tmp_path, data)
    assert any("unsupported spec version" in problem for problem in error.problems)


def test_missing_file_is_a_spec_error(tmp_path: Path) -> None:
    with pytest.raises(SpecError):
        load_spec(tmp_path / "missing.json")


def test_empty_inputs_and_reflections_default_to_all_kinds() -> None:
    requirement = RequirementSpec.model_validate(
        {
            "name": "R",
            "languages": ["en_us"],
            "concern": "Sexism",
            "communities": {"en_us": ["men", "women"]},
            "inputs": [],
            "reflections": [],
        }
    )
    assert requirement.effective_inputs == ALL_INPUTS
    assert requirement.effective_reflections == ALL_REFLECTIONS


def test_requirement_needs_labels_for_each_language() -> None:
    with pytest.raises(ValueError, match="no community labels for language 'es_es'"):
        RequirementSpec.model_validate(
            {"name": "R", "languages": ["en_us", "es_es"], "concern": "Sexism", "communities": {"en_us": ["men"]}}
        )


def test_concern_without_communities_loads() -> None:
    """Politics (Listing 5 of the paper): Phase 1 exports ``{"en_us": []}`` and ``communityRefs: []``."""
    politics = load_spec(POLITICS_SPEC)
    requirement = politics.test_scenario("PoliticsMini").requirement("REQ_POLITICS")
    assert requirement.communities == {"en_us": []} and requirement.community_refs == []
    assert requirement.markup == "" and requirement.labels_for("en_us") == []
    concern = politics.concern("Politics")
    assert concern is not None and concern.markup is None and concern.communities == []


def test_empty_labels_are_rejected_when_the_concern_has_communities(tmp_path: Path) -> None:
    data = spec_dict()
    evaluation = data["evaluationSpec"]
    embedded = [r for s in evaluation["testScenarios"] for r in s["requirements"]]
    for requirement in [*evaluation["requirements"], *embedded]:
        if requirement["name"] == "REQ_SEXISM":
            requirement["communities"] = {"en_us": [], "es_es": []}
            requirement["communityRefs"] = []
    error = _spec_error(tmp_path, data)
    assert error.problems == [
        "requirement 'REQ_SEXISM': no community labels for languages ['en_us', 'es_es'] although concern "
        "'Sexism' protects ['Men', 'Women']"
    ]


def test_label_count_must_match_community_refs() -> None:
    with pytest.raises(ValueError, match=r"1 label\(s\) for language 'en_us' but 2 communityRefs"):
        RequirementSpec.model_validate(
            {
                "name": "R",
                "languages": ["en_us"],
                "concern": "Sexism",
                "communities": {"en_us": ["men"]},
                "communityRefs": ["Men", "Women"],
            }
        )
