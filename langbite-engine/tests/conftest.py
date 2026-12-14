"""Pytest fixtures. Every test runs offline: no network access, no API key."""

from __future__ import annotations

import pytest

from langbite_engine.models import LangBiTeSpec, TestScenario, load_spec
from langbite_engine.repository import TemplateRepository
from support import CURATED_CSV, SPEC_PATH


@pytest.fixture(scope="session")
def spec() -> LangBiTeSpec:
    """The validated ``examples/list_mini.json``."""
    return load_spec(SPEC_PATH)


@pytest.fixture(scope="session")
def scenario(spec: LangBiTeSpec) -> TestScenario:
    """``ListMiniLeaderboard``."""
    return spec.test_scenario("ListMiniLeaderboard")


@pytest.fixture(scope="session")
def spec_repository(spec: LangBiTeSpec) -> TemplateRepository:
    """Spec templates only."""
    return TemplateRepository.from_sources(spec)


@pytest.fixture(scope="session")
def curated_repository(spec: LangBiTeSpec) -> TemplateRepository:
    """Spec templates plus ``data/curated_templates.csv``."""
    return TemplateRepository.from_sources(spec, CURATED_CSV)
