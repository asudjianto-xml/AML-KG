"""Shared pytest fixtures."""

import pytest

import amlkg
from amlkg.entity_resolution import build_er_graph


@pytest.fixture(scope="session")
def dataset():
    return amlkg.build_synthetic_dataset()


@pytest.fixture(scope="session")
def kg(dataset):
    return amlkg.build_transaction_kg(dataset)


@pytest.fixture(scope="session")
def er_graph(kg):
    return build_er_graph(kg)


@pytest.fixture(scope="session")
def all_matches(kg):
    return amlkg.run_all_matchers(kg)
