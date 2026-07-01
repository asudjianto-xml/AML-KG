"""ER-consistency cluster detector: the shell-cluster objective checkpoint.

Training the shares_* rotors with a link + symmetry objective makes co-referent
entities co-locate, so a genuine shell cluster's members occupy a tight round
while an accidental group spreads out. The designed shell cluster c002-c005 is
tighter and scores higher than random same-size groups.
"""

from __future__ import annotations

import itertools
import random

import pytest

pytest.importorskip("kge")

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.cluster import ERClusterConfig, ERClusterScorer, train_er_cluster_store
from amlkg.graph.transaction import build_transaction_kg

SHELL = ["c002", "c003", "c004", "c005"]


@pytest.fixture(scope="module")
def scorer():
    kg = build_transaction_kg(build_synthetic_dataset(include_controls=True))
    return ERClusterScorer(train_er_cluster_store(kg, config=ERClusterConfig(seed=0)))


def test_shell_cluster_recovered_as_a_component(scorer):
    comps = scorer.components(min_size=3)
    assert any(set(SHELL) <= set(c) for c in comps)
    assert set(scorer.component_of("c002")) == set(SHELL)


def test_shell_cluster_is_tighter_than_random_groups(scorer):
    others = [e for e in scorer.factory.ent2id
              if e.startswith(("c", "p")) and e not in SHELL]
    random.seed(0)
    groups = [random.sample(others, 4) for _ in range(20)]
    rand_tight = [scorer.tightness(g) for g in groups]
    rand_tight = [x for x in rand_tight if x == x]
    assert scorer.tightness(SHELL) < min(rand_tight)          # tightest
    assert scorer.membership(SHELL) > max(scorer.membership(g) for g in groups)


def test_membership_is_a_probability(scorer):
    assert 0.0 < scorer.membership(SHELL) <= 1.0
    # a lone entity has no component geometry
    assert scorer.membership(["c002"]) == 0.0
