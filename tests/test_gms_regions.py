"""M1 checkpoint: role membership as a cap-admissibility region.

Role membership is the meet of the caps of a role's attribute conditions, each a
learned ball of learned radius trained pos-inside / neg-outside (the per-typology
region detector). These tests check that the pass-through destination region
sharply ranks fresh, high-risk, foreign counterparties above clean domestic ones,
that membership and admissibility are probabilities, and the neutral/unknown
cases. They run on the enlarged benchmark corpus.
"""

from __future__ import annotations

import pytest

pytest.importorskip("kge")

from amlkg.binding.engine import build_benchmark_dataset, build_substrate
from amlkg.binding.patterns import pass_through_pattern
from amlkg.graph.transaction import build_transaction_kg
from amlkg.gms.triples import build_triples


def _auc(pos: list[float], neg: list[float]) -> float:
    wins = sum(1 for a in pos for b in neg if a > b)
    ties = sum(1 for a in pos for b in neg if a == b)
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


@pytest.fixture(scope="module")
def substrate():
    kg = build_transaction_kg(build_benchmark_dataset())
    return build_substrate(kg, seed=0, dim=32, epochs=50)


@pytest.fixture(scope="module")
def clean_us(substrate):
    triples = build_triples(substrate.kg)
    risk = {h: t.split(":", 1)[1] for h, r, t in triples if r == "has_risk_band"}
    age = {h: t.split(":", 1)[1] for h, r, t in triples if r == "has_age_band"}
    geo = {h: t.split(":", 1)[1] for h, r, t in triples if r == "has_geo_risk_band"}
    return [e for e in risk if risk[e] == "low" and age.get(e) == "established" and geo.get(e) == "low"]


def test_destination_cap_ranks_high_risk_offshore(substrate, clean_us):
    regions = substrate.regions
    role = pass_through_pattern().role_index()["destination"]
    positives = regions.entities_with_attributes(role)  # in all three caps
    assert "p301" in positives  # the C300 destination
    pos = [regions.membership(role, e) for e in positives]
    neg = [regions.membership(role, e) for e in clean_us]
    assert sum(pos) / len(pos) > sum(neg) / len(neg)
    assert _auc(pos, neg) >= 0.9  # the trained cap separates sharply


def test_membership_is_a_probability(substrate):
    role = pass_through_pattern().role_index()["destination"]
    for e in ("p301", "p001", "p002"):
        m = substrate.regions.membership(role, e)
        assert 0.0 <= m <= 1.0
    assert substrate.regions.membership(role, "p301") > substrate.regions.membership(role, "p001")


def test_admissibility_is_a_probability(substrate):
    role = pass_through_pattern().role_index()["destination"]
    a = substrate.regions.admissibility(role)
    assert 0.0 < a <= 1.0


def test_profileless_role_is_neutral(substrate):
    role = pass_through_pattern().role_index()["hub_account"]
    assert role.attributes == ()
    assert substrate.regions.membership(role, "a300") == 1.0
    assert substrate.regions.admissibility(role) == 1.0


def test_unknown_entity_scores_zero(substrate):
    role = pass_through_pattern().role_index()["destination"]
    assert substrate.regions.membership(role, "not_an_entity") == 0.0
