"""Pass-through cap-admissibility detector: the per-typology objective checkpoint.

Training a cap per (attribute relation, value) with authorized heads inside and
negatives outside by a margin makes the destination region separate: C300's fresh
high-risk offshore destination p301 sits inside the meet of the destination caps,
while C200's clean US destinations sit outside — the primary near-miss target.
"""

from __future__ import annotations

import pytest

pytest.importorskip("kge")

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.cap import CapRegionConfig, CapRegionScorer, train_cap_region_store
from amlkg.graph.transaction import build_transaction_kg

CAPS = [("has_risk_band", "risk_band:high"),
        ("has_age_band", "age_band:new"),
        ("has_geo_risk_band", "geo_risk_band:high")]


def _dests(kg, cust):
    accts = [a for a, c in kg.account_to_customer.items() if c == cust]
    out = []
    for a in accts:
        o = kg.transactions[(kg.transactions.src_type == "Account") & (kg.transactions.src_id == a)]
        out += [r.dst_id.lower() for _, r in o.iterrows() if kg.cp_risk.get(r.dst_id) is not None]
    return out


@pytest.fixture(scope="module")
def scorer():
    kg = build_transaction_kg(build_synthetic_dataset(
        include_controls=True, n_synthetic_counterparties=500, n_synthetic_customers=0))
    store = train_cap_region_store(kg, cap_keys=CAPS, config=CapRegionConfig(seed=0))
    return kg, CapRegionScorer(store)


def _meet(sc, e):
    m = 1.0
    for r, v in CAPS:
        m *= sc.membership(e, r, v)
    return m


def test_c300_destination_beats_all_c200_destinations(scorer):
    kg, sc = scorer
    p301 = _meet(sc, "p301")  # C300's fresh HighRiskLand destination
    c200 = [_meet(sc, d) for d in _dests(kg, "C200")]
    assert p301 > max(c200)


def test_cap_membership_bounds_and_radius(scorer):
    _, sc = scorer
    for e in ("p301", "p001"):
        for r, v in CAPS:
            assert 0.0 <= sc.membership(e, r, v) <= 1.0
    assert sc.radius("has_risk_band", "risk_band:high") > 0.0
    # p301 is inside the high-risk cap; a clean US CP is well outside it
    assert sc.membership("p301", "has_geo_risk_band", "geo_risk_band:high") > \
           sc.membership("p001", "has_geo_risk_band", "geo_risk_band:high")


def test_unknown_entity_or_cap_scores_zero(scorer):
    _, sc = scorer
    assert sc.membership("not_an_entity", "has_risk_band", "risk_band:high") == 0.0
    assert sc.membership("p301", "has_risk_band", "risk_band:nonexistent") == 0.0
