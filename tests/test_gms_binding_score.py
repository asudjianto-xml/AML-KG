"""M3 checkpoint: the decomposed geometric binding score (methodology-true).

The score of a binding is the soft-AND (product) of role membership (the meet of
operator-projection rounds), edge plausibility (observed anchor edges are
evidence = 1; soft/predicted edges are graded), and algebraic consistency
(operator residuals). These tests pin the decomposition invariants and the honest
facts on the benchmark corpus at seed 0: C300 gets a nonzero score above the pure
negative control, the seeded suspicious customers alert above it, and the designed
C006 cycle is the top circular-flow alert with its composition factor. They do not
assert C300 beats the adversarial escrow c200, which it does not do robustly.
"""

from __future__ import annotations

import pytest

pytest.importorskip("kge")

from amlkg.binding.binder import Binder
from amlkg.binding.patterns import circular_flow_pattern, pass_through_pattern
from amlkg.binding.score import BindingScorer
from amlkg.binding.engine import GeometricBindingEngine, build_benchmark_dataset, build_substrate
from amlkg.graph.transaction import build_transaction_kg


@pytest.fixture(scope="module")
def substrate():
    kg = build_transaction_kg(build_benchmark_dataset())
    return build_substrate(kg, seed=0, dim=32, epochs=50)


@pytest.fixture(scope="module")
def scores(substrate):
    return GeometricBindingEngine(substrate).score_all()


@pytest.fixture(scope="module")
def pass_through_scores(scores):
    return scores["TYP_PASS_THROUGH"]


@pytest.fixture(scope="module")
def circular_scores(scores):
    return scores["TYP_CIRCULAR_FLOW"]


# --- C300 recovery (honest) -------------------------------------------------


def test_c300_pass_through_score_is_nonzero(pass_through_scores):
    assert "c300" in pass_through_scores
    assert pass_through_scores["c300"].score > 0.0


def test_c300_outranks_the_negative_control(pass_through_scores):
    # Robust: C300 outranks the pure negative control c106. It does NOT robustly
    # outrank the adversarial escrow c200, so that is not asserted.
    assert pass_through_scores["c300"].score > pass_through_scores["c106"].score


def test_seeded_suspicious_still_alert(pass_through_scores):
    control = pass_through_scores["c106"].score
    for cust in ("c001", "c004", "c008"):
        assert cust in pass_through_scores
        assert pass_through_scores[cust].score > control


# --- circular flow ----------------------------------------------------------


def test_c006_is_top_circular_flow_alert(circular_scores):
    top = max(circular_scores, key=lambda c: circular_scores[c].score)
    assert top == "c006"


def test_circular_flow_uses_composition_factor(circular_scores):
    factors = circular_scores["c006"].algebraic
    assert "chain_composes_to_closure" in factors
    assert 0.0 <= factors["chain_composes_to_closure"] <= 1.0


# --- decomposition invariants ----------------------------------------------


def test_all_factors_in_unit_interval(pass_through_scores, circular_scores):
    for group in (pass_through_scores, circular_scores):
        for bs in group.values():
            for f in bs.factors():
                assert 0.0 <= f <= 1.0
            assert 0.0 <= bs.score <= 1.0


def test_score_is_product_of_factors(pass_through_scores):
    bs = pass_through_scores["c300"]
    prod = 1.0
    for f in bs.factors():
        prod *= f
    assert bs.score == pytest.approx(prod, rel=1e-9)


def test_observed_anchor_edges_are_evidence(pass_through_scores):
    # Pass-through's three edges are all observed anchors -> plausibility 1 (evidence);
    # the score rests on the destination region membership.
    bs = pass_through_scores["c300"]
    assert all(v == 1.0 for v in bs.edge_plausibility.values())
    assert 0.0 < bs.role_membership["destination"] <= 1.0


def test_decomposition_recovers_named_components(pass_through_scores):
    bs = pass_through_scores["c300"]
    assert set(bs.role_membership) == {"originator", "hub_account", "source", "destination"}
    assert any("sent_to" in k for k in bs.edge_plausibility)
    assert bs.binding.roles["destination"] == "p301"


# --- rotor requirement ------------------------------------------------------


def test_rotor_required_for_composition_condition(substrate):
    with pytest.raises(ValueError):
        BindingScorer(
            circular_flow_pattern(), regions=substrate.regions,
            mixture=substrate.mixture, calibration=substrate.edge_calibration,  # no rotor
        )
