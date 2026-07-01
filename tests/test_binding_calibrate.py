"""M4 checkpoint: binding calibration and the near-miss evaluation.

These tests pin the calibration and evaluation machinery and the honest findings
of the prototype: the binding score gives the ``C300`` near-miss a nonzero graded
value where the Boolean matcher gives none, it outranks the negative control, and
the per-typology calibration produces finite PR-AUC and ECE. They do not assert
that ``C300`` clears the strict alert threshold or beats the adversarial escrow
control, which it does not do robustly at this maturity.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("kge")

from amlkg.binding.calibrate import (
    calibration_metrics,
    collect_labeled_scores,
    fit_binding_calibration,
    near_miss_recovery,
)
from amlkg.binding.engine import GeometricBindingEngine, build_benchmark_dataset, build_substrate
from amlkg.graph.transaction import build_transaction_kg


@pytest.fixture(scope="module")
def scored():
    kg = build_transaction_kg(build_benchmark_dataset())
    substrate = build_substrate(kg, seed=0, dim=32, epochs=50)
    engine = GeometricBindingEngine(substrate)
    return kg, engine.score_all()


# --- labeled sample assembly ------------------------------------------------


def test_labeled_scores_cover_all_customers_and_typologies(scored):
    kg, scores = scored
    labeled = collect_labeled_scores(scores, kg)
    assert {"TYP_PASS_THROUGH", "TYP_CIRCULAR_FLOW"} <= set(labeled.by_typology)
    n_customers = len(kg.customers)
    for rows in labeled.by_typology.values():
        assert len(rows) == n_customers
    # C300 is a labeled pass-through positive; C006 a circular-flow positive.
    pt = dict((c, y) for c, _, y in labeled.by_typology["TYP_PASS_THROUGH"])
    cf = dict((c, y) for c, _, y in labeled.by_typology["TYP_CIRCULAR_FLOW"])
    assert pt["C300"] == 1 and pt["C100"] == 0
    assert cf["C006"] == 1 and cf["C300"] == 0


def test_leave_one_out_drops_c300(scored):
    kg, scores = scored
    labeled = collect_labeled_scores(scores, kg)
    loo = labeled.without("C300")
    assert all(c.upper() != "C300" for c, _, _ in loo.by_typology["TYP_PASS_THROUGH"])


# --- calibration + metrics --------------------------------------------------


def test_calibration_fits_and_metrics_are_finite(scored):
    kg, scores = scored
    labeled = collect_labeled_scores(scores, kg)
    cal = fit_binding_calibration(labeled, method="platt")
    for typology, rows in labeled.by_typology.items():
        for _, s, _ in rows:
            p = cal.probability(typology, s)
            assert 0.0 <= p <= 1.0
    metrics = calibration_metrics(cal, labeled)
    assert math.isfinite(metrics["TYP_PASS_THROUGH"]["pr_auc"])
    assert math.isfinite(metrics["TYP_PASS_THROUGH"]["ece"])
    # the fit ranks better than the positive-rate floor of PR-AUC
    pt = labeled.by_typology["TYP_PASS_THROUGH"]
    base_rate = sum(y for _, _, y in pt) / len(pt)
    assert metrics["TYP_PASS_THROUGH"]["pr_auc"] > base_rate


# --- near-miss: graded recovery from the Boolean zero -----------------------


def test_c300_gets_nonzero_graded_pass_through_score(scored):
    kg, scores = scored
    pt = scores["TYP_PASS_THROUGH"]
    assert "c300" in pt
    assert pt["c300"].score > 0.0  # graded score where the Boolean gate gives none


def test_c300_outranks_the_negative_control(scored):
    kg, scores = scored
    pt = scores["TYP_PASS_THROUGH"]
    # robust: C300 outranks the pure negative control c106. It does not robustly
    # outrank the adversarial escrow c200, which is not asserted.
    assert pt["c300"].score > pt["c106"].score


def test_near_miss_recovery_runs_and_reports(scored):
    kg, scores = scored
    result = near_miss_recovery(scores, kg)
    assert 0.0 <= result.c300_probability <= 1.0
    assert result.threshold == pytest.approx(0.4)  # raise_alert cost ratio 2:3
    assert isinstance(result.c300_recovered, bool)
    assert result.control_false_positives >= 0
