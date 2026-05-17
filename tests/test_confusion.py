"""Confusion-matrix tests on the seeded dataset.

The dataset includes:

    * 15 designed-suspicious customers (C001-C015)
    * 10 control customers, 5 clean and 5 near-miss (C100-C109)
    * 2 false-positive bait customers (C200 Premier Title, C201 Pacific Rim)
    * 1 false-negative bait customer (C300 Slate Holdings) whose pass-through
      pattern intentionally evades the 3-day matcher gate

The expected confusion behavior on this fixture is documented below. These tests
act as regression guards: they fail if the matchers stop catching what they should,
OR if they suddenly stop firing on the documented FP-bait customers (which would
indicate someone tuned the heuristic specifically to make the test pass without
understanding the underlying tradeoff).
"""

from typing import Set, Tuple

import pytest

import amlkg
from amlkg.validation import (
    confusion_dataframe,
    customer_level_confusion,
    per_typology_confusion,
    overall_metrics,
    SUSPICIOUS_GROUND_TRUTH,
)


# Documented imperfections — the matchers behave this way on the seeded fixture by design.
EXPECTED_FALSE_POSITIVES: Set[Tuple[str, str]] = {
    ("TYP_PROF_INTERMEDIARY", "C200"),  # Premier Title escrow shape mirrors prof-intermediary misuse
    ("TYP_TRADE_MISMATCH", "C201"),     # industry-mismatch heuristic flags importer paying trading co.
}

EXPECTED_FALSE_NEGATIVES: Set[Tuple[str, str]] = {
    ("TYP_PASS_THROUGH", "C300"),       # 6-day window evades the 3-day pass-through gate
}


@pytest.fixture(scope="module")
def all_ids(kg):
    return kg.customers.customer_id.tolist()


@pytest.fixture(scope="module")
def confusion(all_matches, all_ids):
    return per_typology_confusion(all_matches, all_ids)


def _fp_pairs(confusion, kg) -> Set[Tuple[str, str]]:
    matched = {(m.typology_id, m.customer_id) for m in kg}  # type: ignore[name-defined]
    raise NotImplementedError  # unused helper retained to keep diff readable


def test_false_positives_match_documented_set(all_matches):
    """The set of FP pairs equals the documented adversarial set — no more, no less."""
    actual_fps: Set[Tuple[str, str]] = set()
    for m in all_matches:
        labeled = SUSPICIOUS_GROUND_TRUTH.get(m.customer_id, set())
        if m.typology_id not in labeled:
            actual_fps.add((m.typology_id, m.customer_id))
    assert actual_fps == EXPECTED_FALSE_POSITIVES, (
        f"FP set drift detected.\n  added  : {actual_fps - EXPECTED_FALSE_POSITIVES}\n"
        f"  removed: {EXPECTED_FALSE_POSITIVES - actual_fps}"
    )


def test_false_negatives_match_documented_set(all_matches, all_ids):
    """The set of FN pairs equals the documented adversarial set — no more, no less."""
    matched = {(m.typology_id, m.customer_id) for m in all_matches}
    actual_fns: Set[Tuple[str, str]] = set()
    for cust_id in all_ids:
        for tid in SUSPICIOUS_GROUND_TRUTH.get(cust_id, set()):
            if (tid, cust_id) not in matched:
                actual_fns.add((tid, cust_id))
    assert actual_fns == EXPECTED_FALSE_NEGATIVES, (
        f"FN set drift detected.\n  added  : {actual_fns - EXPECTED_FALSE_NEGATIVES}\n"
        f"  removed: {EXPECTED_FALSE_NEGATIVES - actual_fns}"
    )


def test_overall_metrics_within_documented_bounds(confusion):
    """Pair-level recall and precision must stay above the documented operating point."""
    metrics = overall_metrics(confusion)
    # On the seeded fixture: TP=26, FP=2, FN=1 -> recall ~ 0.963, precision ~ 0.929
    assert metrics["recall"] >= 0.95, f"Recall regressed: {metrics['recall']:.3f}"
    assert metrics["precision"] >= 0.90, f"Precision regressed: {metrics['precision']:.3f}"
    assert metrics["type_I_rate"] <= 0.01, f"Type I rate regressed: {metrics['type_I_rate']:.3f}"
    assert metrics["type_II_rate"] <= 0.05, f"Type II rate regressed: {metrics['type_II_rate']:.3f}"


def test_customer_level_recall_complete(all_matches, all_ids):
    """Every suspicious customer should be flagged via at least one typology.

    Even though pass-through misses C300, trade-mismatch and corridor-shift catch
    the underlying activity. Customer-level recall is therefore 100% on the fixture.
    """
    cust = customer_level_confusion(all_matches, all_ids)
    assert cust.fn == 0, f"Some suspicious customers were never flagged: customer-level FN = {cust.fn}"


def test_customer_level_fp_within_bounds(all_matches, all_ids):
    """The two FP-bait customers (C200, C201) are expected; any further drift fails."""
    cust = customer_level_confusion(all_matches, all_ids)
    assert cust.fp == 2, f"Customer-level FP changed: {cust.fp}"


def test_confusion_dataframe_shape(all_matches, all_ids):
    df = confusion_dataframe(all_matches, all_ids)
    expected_cols = {"typology_id", "typology_name", "TP", "FP", "FN", "TN",
                     "recall", "precision", "specificity", "FPR", "F1"}
    assert expected_cols.issubset(df.columns)
    assert len(df) == len(amlkg.TYPOLOGIES)
