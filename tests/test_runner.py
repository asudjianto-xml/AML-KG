"""End-to-end: every typology must fire on the seeded synthetic dataset."""

from collections import Counter

import pytest

from amlkg.config import TYPOLOGIES


def test_all_typologies_fire(all_matches):
    counts = Counter(m.typology_id for m in all_matches)
    missing = [tid for tid in TYPOLOGIES if counts.get(tid, 0) == 0]
    assert not missing, f"Typologies with no matches on seeded dataset: {missing}"


def test_top_alerts_above_threshold(all_matches):
    """Every alert returned must clear its typology's alert_threshold."""
    for m in all_matches:
        cfg = TYPOLOGIES[m.typology_id]
        assert m.final_score >= cfg.alert_threshold, (
            f"{m.typology_id} for {m.customer_id} has score {m.final_score} below threshold {cfg.alert_threshold}"
        )


def test_evidence_subscores_present(all_matches):
    """The evidence component must record its 5 sub-scores in every match."""
    expected = {"er", "completeness", "source", "document", "temporal"}
    for m in all_matches:
        assert set(m.evidence_subscores) == expected, (
            f"{m.typology_id} for {m.customer_id} missing evidence sub-scores"
        )


def test_hard_gates_recorded(all_matches):
    for m in all_matches:
        assert m.hard_gates_passed, f"{m.typology_id} produced a match with no recorded hard gates"


def test_alerts_dataframe_shape(all_matches):
    from amlkg.typologies.runner import alerts_dataframe
    df = alerts_dataframe(all_matches)
    assert len(df) == len(all_matches)
    for col in ("typology_id", "final_score", "score_evidence", "score_constraints"):
        assert col in df.columns
