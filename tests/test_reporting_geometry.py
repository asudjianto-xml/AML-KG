from __future__ import annotations

from amlkg.typologies.base import MatchResult


def test_match_result_as_row_includes_evidence_subscores():
    match = MatchResult(
        typology_id="TYP_TEST",
        typology_name="Test Typology",
        customer_id="C001",
        customer_name="Customer",
        txn_ids=["T001"],
        evidence_nodes=["Account:A001"],
        metrics={"path_geometric_circularity": 0.8},
        component_scores={"structure": 0.5, "constraints": 0.5, "path": 0.5, "context": 0.5, "evidence": 0.5},
        weights={"structure": 0.2, "constraints": 0.2, "path": 0.2, "context": 0.2, "evidence": 0.2},
        final_score=0.5,
        explanation="test",
        evidence_subscores={"geometric_plausibility": 0.6},
    )

    row = match.as_row()

    assert row["metric_path_geometric_circularity"] == 0.8
    assert row["evidence_geometric_plausibility"] == 0.6
