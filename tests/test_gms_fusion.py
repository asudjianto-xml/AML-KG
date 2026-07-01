from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.calibrate import fit_geometric_calibration
from amlkg.gms.model import GeometricStoreConfig, train_geometric_store
from amlkg.gms.score import GeometricScorer
from amlkg.graph.transaction import build_transaction_kg
from amlkg.scoring.evidence import evidence_score
from amlkg.typologies.runner import run_all_matchers


def test_evidence_score_accepts_geometric_inputs():
    kg = build_transaction_kg(build_synthetic_dataset())
    subs, composite = evidence_score(
        kg,
        evidence_nodes=["Account:A001", "Counterparty:P002"],
        txn_ids=["T001", "T002"],
        geometric_plausibility=0.8,
        geometric_er=0.6,
    )

    assert subs["geometric_plausibility"] == 0.8
    assert subs["geometric_er"] == 0.6
    assert 0.0 <= composite <= 1.0


def test_run_all_matchers_surfaces_geometric_evidence():
    pytest.importorskip("kge")

    kg = build_transaction_kg(build_synthetic_dataset())
    base_matches = run_all_matchers(kg)
    store = train_geometric_store(
        kg=kg,
        matches=base_matches,
        config=GeometricStoreConfig(
            dim=8,
            device="cpu",
            train={
                "mode": "1vsall",
                "batch_size": 32,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "epochs": 1,
                "eval_every": 0,
                "entropy_weight": 0.0,
            },
        ),
    )
    scorer = GeometricScorer(store)
    calibration = fit_geometric_calibration(store, method="platt", negatives_per_positive=1)

    fused_matches = run_all_matchers(
        kg,
        geometric_scorer=scorer,
        geometric_calibration=calibration,
    )

    assert fused_matches
    assert any("geometric_plausibility" in m.evidence_subscores for m in fused_matches)
