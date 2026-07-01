from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.calibrate import (
    calibration_metrics,
    collect_relation_score_samples,
    fit_geometric_calibration,
)
from amlkg.gms.model import GeometricStoreConfig, train_geometric_store
from amlkg.graph.transaction import build_transaction_kg
from amlkg.typologies.runner import run_all_matchers


def test_fit_geometric_calibration_and_metrics():
    pytest.importorskip("kge")

    kg = build_transaction_kg(build_synthetic_dataset())
    matches = run_all_matchers(kg)
    store = train_geometric_store(
        kg=kg,
        matches=matches,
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
    suite = fit_geometric_calibration(store, method="platt", negatives_per_positive=1)
    samples = collect_relation_score_samples(store, negatives_per_positive=1)
    metrics = calibration_metrics(suite, samples)

    assert suite.fallback is not None
    assert "owns_account" in suite.coverage()
    assert 0.0 <= suite.calibrate_score("owns_account", 0.0) <= 1.0
    assert 0.0 < suite.threshold_for_action("raise_alert") < 1.0
    assert set(metrics) == {"pr_auc", "roc_auc", "ece", "brier"}

