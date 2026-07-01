from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.model import GeometricStoreConfig, train_geometric_store
from amlkg.gms.score import GeometricScorer
from amlkg.graph.transaction import build_transaction_kg
from amlkg.typologies.runner import run_all_matchers


def test_score_surface_for_trained_store():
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
    scorer = GeometricScorer(store)

    score = scorer.score_triple("c001", "owns_account", "a001")
    ranked = scorer.rank_missing_tails("c001", "owns_account", k=5)
    similarity = scorer.entity_similarity("c001", "a001")

    assert isinstance(score, float)
    assert len(ranked) == 5
    assert ranked[0].relation == "owns_account"
    assert ranked[0].tail.startswith("a")
    assert isinstance(similarity, float)


def test_mixture_diagnostics_are_guarded():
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
    scorer = GeometricScorer(store)

    with pytest.raises(NotImplementedError):
        scorer.inverse_check("owns_account", "owned_by")
