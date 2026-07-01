from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.model import (
    GeometricStoreConfig,
    load_store,
    resolve_device,
    save_store,
    train_geometric_store,
)
from amlkg.graph.transaction import build_transaction_kg
from amlkg.typologies.runner import run_all_matchers


def test_resolve_device_returns_explicit_value():
    assert resolve_device("cpu") == "cpu"


def test_train_and_reload_geometric_store(tmp_path):
    pytest.importorskip("kge")

    kg = build_transaction_kg(build_synthetic_dataset())
    matches = run_all_matchers(kg)
    config = GeometricStoreConfig(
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
    )

    store = train_geometric_store(kg=kg, matches=matches, config=config)
    path = save_store(store, tmp_path / "amlkg-store.pt")
    restored = load_store(path, device="cpu")

    assert restored.device == "cpu"
    assert restored.factory.n_entities == store.factory.n_entities
    assert restored.factory.n_relations == store.factory.n_relations
    assert len(restored.info["relation_audit"]) == restored.factory.n_relations
