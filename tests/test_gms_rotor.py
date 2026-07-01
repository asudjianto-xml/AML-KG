from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.flow import enumerate_flow_cycles
from amlkg.gms.rotor import RotorFlowConfig, RotorFlowScorer, train_rotor_flow_store
from amlkg.graph.transaction import build_transaction_kg
from amlkg.typologies.runner import run_all_matchers


def test_train_rotor_flow_store_and_score_cycle():
    pytest.importorskip("kge")

    kg = build_transaction_kg(build_synthetic_dataset())
    store = train_rotor_flow_store(
        kg,
        config=RotorFlowConfig(
            dim=8,
            device="cpu",
            train={
                "mode": "1vsall",
                "batch_size": 32,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "epochs": 1,
                "eval_every": 0,
            },
        ),
    )
    scorer = RotorFlowScorer(store)
    cycles = enumerate_flow_cycles(kg)

    assert cycles
    value = scorer.cycle_geometric_circularity(cycles[0])
    assert 0.0 <= value <= 1.0


def test_run_all_matchers_accepts_rotor_flow_scorer():
    pytest.importorskip("kge")

    kg = build_transaction_kg(build_synthetic_dataset())
    store = train_rotor_flow_store(
        kg,
        config=RotorFlowConfig(
            dim=8,
            device="cpu",
            train={
                "mode": "1vsall",
                "batch_size": 32,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "epochs": 1,
                "eval_every": 0,
            },
        ),
    )
    scorer = RotorFlowScorer(store)
    matches = run_all_matchers(kg, rotor_flow_scorer=scorer)

    assert matches
