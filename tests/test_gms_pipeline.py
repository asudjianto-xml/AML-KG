from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.model import GeometricStoreConfig
from amlkg.gms.pipeline import build_geometry_enabled_pipeline
from amlkg.gms.rotor import RotorFlowConfig
from amlkg.graph.transaction import build_transaction_kg


def test_build_geometry_enabled_pipeline():
    pytest.importorskip("kge")

    kg = build_transaction_kg(build_synthetic_dataset())
    pipeline = build_geometry_enabled_pipeline(
        kg,
        geometric_store_config=GeometricStoreConfig(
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
        rotor_flow_config=RotorFlowConfig(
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
    matches = pipeline.run_matchers(kg)

    assert pipeline.geometric_scorer is not None
    assert pipeline.geometric_calibration is not None
    assert pipeline.rotor_flow_scorer is not None
    assert matches
