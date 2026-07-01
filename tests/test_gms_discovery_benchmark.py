from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.benchmark import benchmark_geometry_pipeline
from amlkg.gms.model import GeometricStoreConfig
from amlkg.gms.pipeline import build_geometry_enabled_pipeline
from amlkg.gms.rotor import RotorFlowConfig
from amlkg.graph.transaction import build_transaction_kg


def test_pipeline_discovery_and_benchmark():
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

    leads = pipeline.discover_leads(kg, min_probability=0.0)
    benchmark = benchmark_geometry_pipeline(kg, pipeline)

    assert leads
    assert benchmark.baseline["alert_count"] >= 0
    assert benchmark.geometry["alert_count"] >= 0
    assert "precision_at_5" in benchmark.delta
