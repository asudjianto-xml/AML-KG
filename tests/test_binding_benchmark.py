"""M5c: the A/C benchmark runs and reports the near-miss recovery structure."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("kge")

from amlkg.binding.benchmark import run_benchmark


def test_benchmark_runs_and_reports():
    r = run_benchmark(seeds=(0,), epochs=40)
    # all ten translated typologies are scored
    assert len(r["typology"]) == 10
    for m in r["typology"].values():
        assert 0.0 <= m["pr_auc"] <= 1.0
    # the sharply-ranked cluster typologies rank their positive at the top
    assert r["typology"]["TYP_SHELL_CLUSTER"]["pr_auc"] == pytest.approx(1.0)
    assert r["typology"]["TYP_ACH_MICROSTRUCTURING"]["pr_auc"] == pytest.approx(1.0)
    # the near-miss: the symbolic matcher misses C300 by construction
    assert r["c300_near_miss"]["A_recovered"] is False
    assert 0.0 <= r["c300_near_miss"]["C_recovered_rate"] <= 1.0
    cl = r["customer_level"]
    assert 0.0 <= cl["C_recall"] <= 1.0 and cl["A_recall"] == pytest.approx(1.0, abs=0.2)
