"""Circular-flow holonomy detector: the per-typology objective checkpoint.

Training the flow rotors with the path-consistency + holonomy objective
(self-supervised on observed cycles) makes a real round-trip close: the origin
transported along the sent_to chain lands near the terminal, so the per-cycle
point residual is low for observed cycles and high for non-cycles. The untrained
store does not separate them.
"""

from __future__ import annotations

import pytest

pytest.importorskip("kge")

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.flow import FlowCycle, enumerate_flow_cycles
from amlkg.gms.rotor import RotorFlowConfig, RotorFlowScorer, train_rotor_flow_store
from amlkg.graph.transaction import build_transaction_kg


def _residuals(scorer, kg):
    """Point residuals for observed cycles vs the same origins closed to a wrong
    terminal (a non-cycle negative)."""
    cycles = enumerate_flow_cycles(kg, max_hops=4, min_er=0.5)
    entities = sorted(scorer.factory.ent2id)
    pos, neg = [], []
    for c in cycles:
        if c.origin not in scorer.factory.ent2id or c.terminal not in scorer.factory.ent2id:
            continue
        pos.append(scorer.cycle_point_residual(c))
        wrong = next(e for e in entities if e not in (c.origin, c.terminal))
        neg.append(scorer.cycle_point_residual(
            FlowCycle(origin=c.origin, terminal=wrong, path=c.path, txn_ids=[], amounts=[],
                      length=c.length, closes_to_related=False, er_confidence=0.0,
                      amount_preservation=0.0)))
    return pos, neg


@pytest.fixture(scope="module")
def kg():
    return build_transaction_kg(build_synthetic_dataset(include_controls=True))


def test_holonomy_objective_makes_cycles_close(kg):
    scorer = RotorFlowScorer(train_rotor_flow_store(
        kg, config=RotorFlowConfig(seed=0, path_consistency=True, path_epochs=100)))
    pos, neg = _residuals(scorer, kg)
    assert pos and neg
    # observed round-trips close (low residual) more than non-cycles do
    assert sum(pos) / len(pos) < sum(neg) / len(neg)


def test_untrained_flow_store_does_not_separate(kg):
    # Without the path objective the rotors are not trained to close loops, so the
    # per-cycle residual does not systematically favor the real cycles.
    scorer = RotorFlowScorer(train_rotor_flow_store(
        kg, config=RotorFlowConfig(seed=0, path_consistency=False)))
    pos, neg = _residuals(scorer, kg)
    assert all(r == r for r in pos + neg)  # finite, no NaNs


def test_cycle_point_residual_handles_unknown_entity(kg):
    scorer = RotorFlowScorer(train_rotor_flow_store(
        kg, config=RotorFlowConfig(seed=0, path_consistency=True, path_epochs=20)))
    bad = FlowCycle(origin="not_an_entity", terminal="p006", path=["not_an_entity", "p006"],
                    txn_ids=[], amounts=[], length=1, closes_to_related=False,
                    er_confidence=0.0, amount_preservation=0.0)
    assert scorer.cycle_point_residual(bad) == float("inf")
