"""Phase encoding + measured graph statistics for the aggregate/count typologies.

Numeric thresholds are handled geometrically by phase encoding (value -> angle on
S^1, threshold -> soft angular margin), which preserves the continuous value and
is deterministic. The ach micro-structuring account C014 (241 payments ~ $4000,
just under the $5000 line) reads as high fan-out and near-threshold amounts.
"""

from __future__ import annotations

import pytest

from amlkg.binding.phase import PhaseEncoder


def test_phase_margin_threshold():
    enc = PhaseEncoder(0.0, 10000.0)
    # value well above the limit satisfies '>= limit'
    assert enc.margin(8000, 5000, "ge") == 1.0
    # value below the limit fails '>= limit', with a decaying margin
    assert enc.margin(3000, 5000, "ge") < 1.0
    # symmetric for '<='
    assert enc.margin(3000, 5000, "le") == 1.0


def test_phase_near_below():
    enc = PhaseEncoder(0.0, 10000.0)
    near = enc.near_below(4800, 5000)      # just under
    far = enc.near_below(1000, 5000)       # well under
    above = enc.near_below(6000, 5000)     # over the line
    assert above == 0.0
    assert near > far > 0.0


def test_structural_stats_flag_microstructuring_account():
    pytest.importorskip("kge")
    from amlkg.binding.structural import StructuralStats
    from amlkg.data.synthetic import build_synthetic_dataset
    from amlkg.graph.transaction import build_transaction_kg

    kg = build_transaction_kg(build_synthetic_dataset(include_controls=True))
    stats = StructuralStats(kg)
    # C014's account fans out to many beneficiaries at near-threshold amounts
    assert stats.out_degree("a014") > 50
    amts = stats.outbound_amounts("a014")
    enc = PhaseEncoder(0.0, 10000.0)
    share_near = sum(enc.near_below(a, 5000.0) for a in amts) / len(amts)
    # a clean commercial account (large, varied amounts) is not near the line
    clean = stats.outbound_amounts("a001") or [1.0]
    share_clean = sum(enc.near_below(a, 5000.0) for a in clean) / len(clean)
    assert share_near > share_clean
