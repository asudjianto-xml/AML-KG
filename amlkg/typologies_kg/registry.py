"""Registry of all KG-native typology definitions and a runner."""

from __future__ import annotations

from typing import Dict, List

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.engine import DetectionEngine, EngineMatch
from amlkg.kg.typology_def import TypologyDefinition

from amlkg.typologies_kg import (
    ach_microstructuring,
    circular_flow,
    corridor_shift,
    hidden_related_party,
    loan_diversion,
    multi_tier_layering,
    pass_through,
    professional_intermediary,
    shell_cluster,
    trade_mismatch,
    treasury_concentration,
    vendor_ring,
)


DEFINITIONS: Dict[str, TypologyDefinition] = {}


def _register(d: TypologyDefinition) -> None:
    DEFINITIONS[d.typology_id] = d


# All 12 typologies — each entry is a single line of registration.
_register(pass_through.definition())
_register(shell_cluster.definition())
_register(circular_flow.definition())
_register(trade_mismatch.definition())
_register(professional_intermediary.definition())
_register(vendor_ring.definition())
_register(multi_tier_layering.definition())
_register(corridor_shift.definition())
_register(treasury_concentration.definition())
_register(loan_diversion.definition())
_register(hidden_related_party.definition())
_register(ach_microstructuring.definition())


def get_definition(typology_id: str) -> TypologyDefinition:
    return DEFINITIONS[typology_id]


def build_typology_kg_definitions() -> List[TypologyDefinition]:
    return list(DEFINITIONS.values())


def run_all_definitions(kg: TransactionKG) -> List[EngineMatch]:
    engine = DetectionEngine(kg)
    out: List[EngineMatch] = []
    for d in DEFINITIONS.values():
        out.extend(engine.run(d))
    return out


__all__ = ["DEFINITIONS", "get_definition", "build_typology_kg_definitions", "run_all_definitions"]
