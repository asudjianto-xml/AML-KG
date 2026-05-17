"""Matcher protocol, base class, and MatchResult dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from amlkg.config import TypologyConfig, get_typology
from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.evidence import evidence_score as _evidence_score
from amlkg.scoring.primitives import clamp01, weighted_average


@dataclass
class MatchResult:
    typology_id: str
    typology_name: str
    customer_id: str
    customer_name: str
    txn_ids: List[str]
    evidence_nodes: List[str]
    metrics: Dict[str, Any]
    component_scores: Dict[str, float]
    weights: Dict[str, float]
    final_score: float
    explanation: str
    hard_gates_passed: List[str] = field(default_factory=list)
    evidence_subscores: Dict[str, float] = field(default_factory=dict)
    calibrated_score: Optional[float] = None

    def as_row(self) -> Dict[str, Any]:
        row = {
            "typology_id": self.typology_id,
            "typology_name": self.typology_name,
            "customer_id": self.customer_id,
            "customer_name": self.customer_name,
            "txn_ids": ",".join(self.txn_ids),
            "final_score": self.final_score,
            "calibrated_score": self.calibrated_score,
            "explanation": self.explanation,
        }
        row.update({f"score_{k}": v for k, v in self.component_scores.items()})
        row.update({f"metric_{k}": v for k, v in self.metrics.items() if isinstance(v, (int, float, str))})
        return row


def make_score(typology: TypologyConfig, components: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float], float]:
    """Apply the typology's weights to a {structure,constraints,path,context,evidence} dict."""
    comp = {k: clamp01(components.get(k, 0.0)) for k in ("structure", "constraints", "path", "context", "evidence")}
    final = weighted_average(comp, typology.weights)
    return comp, typology.weights, final


class Matcher(ABC):
    """Base class for all typology matchers."""

    typology_id: str = ""  # set by subclasses

    def __init__(self, er_graph: Optional[nx.Graph] = None) -> None:
        if not self.typology_id:
            raise ValueError(f"{type(self).__name__} must set typology_id")
        self.typology: TypologyConfig = get_typology(self.typology_id)
        self._er_graph = er_graph  # injected to avoid rebuilding per matcher

    @abstractmethod
    def match(self, kg: TransactionKG) -> List[MatchResult]: ...

    # --- shared helpers ---

    def _compute_evidence(
        self, kg: TransactionKG, evidence_nodes: List[str], txn_ids: List[str]
    ) -> Tuple[Dict[str, float], float]:
        return _evidence_score(kg, evidence_nodes=evidence_nodes, txn_ids=txn_ids, er_graph=self._er_graph)

    def _structural_score(self, present_optional: List[str]) -> float:
        """Paper §9.3 structural score using the typology's declared elements.

        Required elements are assumed present (matcher hard gates enforce them).
        Optional elements are those the matcher actually observed in the match.
        """
        from amlkg.scoring.components import StructuralEvidence

        ev = StructuralEvidence(
            required_weights=self.typology.structural_required,
            optional_weights=self.typology.structural_optional,
        )
        return ev.score(present_optional=present_optional)

    def _path_score(self, subscores: Dict[str, float]) -> float:
        """Paper §9.5 weighted path score using the typology's path_weights."""
        from amlkg.scoring.components import path_score as _path_score_fn

        return _path_score_fn(subscores, self.typology.path_weights)

    def _build_match(
        self,
        kg: TransactionKG,
        *,
        customer_id: str,
        txn_ids: List[str],
        evidence_nodes: List[str],
        components: Dict[str, float],
        metrics: Dict[str, Any],
        explanation: str,
        hard_gates_passed: List[str],
        evidence_subscores: Optional[Dict[str, float]] = None,
    ) -> Optional[MatchResult]:
        comp, weights, final = make_score(self.typology, components)
        if final < self.typology.alert_threshold:
            return None
        return MatchResult(
            typology_id=self.typology.typology_id,
            typology_name=self.typology.name,
            customer_id=customer_id,
            customer_name=kg.customer_name.get(customer_id, customer_id),
            txn_ids=txn_ids,
            evidence_nodes=evidence_nodes,
            metrics=metrics,
            component_scores=comp,
            weights=weights,
            final_score=final,
            explanation=explanation,
            hard_gates_passed=hard_gates_passed,
            evidence_subscores=evidence_subscores or {},
        )
