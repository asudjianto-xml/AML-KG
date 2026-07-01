"""M2 checkpoint: anchor-based candidate binding + KGE-proposed roles.

The binder must (a) generate the ``C300`` pass-through near-miss the symbolic
three-day gate drops, (b) produce a candidate customer set that is a superset of
the symbolic engine's matches for the typology, (c) carry the symbolic
role→entity map and flow path as provenance, and (d) fold discovery into binding
by proposing role fillers from the store's ranked predictions.
"""

from __future__ import annotations

import pytest

from amlkg.binding.binder import Binder, EvidenceGraph
from amlkg.binding.patterns import circular_flow_pattern, pass_through_pattern
from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.graph.transaction import build_transaction_kg
from amlkg.typologies_kg.registry import run_all_definitions


@pytest.fixture(scope="module")
def kg():
    return build_transaction_kg(build_synthetic_dataset(include_controls=True))


@pytest.fixture(scope="module")
def evidence(kg):
    return EvidenceGraph.from_kg(kg)


@pytest.fixture(scope="module")
def symbolic(kg):
    matches = run_all_definitions(kg)
    out: dict[str, set[str]] = {}
    for m in matches:
        out.setdefault(m.typology_id, set()).add(m.customer_id.lower())
    return out


# --- evidence graph ---------------------------------------------------------


def test_evidence_graph_shape(evidence):
    assert evidence.flow.number_of_edges() == 348          # sent_to edges
    assert evidence.owner_of["a300"] == "c300"             # account -> owner
    assert "Account" in evidence.types["a300"]
    assert "Counterparty" in evidence.types["p301"]


# --- pass-through: C300 recovery + superset --------------------------------


def test_pass_through_generates_c300_near_miss(evidence):
    bindings = Binder(pass_through_pattern(), evidence).bindings()
    c300 = [b for b in bindings if b.anchor_customer == "c300"]
    assert len(c300) == 1
    b = c300[0]
    # The near-miss the symbolic three-day gate rejects binds here.
    assert b.roles["originator"] == "c300"
    assert b.roles["hub_account"] == "a300"
    assert b.roles["destination"] == "p301"   # the fresh HighRiskLand counterparty
    assert b.roles["source"] == "p300"
    assert "originator=c300" in b.provenance()


def test_pass_through_candidates_superset_symbolic(evidence, symbolic):
    binder = Binder(pass_through_pattern(), evidence)
    bindings = binder.bindings()
    assert not binder.truncated
    candidates = {b.anchor_customer for b in bindings if b.anchor_customer}
    # Every symbolic pass-through match is generated as a candidate...
    assert symbolic["TYP_PASS_THROUGH"] <= candidates
    # ...and C300, which the symbolic matcher misses, is recovered.
    assert "c300" in candidates
    assert "c300" not in symbolic["TYP_PASS_THROUGH"]


# --- circular flow: closing cycle + non-closing near-misses ----------------


def test_circular_flow_generates_c006_cycle_and_near_misses(evidence, symbolic):
    binder = Binder(circular_flow_pattern(), evidence)
    bindings = binder.bindings()
    assert not binder.truncated
    candidates = {b.anchor_customer for b in bindings if b.anchor_customer}
    assert symbolic["TYP_CIRCULAR_FLOW"] <= candidates

    c006 = [b for b in bindings if b.anchor_customer == "c006"]
    # The designed cycle closes back to the related party p006 via a sent_to path.
    closing = [b for b in c006 if b.roles["terminal"] == "p006"]
    assert closing, "C006's closing cycle to p006 must be generated"
    path = closing[0].paths[("origin", "terminal")]
    assert path[0] == "a006" and path[-1] == "p006" and 2 <= len(path) - 1 <= 4
    # A non-closing near-miss (a path that does not reach a related party) is
    # generated too: anchor enumeration does not require the soft closure.
    assert any(b.roles["terminal"] != "p006" for b in c006)


# --- provenance -------------------------------------------------------------


def test_binding_key_dedupes_and_provenance_reads(evidence):
    bindings = Binder(pass_through_pattern(), evidence).bindings()
    keys = [b.key() for b in bindings]
    assert len(keys) == len(set(keys))  # de-duplicated
    prov = next(b for b in bindings if b.anchor_customer == "c300").provenance()
    assert "TYP_PASS_THROUGH" in prov and "destination=p301" in prov


# --- KGE-proposed roles -----------------------------------------------------


def test_kge_proposed_destinations_are_flagged(evidence, kg):
    pytest.importorskip("kge")
    from amlkg.gms.model import GeometricStoreConfig, train_geometric_store
    from amlkg.gms.score import GeometricScorer

    config = GeometricStoreConfig(
        dim=32, seed=0,
        train={"mode": "1vsall", "batch_size": 256, "lr": 1e-3, "weight_decay": 0.0,
               "epochs": 40, "eval_every": 40, "entropy_weight": 0.0},
    )
    scorer = GeometricScorer(train_geometric_store(kg=kg, config=config))
    binder = Binder(pass_through_pattern(), evidence, scorer=scorer)

    base = [b for b in binder.bindings() if b.anchor_customer == "c300"]
    proposed = binder.proposed_bindings(
        base, from_role="hub_account", relation="sent_to", to_role="destination", k=5
    )
    assert proposed, "the store should propose at least one unobserved destination"
    for p in proposed:
        assert "destination" in p.proposed
        # a proposal is not the observed destination and respects the role types
        assert p.roles["destination"] != "p301"
        assert evidence.type_ok(pass_through_pattern().role_index()["destination"],
                                p.roles["destination"])


def test_proposed_bindings_requires_scorer(evidence):
    binder = Binder(pass_through_pattern(), evidence)  # no scorer
    with pytest.raises(ValueError):
        binder.proposed_bindings([], from_role="hub_account", relation="sent_to",
                                 to_role="destination", k=5)


# --- schema guards ----------------------------------------------------------


def test_shell_cluster_component_binding(evidence):
    from amlkg.binding.patterns import shell_cluster_pattern

    bindings = Binder(shell_cluster_pattern(), evidence).bindings()
    c002 = [b for b in bindings if b.anchor_customer == "c002"]
    assert c002, "the shell cluster should bind, anchored at its flow-origination head"
    members = set(c002[0].clusters["cluster"])
    assert {"c002", "c003", "c004", "c005"} <= members  # the ER connected component
    # anchor-disambiguation: only the chain head c002 anchors this cluster, not the
    # other members c003/c004/c005 (source-not-destination in the internal flow).
    shell_anchors = {b.anchor_customer for b in bindings if set(b.clusters["cluster"]) == members}
    assert shell_anchors == {"c002"}


def test_vendor_ring_anchors_at_the_payer(evidence):
    from amlkg.binding.patterns import vendor_ring_pattern

    bindings = Binder(vendor_ring_pattern(), evidence).bindings()
    # C009 pays >= 3 members of the address-sharing vendor ring; it is the payer anchor.
    c009 = [b for b in bindings if b.anchor_customer == "c009"]
    assert c009
    ring = c009[0].clusters["ring"]
    assert len(ring) >= 3 and all(v.startswith("v") for v in ring)


def test_hidden_related_party_binds_with_colocation(evidence):
    from amlkg.binding.patterns import hidden_related_party_pattern

    pat = hidden_related_party_pattern()
    assert pat.colocation == ("terminal", "originator")
    bindings = Binder(pat, evidence).bindings()
    # C013 pays a chain reaching P022, which is a hidden related party (related_to C013).
    c013 = [b for b in bindings if b.anchor_customer == "c013"]
    assert c013
    assert any("p022" == b.roles.get("terminal") for b in c013)


def test_binder_rejects_disconnected_anchor_graph(evidence):
    from amlkg.binding.pattern import PatternEdge, Role, TypologyPattern

    bad = TypologyPattern(
        typology_id="BAD", name="bad", description="",
        roles=(Role("a", "Account"), Role("b", "Account"), Role("c", "Account")),
        edges=(PatternEdge("a", "b", "sent_to", anchor=True),),  # c has no anchor edge
        anchor_role="a",
    )
    with pytest.raises(ValueError):
        Binder(bad, evidence)
