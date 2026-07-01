"""M0 checkpoint: TypologyPattern schema + round-trip to typologies_kg defs.

The query-graph form is a re-expression of the existing structural definitions,
not new domain knowledge. These tests pin the schema invariants and verify that
each starter pattern round-trips to its source ``typologies_kg`` definition:
same typology id, same anchor semantics (a Customer role), relations drawn only
from the shared KGE vocabulary, and the structural backbone of the source
pattern represented (a flow chain for circular flow, an inbound+outbound hub for
pass-through).
"""

from __future__ import annotations

import pytest

from amlkg.binding.pattern import (
    ATTRIBUTE_RELATIONS,
    RELATION_VOCAB,
    AlgebraicCondition,
    AttributeCondition,
    ConditionKind,
    EdgeKind,
    PatternEdge,
    RegionKind,
    Role,
    TypologyPattern,
)
from amlkg.binding.patterns import (
    circular_flow_pattern,
    pass_through_pattern,
    register_starter_patterns,
)
from amlkg.typologies_kg import circular_flow as kg_circular_flow
from amlkg.typologies_kg import pass_through as kg_pass_through


# --- schema invariants ------------------------------------------------------


def test_role_rejects_unknown_entity_type():
    with pytest.raises(ValueError):
        Role("bad", "Widget")


def test_attribute_condition_rejects_non_attribute_relation():
    with pytest.raises(ValueError):
        AttributeCondition("sent_to", "high")


def test_attribute_condition_literal_form():
    c = AttributeCondition("has_risk_band", "high")
    assert c.literal() == "risk_band:high"
    assert AttributeCondition("has_country", "High Risk Land").literal() == "country:high_risk_land"


def test_path_edge_must_be_sent_to():
    with pytest.raises(ValueError):
        PatternEdge("a", "b", "closes_to", kind=EdgeKind.PATH, min_hops=2, max_hops=4)


def test_fixed_edge_must_be_single_hop():
    with pytest.raises(ValueError):
        PatternEdge("a", "b", "sent_to", kind=EdgeKind.FIXED, min_hops=2, max_hops=4)


def test_edge_relation_must_be_in_vocab():
    with pytest.raises(ValueError):
        PatternEdge("a", "b", "not_a_relation")


def test_pattern_rejects_edge_with_unknown_role():
    with pytest.raises(ValueError):
        TypologyPattern(
            typology_id="X",
            name="X",
            description="",
            roles=(Role("a", "Account"),),
            edges=(PatternEdge("a", "ghost", "sent_to"),),
        )


def test_composition_condition_requires_relations():
    with pytest.raises(ValueError):
        AlgebraicCondition(kind=ConditionKind.COMPOSITION, name="c")


def test_registry_registers_both_starters():
    from amlkg.binding import pattern as pattern_mod

    pattern_mod.PATTERNS.clear()
    register_starter_patterns()
    assert set(pattern_mod.PATTERNS) == {"TYP_CIRCULAR_FLOW", "TYP_PASS_THROUGH"}


# --- round-trip: circular flow ---------------------------------------------


def test_circular_flow_roundtrip():
    p = circular_flow_pattern()
    src = kg_circular_flow.definition()

    # Same typology, anchored at a customer-side role.
    assert p.source_definition_id == src.typology_id == "TYP_CIRCULAR_FLOW"
    anchor = p.role_index()[p.anchor_role]
    assert anchor.entity_type == "Customer"

    # Every relation is drawn from the shared KGE vocabulary.
    assert all(e.relation in RELATION_VOCAB for e in p.edges)

    # The source PATH pattern (2–4 hop chain to a related terminal) is
    # represented as a hop-bounded sent_to path edge with matching bounds.
    src_path_edge = src.pattern.edges[0]
    chain = next(e for e in p.edges if e.kind is EdgeKind.PATH)
    assert chain.relation == "sent_to"
    assert (chain.min_hops, chain.max_hops) == (src_path_edge.min_hops, src_path_edge.max_hops) == (2, 4)

    # The closes-to-related constraint of the source becomes a composition
    # condition over the flow operators plus a related_to closure edge.
    assert any(c.kind is ConditionKind.COMPOSITION and c.closure_relation == "closes_to"
               for c in p.conditions)
    assert any(e.relation == "related_to" for e in p.edges)

    # The chain and the ownership backbone are anchor (must-exist) edges.
    anchor_rels = {e.relation for e in p.anchor_edges()}
    assert {"owns_account", "sent_to"} <= anchor_rels


# --- round-trip: pass-through ----------------------------------------------


def test_pass_through_roundtrip():
    p = pass_through_pattern()
    src = kg_pass_through.definition()

    assert p.source_definition_id == src.typology_id == "TYP_PASS_THROUGH"
    anchor = p.role_index()[p.anchor_role]
    assert anchor.entity_type == "Customer"

    assert all(e.relation in RELATION_VOCAB for e in p.edges)

    # The source FIXED pattern's inbound -> hub -> outbound backbone is
    # represented as two anchor sent_to edges into and out of the hub account.
    sent_edges = [e for e in p.edges if e.relation == "sent_to"]
    assert len(sent_edges) == 2
    hub = "hub_account"
    assert any(e.to_role == hub for e in sent_edges)   # inbound
    assert any(e.from_role == hub for e in sent_edges)  # outbound

    # The destination's high-risk / new-counterparty optional structural
    # elements of the source become the destination role's attribute region.
    dest = p.role_index()["destination"]
    attr_rels = {a.relation for a in dest.attributes}
    assert attr_rels == {"has_risk_band", "has_age_band", "has_geo_risk_band"}
    assert all(a.relation in ATTRIBUTE_RELATIONS for a in dest.attributes)

    # Pass-through exercises role-attribute regions, not operator algebra:
    # no composition/inverse condition, and the discriminator role carries a
    # non-empty attribute profile.
    assert p.conditions == ()
    assert dest.region is RegionKind.ELLIPSOID
    assert dest.attributes  # non-empty seed for the ellipsoid bootstrap

    # No elapsed-days gate is representable: the vocabulary has no time relation.
    assert not any("day" in r or "time" in r for r in RELATION_VOCAB)


def test_starter_patterns_validate():
    # Construction alone runs __post_init__ validation on roles/edges/conditions.
    for factory in (circular_flow_pattern, pass_through_pattern):
        p = factory()
        assert p.roles and p.edges
        assert p.anchor_role in p.role_index()


def test_all_query_patterns_validate_and_anchor_on_customer():
    from amlkg.binding.patterns import all_query_patterns

    patterns = all_query_patterns()
    ids = {p.typology_id for p in patterns}
    assert {"TYP_PASS_THROUGH", "TYP_CIRCULAR_FLOW", "TYP_CORRIDOR_SHIFT",
            "TYP_MULTI_TIER_LAYERING", "TYP_SHELL_CLUSTER", "TYP_VENDOR_RING",
            "TYP_HIDDEN_RELATED_PARTY"} <= ids
    for p in patterns:
        assert p.anchor_role in p.role_index()
        assert p.role_index()[p.anchor_role].entity_types == frozenset({"Customer"})
        assert all(e.relation in RELATION_VOCAB for e in p.edges)
