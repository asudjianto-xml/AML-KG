from __future__ import annotations

import pytest

from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.gms.triples import build_triple_factory, build_triples
from amlkg.graph.transaction import build_transaction_kg
from amlkg.typologies.runner import run_all_matchers


def test_build_triples_emits_expected_relation_families():
    kg = build_transaction_kg(build_synthetic_dataset())

    triples = set(build_triples(kg))

    assert ("c001", "owns_account", "a001") in triples
    assert ("a001", "owned_by", "c001") in triples
    assert ("p002", "has_country", "country:highriskland") in triples
    assert ("p002", "has_risk_band", "risk_band:high") in triples
    assert ("c001", "has_naics", "naics:423830") in triples
    assert ("c001", "assigned_segment", "segment:middle_market") in triples
    assert ("c002", "shares_address", "c003") in triples
    assert ("c003", "shares_address", "c002") in triples
    assert ("a006", "sent_to", "p004") in triples


def test_build_triples_adds_typology_hits():
    kg = build_transaction_kg(build_synthetic_dataset())
    matches = run_all_matchers(kg)

    triples = set(build_triples(kg, matches=matches))

    assert any(rel == "maps_to_typology" for _, rel, _ in triples)
    assert any(
        head == "c001" and rel == "maps_to_typology" and tail.startswith("typology:typ_")
        for head, rel, tail in triples
    )


def test_build_triple_factory_returns_shared_vocab_splits():
    pytest.importorskip("kge")

    kg = build_transaction_kg(build_synthetic_dataset())
    matches = run_all_matchers(kg)

    factory = build_triple_factory(kg, matches=matches)

    assert factory.name == "amlkg"
    assert factory.n_entities > 0
    assert factory.n_relations > 0
    assert len(factory.train) > 0
    assert len(factory.valid) > 0
    assert len(factory.test) > 0

    train_relations = {factory.id2rel[int(r)] for _, r, _ in factory.train.tolist()}
    assert "owns_account" in train_relations
    assert "sent_to" in train_relations
    assert "maps_to_typology" in train_relations
