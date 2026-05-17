from amlkg.entity_resolution import build_er_graph, er_confidence


def test_direct_confidence_matches_relationship_table(er_graph):
    c = er_confidence(er_graph, "Counterparty:P004", "Counterparty:P005")
    assert 0.85 < c <= 1.0  # Shares-owner declared at 0.92


def test_transitive_confidence_dampens(er_graph):
    direct = er_confidence(er_graph, "Counterparty:P004", "Counterparty:P005")
    transitive = er_confidence(er_graph, "Counterparty:P004", "Counterparty:P006")
    assert transitive < direct


def test_unrelated_entities_zero(er_graph):
    assert er_confidence(er_graph, "Counterparty:P001", "Counterparty:P007") == 0.0


def test_self_confidence_one(er_graph):
    assert er_confidence(er_graph, "Customer:C001", "Customer:C001") == 1.0


def test_circular_flow_related_party(er_graph):
    # P006 RELATED_TO C006 was added so circular_flow matcher can fire
    c = er_confidence(er_graph, "Counterparty:P006", "Customer:C006")
    assert c > 0.5
