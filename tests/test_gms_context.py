from amlkg import build_synthetic_dataset, build_transaction_kg
from amlkg.gms.fusion import geometric_context_inputs, ownership_contradiction_score


class _FakeGeometricScorer:
    def score_triple(self, head, relation, tail):
        if relation == "owns_account" and head == "c001" and tail == "a001":
            return -4.0
        if relation == "owned_by" and head == "a001" and tail == "c001":
            return -4.0
        return 4.0


class _FakeOwnershipScorer:
    def ownership_consistency(self, customer, account):
        if customer == "c001" and account == "a001":
            return 0.1
        return 0.9


def test_ownership_contradiction_from_inverse_store():
    value = ownership_contradiction_score(
        "C001",
        ["Account:A001"],
        ownership_scorer=_FakeOwnershipScorer(),
    )
    assert value is not None
    assert value > 0.8


def test_geometric_context_inputs_surface_contradiction():
    kg = build_transaction_kg(build_synthetic_dataset())
    out = geometric_context_inputs(
        kg,
        customer_id="C001",
        evidence_nodes=["Customer:C001", "Account:A001", "Counterparty:P001"],
        scorer=_FakeGeometricScorer(),
        ownership_scorer=_FakeOwnershipScorer(),
    )
    assert "geometric_contradiction" in out
    assert 0.0 <= out["geometric_contradiction"] <= 1.0
    assert out["geometric_contradiction"] > 0.5
