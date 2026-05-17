from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le, between


def test_all_gates_pass():
    gates = [HardGate("amt", ge("x", 100)), HardGate("days", le("y", 5))]
    r = evaluate_gates(gates, {"x": 200, "y": 3})
    assert r.all_passed
    assert set(r.passed) == {"amt", "days"}
    assert r.failed == []


def test_one_gate_fails():
    gates = [HardGate("amt", ge("x", 100)), HardGate("days", le("y", 5))]
    r = evaluate_gates(gates, {"x": 50, "y": 3})
    assert not r.all_passed
    assert r.failed == ["amt"]


def test_between_gate():
    gates = [HardGate("hops", between("n", 3, 5))]
    assert evaluate_gates(gates, {"n": 4}).all_passed
    assert not evaluate_gates(gates, {"n": 2}).all_passed
    assert not evaluate_gates(gates, {"n": 6}).all_passed


def test_missing_key_defaults_to_zero():
    gates = [HardGate("amt", ge("x", 100))]
    r = evaluate_gates(gates, {})
    assert not r.all_passed
