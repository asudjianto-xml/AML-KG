"""Synthetic-injection round-trip tests for the backtesting validation framework."""

import amlkg
from amlkg.validation import inject_pass_through, inject_circular_flow, inject_shell_cluster


def test_pass_through_detection_after_injection():
    ds = amlkg.build_synthetic_dataset()
    target_customer = "C013"  # Sterling Medical: no existing pass-through pattern
    ds2 = inject_pass_through(
        ds, customer_id=target_customer,
        inbound_amount=4_000_000, outbound_amount=3_800_000, elapsed_days=1,
    )
    kg2 = amlkg.build_transaction_kg(ds2)
    matches = amlkg.run_all_matchers(kg2)
    hits = [m for m in matches if m.typology_id == "TYP_PASS_THROUGH" and m.customer_id == target_customer]
    assert hits, "Injected pass-through pattern was not detected"


def test_circular_flow_detection_after_injection():
    ds = amlkg.build_synthetic_dataset()
    target_customer = "C014"  # Oakline Staffing: no existing circular-flow pattern
    ds2 = inject_circular_flow(
        ds, customer_id=target_customer, start_amount=2_000_000, preservation=0.92, hops=3,
    )
    kg2 = amlkg.build_transaction_kg(ds2)
    matches = amlkg.run_all_matchers(kg2)
    hits = [m for m in matches if m.typology_id == "TYP_CIRCULAR_FLOW" and m.customer_id == target_customer]
    assert hits, "Injected circular-flow pattern was not detected"


def test_shell_cluster_detection_after_injection():
    ds = amlkg.build_synthetic_dataset()
    ds2 = inject_shell_cluster(ds, cluster_size=4, flow_amount=900_000, preservation=0.93)
    kg2 = amlkg.build_transaction_kg(ds2)
    matches = amlkg.run_all_matchers(kg2)
    # Injected cluster originates with one of the new CINJ customers
    hits = [m for m in matches if m.typology_id == "TYP_SHELL_CLUSTER" and m.customer_id.startswith("CINJ")]
    assert hits, "Injected shell-cluster pattern was not detected"
