"""Near-miss tests: dataset perturbations that should suppress a match.

These exercise the paper §16.2 'near-miss' fixture pattern — each test takes the
synthetic dataset, breaks one hard-gate condition, and asserts the corresponding
typology no longer fires.
"""

import pandas as pd
import pytest

import amlkg
from amlkg.config import TYPOLOGIES


def _run(ds):
    kg = amlkg.build_transaction_kg(ds)
    return amlkg.run_all_matchers(kg)


def _matches_for(matches, typology_id, customer_id):
    return [m for m in matches if m.typology_id == typology_id and m.customer_id == customer_id]


def test_pass_through_fails_when_elapsed_too_long(dataset):
    ds = amlkg.build_synthetic_dataset()
    # Move the Northstar outbound (T002) beyond the 3-day window.
    ds.transactions.loc[ds.transactions.txn_id == "T002", "date"] = pd.to_datetime("2026-01-20")
    matches = _run(ds)
    assert not _matches_for(matches, "TYP_PASS_THROUGH", "C001")


def test_pass_through_fails_when_inbound_too_small(dataset):
    ds = amlkg.build_synthetic_dataset()
    # Drop Northstar's inbound below the min_inbound floor.
    floor = TYPOLOGIES["TYP_PASS_THROUGH"].constraints["min_inbound"]
    ds.transactions.loc[ds.transactions.txn_id == "T001", "amount"] = floor - 1
    matches = _run(ds)
    assert not _matches_for(matches, "TYP_PASS_THROUGH", "C001")


def test_trade_mismatch_fails_when_amount_below_floor(dataset):
    ds = amlkg.build_synthetic_dataset()
    floor = TYPOLOGIES["TYP_TRADE_MISMATCH"].constraints["min_amount"]
    ds.transactions.loc[ds.transactions.txn_id == "T009", "amount"] = floor - 1
    matches = _run(ds)
    assert not _matches_for(matches, "TYP_TRADE_MISMATCH", "C007")


def test_loan_diversion_fails_without_loan(dataset):
    ds = amlkg.build_synthetic_dataset()
    # Re-channel the loan disbursement as an ordinary wire.
    ds.transactions.loc[ds.transactions.txn_id == "T022", "channel"] = "Wire"
    matches = _run(ds)
    assert not _matches_for(matches, "TYP_LOAN_DIVERSION", "C012")


def test_circular_flow_fails_without_related_party_edge(dataset):
    ds = amlkg.build_synthetic_dataset()
    # Remove the RELATED_TO edge that closes the cycle to C006.
    ds.relationships = ds.relationships[
        ~((ds.relationships.src_id == "P006") & (ds.relationships.rel == "RELATED_TO"))
    ].reset_index(drop=True)
    matches = _run(ds)
    assert not _matches_for(matches, "TYP_CIRCULAR_FLOW", "C006")


def test_corridor_shift_fails_when_customer_declares_foreign_geo(dataset):
    ds = amlkg.build_synthetic_dataset()
    # Northstar declares China — now no longer "previously domestic".
    ds.customers.loc[ds.customers.customer_id == "C001", "expected_geographies"] = "US,China"
    matches = _run(ds)
    assert not _matches_for(matches, "TYP_CORRIDOR_SHIFT", "C001")


def test_vendor_ring_fails_when_too_few_vendors(dataset):
    ds = amlkg.build_synthetic_dataset()
    # Drop most vendor payments so the unique-vendor count is below the floor.
    floor = TYPOLOGIES["TYP_VENDOR_RING"].constraints["min_new_vendors"]
    ds.transactions = ds.transactions[~ds.transactions.txn_id.str.startswith("TV0")].reset_index(drop=True)
    matches = _run(ds)
    assert not _matches_for(matches, "TYP_VENDOR_RING", "C009")
