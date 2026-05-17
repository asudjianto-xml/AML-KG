"""For each typology, assert that the canonical seeded example in the paper §10
fires that typology with a score above its alert threshold.

These tests are the equivalent of paper §16.2 positive-example unit tests.
"""

import pytest


SEEDED_POSITIVES = {
    "TYP_PASS_THROUGH": "C001",                # Northstar Industrial Supply
    "TYP_SHELL_CLUSTER": "C002",               # LLC A initiates the shell chain
    "TYP_CIRCULAR_FLOW": "C006",               # Meridian -> Atlas -> Riverbend -> Meridian Affiliate
    "TYP_TRADE_MISMATCH": "C007",              # Green Valley pays Orion Metals
    "TYP_PROF_INTERMEDIARY": "C008",           # Hamilton Legal escrow
    "TYP_VENDOR_RING": "C009",                 # Metro Hospital pays 43 vendors
    "TYP_MULTI_TIER_LAYERING": "C015",         # Harborview 4-hop chain
    "TYP_CORRIDOR_SHIFT": "C001",              # Northstar declared US-only
    "TYP_TREASURY_CONCENTRATION": "C011",      # Regional Franchise concentration account
    "TYP_LOAN_DIVERSION": "C012",              # Apex loan proceeds
    "TYP_HIDDEN_RELATED_PARTY": "C013",        # Sterling -> P021 -> P022 (insider link)
    "TYP_ACH_MICROSTRUCTURING": "C014",        # Oakline Staffing
}


@pytest.mark.parametrize("typology_id,expected_customer", list(SEEDED_POSITIVES.items()))
def test_typology_fires_on_seeded_positive(all_matches, typology_id, expected_customer):
    typology_matches = [m for m in all_matches if m.typology_id == typology_id]
    assert typology_matches, f"{typology_id} produced no matches on the seeded dataset"
    customers_hit = {m.customer_id for m in typology_matches}
    assert expected_customer in customers_hit, (
        f"{typology_id} fired for customers {customers_hit} but expected to include {expected_customer}"
    )
