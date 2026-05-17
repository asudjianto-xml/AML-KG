from amlkg.aggregation import aggregate_customer_risk


def test_aggregation_produces_one_row_per_customer(all_matches):
    df = aggregate_customer_risk(all_matches)
    customer_ids = [m.customer_id for m in all_matches]
    assert len(df) == len(set(customer_ids))


def test_aggregation_sorted_descending(all_matches):
    df = aggregate_customer_risk(all_matches)
    scores = df["customer_risk_score"].tolist()
    assert scores == sorted(scores, reverse=True)


def test_aggregation_within_unit_interval(all_matches):
    df = aggregate_customer_risk(all_matches)
    assert (df["customer_risk_score"] >= 0).all()
    assert (df["customer_risk_score"] <= 1).all()


def test_multi_match_customer_outranks_single_match():
    """A customer with two strong matches should outrank one with a single equally strong match."""
    from amlkg.typologies.base import MatchResult

    twin = [
        MatchResult(
            typology_id="TYP_PASS_THROUGH", typology_name="P", customer_id="C1", customer_name="C1",
            txn_ids=[], evidence_nodes=[], metrics={}, component_scores={}, weights={},
            final_score=0.80, explanation="",
        ),
        MatchResult(
            typology_id="TYP_TRADE_MISMATCH", typology_name="T", customer_id="C1", customer_name="C1",
            txn_ids=[], evidence_nodes=[], metrics={}, component_scores={}, weights={},
            final_score=0.80, explanation="",
        ),
    ]
    single = [
        MatchResult(
            typology_id="TYP_PASS_THROUGH", typology_name="P", customer_id="C2", customer_name="C2",
            txn_ids=[], evidence_nodes=[], metrics={}, component_scores={}, weights={},
            final_score=0.80, explanation="",
        ),
    ]
    df = aggregate_customer_risk(twin + single)
    c1 = df[df.customer_id == "C1"].customer_risk_score.iloc[0]
    c2 = df[df.customer_id == "C2"].customer_risk_score.iloc[0]
    assert c1 > c2
