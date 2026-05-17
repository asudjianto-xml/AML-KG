"""Build (and execute) the thin tutorial notebook for the amlkg paper.

The notebook is intentionally a thin call site — every line of logic lives in
amlkg/. Run this script to regenerate notebooks/aml_two_graph_tutorial.ipynb
with embedded outputs and figures.

    python notebooks/build_tutorial.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


HERE = Path(__file__).parent
OUT_PATH = HERE / "aml_two_graph_tutorial.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source)


def code(source: str):
    return nbf.v4.new_code_cell(source)


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [
        md(
"""# Two-Graph AML Detection: Tutorial Notebook

This notebook is a **thin call-site** for the `amlkg` library. All logic — graph
construction, typology matching, scoring, aggregation, and validation — lives in
the package. The notebook is here to show the artifacts a production system would
produce: typology graphs, matched evidence subgraphs, decomposed scores, customer
rankings, and investigator narratives.

The dataset is synthetic and seeded with every typology family enumerated in the
paper §7.2."""
        ),
        md("## 1. Setup"),
        code(
"""import warnings; warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)

import amlkg
from amlkg.entity_resolution import build_er_graph
from amlkg.reporting import (
    draw_typology, draw_match_evidence, plot_score_decomposition, plot_customer_risk,
)
from amlkg.typologies.runner import run_all_matchers, alerts_dataframe
from amlkg.validation import inject_pass_through, inject_circular_flow

print(f"amlkg version {amlkg.__version__}")
print(f"{len(amlkg.TYPOLOGIES)} typology configs available")"""
        ),
        md(
"""## 2. Build the Two Graphs

The Transaction KG holds observed evidence (customers, accounts, transactions,
counterparties, relationships). The Typology KG holds detection knowledge —
constraints and score-component weights for each suspicious activity pattern."""
        ),
        code(
"""ds = amlkg.build_synthetic_dataset()
kg = amlkg.build_transaction_kg(ds)
typology_kg = amlkg.build_typology_kg()
er_graph = build_er_graph(kg)

print(f"Transaction KG: {kg.graph.number_of_nodes()} nodes / {kg.graph.number_of_edges()} edges")
print(f"Typology KG:    {typology_kg.number_of_nodes()} nodes / {typology_kg.number_of_edges()} edges")
print(f"ER graph:       {er_graph.number_of_nodes()} entity-link nodes / {er_graph.number_of_edges()} confidence edges")"""
        ),
        md(
"""## 3. Visualize a Typology

Each typology is a small graph: a central `Typology` node connected to
`Constraint` and `ScoreComponent` children. This is the operational form of the
detection rule and what gets versioned for governance."""
        ),
        code(
"""_ = draw_typology(typology_kg, "TYP_PASS_THROUGH")"""
        ),
        md(
"""## 4. Run All 12 Matchers

A single call runs the entire detection layer. The returned `MatchResult`
objects carry decomposed scores, hard-gate audit, evidence sub-scores, and an
investigator narrative."""
        ),
        code(
"""matches = run_all_matchers(kg)
alerts = alerts_dataframe(matches)
print(f"Total alerts: {len(alerts)}")

cols = ["typology_name", "customer_name", "final_score",
        "score_structure", "score_constraints", "score_path", "score_context", "score_evidence"]
alerts[cols].head(15)"""
        ),
        md("### Coverage check: how many alerts per typology?"),
        code(
"""from collections import Counter
counts = Counter(m.typology_id for m in matches)
coverage = pd.DataFrame([
    {"typology_id": tid, "name": cfg.name, "alert_count": counts.get(tid, 0), "alert_threshold": cfg.alert_threshold}
    for tid, cfg in amlkg.TYPOLOGIES.items()
])
coverage"""
        ),
        md(
"""## 5. Anatomy of an Alert

For the top alert, render (a) the matched evidence subgraph, (b) its weighted
score decomposition, and (c) the full investigator narrative."""
        ),
        code(
"""top_match = max(matches, key=lambda m: m.final_score)
_ = draw_match_evidence(kg, top_match)"""
        ),
        code(
"""_ = plot_score_decomposition(top_match)"""
        ),
        code(
"""print(amlkg.investigator_report(kg, top_match))"""
        ),
        md(
"""## 6. Customer-Level Risk Aggregation

A customer may match multiple typologies. Per paper §9.9, we accumulate severity-
weighted scores rather than averaging — a customer with two moderate matches can
outrank one with a single strong match."""
        ),
        code(
"""customer_risk = amlkg.aggregate_customer_risk(matches)
customer_risk"""
        ),
        code(
"""_ = plot_customer_risk(customer_risk)"""
        ),
        md(
"""## 7. Validation: Synthetic Typology Injection

Inject a pass-through pattern into a customer that previously had no such pattern,
re-run detection, and verify the new alert appears with a decomposed score."""
        ),
        code(
"""ds_injected = inject_pass_through(
    ds, customer_id="C013",
    inbound_amount=4_000_000, outbound_amount=3_800_000, elapsed_days=1,
)
kg_injected = amlkg.build_transaction_kg(ds_injected)
matches_injected = run_all_matchers(kg_injected)

new_pass_through_hits = [
    m for m in matches_injected
    if m.typology_id == "TYP_PASS_THROUGH" and m.customer_id == "C013"
]
for m in new_pass_through_hits:
    print(f"INJECTED alert: {m.customer_name} -- final={m.final_score:.3f}")
    print(f"  {m.explanation}")
    print()"""
        ),
        md(
"""## 8. Summary

The detection pipeline is:

```
Suspicious Activity Typology KG
    -> 12 matcher classes with explicit hard gates and decomposed scoring
Transaction Knowledge Graph
    -> observed customer, account, transaction, counterparty, ER and relationship evidence
Matching Engine (amlkg.run_all_matchers)
    -> matched evidence subgraphs with audit trail
Scoring Engine (paper §9.3 - §9.9)
    -> structure + constraints + path + context + evidence, hard-gate filtered
Customer-Level Aggregation (paper §9.9)
    -> 1 - prod_T (1 - severity * S_T)
Investigator Workbench
    -> evidence path, score breakdown, narrative, hard-gates passed
```

Every artifact above is reproducible from this notebook plus the `amlkg` package
with no inline logic. The detection knowledge is in the typology configs
(`amlkg/config.py`); the evidence is in the transaction graph; the outputs are
audit-ready by construction.
"""
        ),
    ]
    return nb


def main() -> None:
    nb = build_notebook()
    client = NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    client.execute()
    nbf.write(nb, OUT_PATH)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
