"""Build (and execute) the geometric AML capstone notebook.

This notebook is the companion to docs/capstone_geometric_aml.md.

    python notebooks/build_geometric_capstone.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


HERE = Path(__file__).parent
OUT_PATH = HERE / "aml_geometric_capstone.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source)


def code(source: str):
    return nbf.v4.new_code_cell(source)


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [
        md(
"""# Geometric AML Investigation: Capstone Notebook

This notebook is the executable companion to the AML capstone chapter. It uses
only public `amlkg` APIs to demonstrate the implemented hybrid geometry stack:

- a broad heterogeneous geometric memory for plausibility and discovery
- a rotor flow model for circular-path composition
- a rotor ownership model for inverse contradiction"""
        ),
        md("## 1. Setup"),
        code(
"""import warnings; warnings.filterwarnings("ignore")

import pandas as pd
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 200)

import amlkg
from amlkg.typologies.runner import alerts_dataframe

print(f"amlkg version {amlkg.__version__}")"""
        ),
        md("## 2. Build the symbolic AML graph"),
        code(
"""ds = amlkg.build_synthetic_dataset()
kg = amlkg.build_transaction_kg(ds)

print(f"Customers:      {len(ds.customers)}")
print(f"Accounts:       {len(ds.accounts)}")
print(f"Counterparties: {len(ds.counterparties)}")
print(f"Transactions:   {len(ds.transactions)}")
print(f"Relationships:  {len(ds.relationships)}")
print(f"Documents:      {len(ds.documents)}")"""
        ),
        md("## 3. Train the geometry-enabled pipeline"),
        code(
"""pipeline = amlkg.build_geometry_enabled_pipeline(kg)

print("geometric_store.device =", pipeline.geometric_store.device)
print("ownership_store.device =", pipeline.ownership_store.device if pipeline.ownership_store else None)
print("rotor_flow_store.device =", pipeline.rotor_flow_store.device if pipeline.rotor_flow_store else None)"""
        ),
        md("## 4. Run AML matchers with geometric fusion"),
        code(
"""matches = pipeline.run_matchers(kg)
alerts = alerts_dataframe(matches)

print(f"Total alerts: {len(alerts)}")

cols = [
    "typology_name",
    "customer_name",
    "final_score",
    "metric_geometric_contradiction",
    "metric_path_geometric_circularity",
    "evidence_geometric_plausibility",
    "evidence_geometric_er",
]
available = [c for c in cols if c in alerts.columns]
alerts[available].head(12)"""
        ),
        md("## 5. Inspect a circular-flow alert"),
        code(
"""circular = [m for m in matches if m.typology_id == "TYP_CIRCULAR_FLOW"]
print("circular alerts =", len(circular))
if circular:
    sample = sorted(circular, key=lambda m: -m.final_score)[0]
    print(sample.explanation)
    print()
    print("metrics:")
    for k, v in sorted(sample.metrics.items()):
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")"""
        ),
        md("## 6. Inspect contradiction-heavy alerts"),
        code(
"""with_contradiction = [
    m for m in matches
    if "geometric_contradiction" in m.metrics
]

print(f"Alerts carrying contradiction metric: {len(with_contradiction)}")

rows = []
for m in sorted(with_contradiction, key=lambda x: -float(x.metrics.get("geometric_contradiction", 0.0)))[:10]:
    rows.append({
        "typology": m.typology_name,
        "customer": m.customer_name,
        "final_score": round(m.final_score, 3),
        "geometric_contradiction": round(float(m.metrics["geometric_contradiction"]), 3),
    })
pd.DataFrame(rows)"""
        ),
        md("## 7. Discovery leads"),
        code(
"""leads = pipeline.discover_leads(kg, top_k_typology=2, top_k_related=3, min_probability=0.55)
pd.DataFrame([lead.__dict__ for lead in leads[:12]])"""
        ),
        md("## 8. Baseline vs geometry benchmark"),
        code(
"""benchmark = pipeline.benchmark(kg)

pd.DataFrame(
    [
        {"run": "baseline", **benchmark.baseline},
        {"run": "geometry", **benchmark.geometry},
        {"run": "delta", **benchmark.delta},
    ]
)"""
        ),
        md(
"""## 9. Summary

This notebook demonstrates the capstone claim in executable form:

- the AML transaction graph remains symbolic and auditable
- geometry contributes calibrated plausibility, discovery, composition, and contradiction
- specialized rotor models are used only where operator diagnostics are honest
- the final artifacts are working investigation alerts, not abstract embeddings"""
        ),
    ]
    return nb


def main() -> None:
    nb = build_notebook()
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    client.execute()
    nbf.write(nb, OUT_PATH)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
