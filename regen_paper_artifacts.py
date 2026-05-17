"""Regenerate the figures and tables that paper §15 references.

Outputs:
    aml_paper_figures/fig_01_typology_kg.png
    aml_paper_figures/fig_02_evidence_subgraph.png
    aml_paper_figures/fig_03_score_decomposition.png
    aml_paper_figures/fig_04_customer_risk.png
    aml_paper_figures/alerts_top.csv     # used to rebuild the alerts table in §15
    aml_paper_figures/customer_risk.csv  # used to rebuild the customer-risk table

Run from the aml-graph/ directory.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import amlkg
from amlkg.reporting import (
    draw_match_evidence,
    draw_typology,
    plot_customer_risk,
    plot_score_decomposition,
)
from amlkg.typologies.runner import alerts_dataframe, run_all_matchers
from amlkg.validation import (
    SUSPICIOUS_GROUND_TRUTH,
    confusion_dataframe,
    customer_level_confusion,
    overall_metrics,
    per_typology_confusion,
)


OUT_DIR = Path(__file__).parent / "aml_paper_figures"
OUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    ds = amlkg.build_synthetic_dataset()
    kg = amlkg.build_transaction_kg(ds)
    typology_kg = amlkg.build_typology_kg()
    matches = run_all_matchers(kg)
    alerts = alerts_dataframe(matches)
    customer_risk = amlkg.aggregate_customer_risk(matches)
    top_match = max(matches, key=lambda m: m.final_score)

    # Figure 1 — Typology KG
    fig = draw_typology(typology_kg, "TYP_PASS_THROUGH", figsize=(11, 7), node_size=1200, font_size=8, show=False)
    fig.savefig(OUT_DIR / "fig_01_typology_kg.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2 — Evidence subgraph (use a Trade-Mismatch alert for continuity with the paper text)
    tm_match = next(
        m for m in matches if m.typology_id == "TYP_TRADE_MISMATCH" and m.customer_id == "C007"
    )
    fig = draw_match_evidence(kg, tm_match, figsize=(13, 8), node_size=900, font_size=7, show=False)
    fig.savefig(OUT_DIR / "fig_02_evidence_subgraph.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 3 — Score decomposition of the Trade-Mismatch alert
    fig = plot_score_decomposition(tm_match, show=False)
    fig.savefig(OUT_DIR / "fig_03_score_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 4 — Customer-level risk
    fig = plot_customer_risk(customer_risk, show=False)
    fig.savefig(OUT_DIR / "fig_04_customer_risk.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # CSVs used to rebuild §15 tables
    alerts_top = alerts.head(15)[["typology_name", "customer_name", "final_score",
                                  "score_structure", "score_constraints", "score_path",
                                  "score_context", "score_evidence"]]
    alerts_top.to_csv(OUT_DIR / "alerts_top.csv", index=False)
    customer_risk.to_csv(OUT_DIR / "customer_risk.csv", index=False)

    # Confusion matrix table for §15
    all_ids = kg.customers.customer_id.tolist()
    conf_df = confusion_dataframe(matches, all_ids)
    conf_df.to_csv(OUT_DIR / "confusion_matrix.csv", index=False)
    per = per_typology_confusion(matches, all_ids)
    overall = overall_metrics(per)
    cust = customer_level_confusion(matches, all_ids)
    n_suspicious = sum(1 for c in all_ids if SUSPICIOUS_GROUND_TRUTH.get(c))
    n_clean = len(all_ids) - n_suspicious

    print(f"Wrote 4 figures and 3 CSVs to {OUT_DIR}")
    print(f"\nDataset: {len(all_ids)} customers ({n_suspicious} suspicious, {n_clean} clean controls)")
    print(f"Total alerts: {len(matches)}; customers with alerts: {len(customer_risk)}")
    print(f"Top alert: {top_match.typology_name} for {top_match.customer_name} ({top_match.final_score:.3f})")
    print(f"\nConfusion: TP={overall['TP']} FP={overall['FP']} FN={overall['FN']} TN={overall['TN']}")
    print(f"  Recall = {overall['recall']:.4f}  Type II = {overall['type_II_rate']:.4f}")
    print(f"  Precision = {overall['precision']:.4f}  Type I = {overall['type_I_rate']:.4f}")


if __name__ == "__main__":
    main()
