"""Build (and execute) the advanced scoring tutorial for the amlkg library.

Covers Phases J-N: NAICS-based industry mismatch, real document support, per-source
reliability ratings, history-change PSI, and Platt/isotonic calibration of final
scores. Each section explains the motivation, runs the library, and visualizes
what the new signal contributes.

    python notebooks/build_advanced_tutorial.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient


HERE = Path(__file__).parent
OUT_PATH = HERE / "advanced_scoring_tutorial.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source)


def code(source: str):
    return nbf.v4.new_code_cell(source)


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [
        md(
"""# Advanced Scoring: NAICS, Documents, Reliability, PSI, Calibration

This tutorial walks through five extensions to the core `amlkg` scoring pipeline:

| Section | Topic | Sub-score affected |
|---|---|---|
| 1 | NAICS-based industry mismatch | `S_kyc-inc` (via context) |
| 2 | Real document support | `S_doc` (in evidence) |
| 3 | Per-source reliability ratings | `S_source` (in evidence) |
| 4 | History-change PSI | `S_history` (in context) |
| 5 | Platt / isotonic calibration | post-processing of final score |
| 6 | End-to-end pipeline | raw + calibrated alerts |

Each section explains the motivation, runs the relevant library code, and
visualizes the contribution. The base notebook
[`aml_two_graph_tutorial.ipynb`](aml_two_graph_tutorial.ipynb) covers the core
matchers — this notebook assumes you've seen those.
"""
        ),

        md("## 0. Setup"),
        code(
"""import warnings; warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 180)

import amlkg
from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.graph.transaction import build_transaction_kg

ds = build_synthetic_dataset()
kg = build_transaction_kg(ds)

print(f"amlkg version {amlkg.__version__}")
print(f"Dataset: {len(ds.customers)} customers, {len(ds.counterparties)} counterparties, "
      f"{len(ds.transactions)} transactions, {len(ds.documents)} documents")"""
        ),

        # ---------- Section 1: NAICS ----------
        md(
"""## 1. NAICS-Based Industry Mismatch

The original `industry_mismatch` score was a keyword heuristic over free-text
industry labels. It flagged "metals" payments by a "food" customer as
suspicious — but it had no way to tell that a "consumer goods importer" paying
a "consumer goods manufacturer" in a declared supply chain is *not* a mismatch.

NAICS (North American Industry Classification System) gives us hierarchical
codes: `424990` (other miscellaneous nondurable goods merchant wholesalers)
shares the same 2-digit sector `42` with `425120` (wholesale trade agents) but
diverges at the 3-digit subsector. Customer records now carry a `naics` field
and an `expected_counterparty_naics` field declaring which NAICS prefixes the
customer routinely transacts with."""
        ),
        code(
"""from amlkg.naics import naics_compatibility, naics_industry_mismatch

# Build a small compatibility heatmap over the NAICS codes used in the dataset.
sample_codes = ["424990", "339999", "425120", "423510", "424410", "311920", "236220", "238990"]
H = np.zeros((len(sample_codes), len(sample_codes)))
for i, a in enumerate(sample_codes):
    for j, b in enumerate(sample_codes):
        H[i, j] = naics_compatibility(a, b)

fig, ax = plt.subplots(figsize=(7, 5.5))
im = ax.imshow(H, cmap="YlGnBu", vmin=0, vmax=1)
ax.set_xticks(range(len(sample_codes))); ax.set_yticks(range(len(sample_codes)))
ax.set_xticklabels(sample_codes, rotation=45, ha="right"); ax.set_yticklabels(sample_codes)
for i in range(len(sample_codes)):
    for j in range(len(sample_codes)):
        ax.text(j, i, f"{H[i,j]:.2f}", ha="center", va="center",
                color="white" if H[i,j] > 0.55 else "black", fontsize=8)
ax.set_title("NAICS hierarchical compatibility (1.0 = identical, 0.10 = different sector)")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
plt.show()"""
        ),
        md(
"""Same code → 1.0. Same 2-digit sector → 0.40. Different sectors → 0.10. The
helper `naics_industry_mismatch(cust, cp, expected_prefixes)` returns 0 when
the counterparty NAICS matches any declared expected prefix, otherwise
`1 - compatibility(cust, cp)`."""
        ),
        code(
"""from amlkg.scoring.context import kg_industry_mismatch

probes = [
    ("C201", "P210", "Pacific Rim → Yangtze Consumer Goods (declared supply chain)"),
    ("C006", "P017", "Meridian → Construction Contractor (declared subcontractor)"),
    ("C015", "P023", "Harborview Importers → China Supplier (declared mfg)"),
    ("C007", "P007", "Green Valley Food → Orion Metals (cross-sector, no declaration)"),
    ("C001", "P002", "Northstar Industrial → Baltic Trade Services (cross-subsector)"),
    ("C015", "P012", "Harborview Importers → Offshore Trading (not in declared 31/32/33)"),
]
rows = []
for cust, cp, label in probes:
    rows.append({
        "case": label,
        "customer_naics": kg.customer_naics.get(cust),
        "cp_naics": kg.cp_naics.get(cp),
        "expected_prefixes": kg.customer_expected_naics.get(cust),
        "industry_mismatch": kg_industry_mismatch(kg, cust, cp, ""),
    })
pd.DataFrame(rows)"""
        ),
        md(
"""**Reading the table:**
- C201 paying P210 → 0.00. Counterparty NAICS `339999` matches the declared
  `33` prefix → no mismatch. This is the key fix for the importer false
  positive.
- C006 → P017 → 0.00. Construction prime contractor paying a specialty trade
  contractor matches the declared `238` prefix.
- C007 → P007 → 0.60. Food distributor paying a metals trader: same NAICS
  sector `42` but different subsector. The score reflects the real
  cross-industry distance.
- C015 → P012 → 0.60. Importer paying an offshore *trading* company (NAICS `42`,
  not `31/32/33` manufacturing). The declaration doesn't cover this, so the
  mismatch correctly stays elevated."""
        ),

        # ---------- Section 2: Documents ----------
        md(
"""## 2. Real Document Support

The original `document_support_score` looked for keywords like "invoice" or
"bill of lading" inside the transaction narrative. That penalized generic
"settlement" wires but rewarded anyone who *typed* "invoice" in the narrative,
even with no actual invoice on file.

The Documents table now models the real artifact: each row is a doc with type
(`invoice`, `bill_of_lading`, `customs_declaration`, `contract`,
`escrow_agreement`, `loan_agreement`, `purchase_order`) and a `txn_id` link.
The score reads per-type weights and combines multiple documents with
`1 - prod(1 - w_i)` so corroborating docs saturate toward 1.0."""
        ),
        code(
"""from amlkg.scoring.evidence import document_support_score, _DOC_TYPE_WEIGHTS

print("Per-type evidentiary weights:")
for t, w in sorted(_DOC_TYPE_WEIGHTS.items(), key=lambda x: -x[1]):
    print(f"  {t:22s} {w:.2f}")"""
        ),
        code(
"""# Compare doc support on a designed-suspicious case, a legit importer, an escrow chain, and a manufacturing supply contract.
sample_txns = ["T002", "T011", "T009", "X201_01", "X200_01", "X103_01", "T022"]
rows = []
for tid in sample_txns:
    txn = ds.transactions[ds.transactions.txn_id == tid].iloc[0]
    docs = kg.txn_documents.get(tid, [])
    rows.append({
        "txn_id": tid,
        "narrative": txn.narrative,
        "channel": txn.channel,
        "documents": ", ".join(d["doc_type"] for d in docs) or "(none)",
        "doc_support": round(document_support_score(kg, [tid]), 3),
    })
pd.DataFrame(rows)"""
        ),
        code(
"""# Visualize the contribution: bars of doc_support for each sample, colored by whether the txn is in the suspicious vs control set.
suspicious_ids = {"T002", "T011", "T009", "T022"}
fig, ax = plt.subplots(figsize=(8, 4))
labels = [r["txn_id"] for r in rows]
values = [r["doc_support"] for r in rows]
colors = ["#d62728" if t in suspicious_ids else "#2ca02c" for t in labels]
bars = ax.bar(labels, values, color=colors, edgecolor="black")
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
ax.set_ylim(0, 1.1)
ax.set_ylabel("document_support score")
ax.set_title("Document support: suspicious wires (red) vs legitimate flows (green)")
ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.7, label="neutral 0.50")
ax.legend(loc="upper right")
fig.tight_layout()
plt.show()"""
        ),
        md(
"""C201's importer wire scores 0.999 because four corroborating docs are
filed (PO + BOL + customs + invoice). The loan disbursement T022 scores
0.90 — one loan agreement. The suspicious wires T002/T011 with generic
"services" / "settlement" narratives score 0.30 because no doc is filed
*and* the narrative is generic. T009 sits at 0.50 — the narrative claims
"invoice 8831" but no actual invoice document is on file (the classic
forged-invoice pattern)."""
        ),

        # ---------- Section 3: Source Reliability ----------
        md(
"""## 3. Per-Source Reliability Ratings

Transactions arrive from many feeds: the core ledger, SWIFT/Fedwire, ACH,
branch capture, vendor invoice systems. Each has a different data-quality
profile. The original `source_reliability_score` returned 0.9 for everything;
it now reads from a per-source rating table and reports the actual quality of
the upstream feed."""
        ),
        code(
"""from amlkg.source_reliability import SOURCE_RELIABILITY

# Plot the rating table
fig, ax = plt.subplots(figsize=(8, 4))
items = sorted(SOURCE_RELIABILITY.items(), key=lambda x: x[1])
ax.barh([k for k, _ in items], [v for _, v in items], color="#4a7ab8", edgecolor="black")
ax.set_xlim(0, 1)
ax.set_xlabel("reliability rating")
ax.set_title("Per-source reliability table (amlkg.source_reliability)")
for i, (_, v) in enumerate(items):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
fig.tight_layout()
plt.show()"""
        ),
        code(
"""# Distribution of source_system in the synthetic dataset
dist = ds.transactions["source_system"].value_counts()
fig, ax = plt.subplots(figsize=(7, 3.5))
dist.plot(kind="bar", ax=ax, color="#4a7ab8", edgecolor="black")
for i, v in enumerate(dist.values):
    ax.text(i, v + 5, str(v), ha="center", fontsize=9)
ax.set_ylabel("# transactions")
ax.set_title(f"Source-system mix across {len(ds.transactions)} txns")
plt.xticks(rotation=20, ha="right")
fig.tight_layout()
plt.show()"""
        ),
        md(
"""Wire and ACH carry the majority. The `external_feed` rows are the
vendor-ring intake (`TV*` txns) — those flow into the bank's AP system
rather than the wire/ACH networks, and their lower 0.65 reliability rating
shows up in the vendor-ring alert's `S_source` sub-score."""
        ),

        # ---------- Section 4: History PSI ----------
        md(
"""## 4. History-Change PSI

The Population Stability Index measures how much a feature's distribution has
shifted between two windows. For a customer's outbound flow, we compute PSI on:

- `log_amount` (numeric, quantile-binned)
- `dst_country` (categorical)
- `channel` (categorical)
- `dst_naics2` (categorical, NAICS 2-digit)

The composite is the max across features. Customers without enough history
(< 10 outbound txns) return neutral 0.5 — we do not silently claim stability
we haven't measured."""
        ),
        code(
"""from amlkg.scoring.context import (
    _customer_outbound_features, customer_history_psi, customer_history_change_score,
)

# Show PSI for every customer with sufficient history (>= 10 outbound txns)
rows = []
for cust in ds.customers.customer_id:
    df = _customer_outbound_features(kg, cust)
    if len(df) >= 10:
        s = customer_history_psi(kg, cust)
        rows.append({
            "customer_id": cust,
            "name": kg.customer_name.get(cust, "")[:32],
            "n_outbound": len(df),
            "psi_log_amount": round(s["log_amount"], 3),
            "psi_dst_country": round(s["dst_country"], 3),
            "psi_channel": round(s["channel"], 3),
            "psi_dst_naics2": round(s["dst_naics2"], 3),
            "composite_psi": round(s["_composite"], 3),
            "history_change_score": round(customer_history_change_score(kg, cust), 3),
        })
pd.DataFrame(rows)"""
        ),
        code(
"""# Visualize log_amount distribution for C009 across baseline / current windows
df = _customer_outbound_features(kg, "C009")
median_date = df["date"].median()
baseline = df[df["date"] <= median_date]
current = df[df["date"] > median_date]

fig, ax = plt.subplots(figsize=(8, 4))
bins = np.linspace(np.log10(df["amount"]).min(), np.log10(df["amount"]).max(), 20)
ax.hist(np.log10(baseline["amount"]), bins=bins, alpha=0.6, label=f"baseline (n={len(baseline)})", color="#2ca02c", edgecolor="black")
ax.hist(np.log10(current["amount"]), bins=bins, alpha=0.6, label=f"current (n={len(current)})", color="#d62728", edgecolor="black")
ax.set_xlabel("log10(amount)")
ax.set_ylabel("# transactions")
ax.set_title(f"C009 (Metro Hospital): outbound log-amount distribution before vs after median date {median_date.date()}")
ax.legend()
fig.tight_layout()
plt.show()"""
        ),
        md(
"""For C009, the log_amount distribution drifts slightly in the second half
(PSI ≈ 0.22, just under the 0.25 "major shift" threshold). Country and
channel stay flat because every vendor-ring txn is a domestic ACH.

In production with months of data per customer, PSI is the workhorse
signal for "this customer is doing something new." On a synthetic dataset
with sparse history per customer, it correctly reports "insufficient
evidence" most of the time."""
        ),

        # ---------- Section 5: Calibration ----------
        md(
"""## 5. Calibration — Platt and Isotonic

Raw matcher scores are in [0, 1] but they're not probabilities. Two alerts
both scoring 0.82 under different typologies do not have the same precision.

`MatcherCalibrationSuite` fits a per-typology calibrator (with a global
fallback for typologies that don't have enough labeled samples). The helper
`collect_labeled_samples` temporarily relaxes the alert threshold so the
matchers surface sub-threshold candidates — those become labeled negatives
against ground truth."""
        ),
        code(
"""from amlkg.typologies.runner import build_matchers
from amlkg.entity_resolution import build_er_graph
from amlkg.calibration import MatcherCalibrationSuite, collect_labeled_samples
from amlkg.validation.ground_truth import is_positive

er = build_er_graph(kg)
matchers = build_matchers(er_graph=er)

samples = collect_labeled_samples(matchers, kg, is_positive, threshold_override=0.0)
n_pos = sum(1 for _,_,y in samples if y)
n_neg = len(samples) - n_pos
print(f"Collected {len(samples)} labeled candidates: {n_pos} TP, {n_neg} FP")

suite_platt = MatcherCalibrationSuite(method="platt").fit(samples)
suite_iso = MatcherCalibrationSuite(method="isotonic").fit(samples)

import math
def metrics(suite):
    eps = 1e-12
    brier = sum((suite.predict_proba(t, s) - y)**2 for t, s, y in samples) / len(samples)
    ll = -sum((y * math.log(max(eps, suite.predict_proba(t, s)))
              + (1-y) * math.log(max(eps, 1 - suite.predict_proba(t, s)))) for t, s, y in samples) / len(samples)
    return brier, ll

bp, lp = metrics(suite_platt)
bi, li = metrics(suite_iso)
print(f"Platt    — Brier={bp:.4f}  LogLoss={lp:.4f}")
print(f"Isotonic — Brier={bi:.4f}  LogLoss={li:.4f}")"""
        ),
        code(
"""# Raw vs calibrated, colored by ground truth
fig, ax = plt.subplots(figsize=(7.5, 5))
xs = np.array([s for _, s, _ in samples])
ys_platt = np.array([suite_platt.predict_proba(t, s) for t, s, _ in samples])
ys_iso = np.array([suite_iso.predict_proba(t, s) for t, s, _ in samples])
labels = np.array([y for _, _, y in samples])

ax.scatter(xs[labels == 1], ys_platt[labels == 1], color="#d62728", marker="o", s=60,
           edgecolor="black", linewidth=0.5, label="Platt — TP", alpha=0.9)
ax.scatter(xs[labels == 0], ys_platt[labels == 0], color="#d62728", marker="x", s=60,
           label="Platt — FP")
ax.scatter(xs[labels == 1], ys_iso[labels == 1], color="#1f77b4", marker="o", s=60,
           edgecolor="black", linewidth=0.5, label="Isotonic — TP", alpha=0.5)
ax.scatter(xs[labels == 0], ys_iso[labels == 0], color="#1f77b4", marker="x", s=60,
           label="Isotonic — FP")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.5, alpha=0.5, label="identity")
ax.set_xlabel("raw final_score")
ax.set_ylabel("calibrated probability")
ax.set_title("Raw vs calibrated score (sub-threshold candidates included)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(loc="lower right", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()"""
        ),
        md(
"""The score distributions are cleanly separable here: every TP is above 0.65
and every FP is below 0.58, with no overlap. Both calibrators map the TP
cluster to ≈1.0 and the FP cluster to ≈0. In production with overlapping
distributions, calibration becomes the load-bearing transformation; here
it confirms that the upstream architecture is already producing
well-separated raw scores.

**Reliability diagram** — how close are predicted probabilities to the
observed fraction of positives in each bin:"""
        ),
        code(
"""def reliability_diagram(ax, suite, samples, label, color):
    probs = np.array([suite.predict_proba(t, s) for t, s, _ in samples])
    labels = np.array([y for _, _, y in samples])
    bins = np.linspace(0, 1, 6)
    mean_pred = []; mean_obs = []; counts = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi) if hi < 1.0 else (probs >= lo) & (probs <= hi)
        if mask.sum() == 0:
            continue
        mean_pred.append(probs[mask].mean())
        mean_obs.append(labels[mask].mean())
        counts.append(int(mask.sum()))
    ax.plot(mean_pred, mean_obs, "o-", color=color, label=label, markersize=8)
    for x, y, n in zip(mean_pred, mean_obs, counts):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8, color=color)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect calibration")
reliability_diagram(ax, suite_platt, samples, "Platt", "#d62728")
reliability_diagram(ax, suite_iso, samples, "Isotonic", "#1f77b4")
ax.set_xlabel("mean predicted probability")
ax.set_ylabel("observed fraction of positives")
ax.set_title("Reliability diagram (training fit)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()"""
        ),

        # ---------- Section 6: End-to-end ----------
        md(
"""## 6. End-to-End Pipeline

Stitch it all together: fit the calibrator on labeled candidates, run
matchers at production thresholds, attach calibrated scores to each
`MatchResult`, and rank."""
        ),
        code(
"""# Fresh matcher list at production thresholds
alerts = []
for m in matchers:
    for r in m.match(kg):
        r.calibrated_score = suite_platt.predict_proba(r.typology_id, r.final_score)
        alerts.append(r)

# Build the ranked alert table
rows = []
for r in alerts:
    rows.append({
        "typology_id": r.typology_id,
        "customer_id": r.customer_id,
        "customer_name": r.customer_name[:32],
        "final_score": round(r.final_score, 3),
        "calibrated_score": round(r.calibrated_score, 3),
        "ground_truth": "TP" if is_positive(r.customer_id, r.typology_id) else "FP",
    })
alerts_df = pd.DataFrame(rows).sort_values("calibrated_score", ascending=False).reset_index(drop=True)
alerts_df"""
        ),
        code(
"""# Precision / recall against ground truth
from amlkg.validation.ground_truth import SUSPICIOUS_GROUND_TRUTH
firing_pairs = set((r.customer_id, r.typology_id) for r in alerts)
tp = sum(1 for r in alerts if is_positive(r.customer_id, r.typology_id))
fp = len(alerts) - tp
fn = sum(1 for c, typs in SUSPICIOUS_GROUND_TRUTH.items() for t in typs if (c, t) not in firing_pairs)

print(f"Alerts fired: {len(alerts)}  ({tp} TP, {fp} FP)")
print(f"False negatives: {fn}  (expected (customer, typology) pairs that did not fire)")
print(f"Precision: {tp / max(tp + fp, 1):.3f}")
print(f"Recall:    {tp / max(tp + fn, 1):.3f}")"""
        ),
        code(
"""# Customer-level rollup: how many typologies each suspicious customer triggered
roll = (
    alerts_df.groupby("customer_id")
    .agg(n_alerts=("typology_id", "count"), top_calib=("calibrated_score", "max"))
    .sort_values("top_calib", ascending=False)
)
fig, ax = plt.subplots(figsize=(9, 4))
roll["n_alerts"].plot(kind="bar", ax=ax, color="#4a7ab8", edgecolor="black")
ax.set_ylabel("# alerts")
ax.set_title("Alerts per customer (production thresholds)")
for i, v in enumerate(roll["n_alerts"].values):
    ax.text(i, v + 0.05, str(v), ha="center", fontsize=9)
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
plt.show()"""
        ),

        md(
"""## Summary

The five extensions in this notebook each map cleanly to a sub-score in the
paper's decomposition:

- **NAICS** sharpens `S_kyc-inc.industry` by replacing keyword guessing with
  hierarchical ontology + declared supply chains. The Pacific Rim importer
  false positive goes away cleanly.
- **Documents** replaces narrative keyword search in `S_doc` with actual
  document linkage. Forged-invoice patterns (narrative claims invoice but no
  doc filed) no longer get a free pass.
- **Source reliability** turns `S_source` into a real lookup against a
  ratings table — vendor-feed intake is correctly penalized.
- **PSI** gives `S_history` a real signal where the data supports it, and
  honestly returns neutral when it doesn't.
- **Calibration** transforms raw severity to interpretable probability;
  the suite handles per-typology fits with global fallback for sparse
  typologies.

All five plug into the matchers without changing their structure — the
helpers are called from `context_score` and `evidence_score` and ride through
the existing five-component aggregation."""
        ),
    ]
    return nb


def main() -> None:
    nb = build_notebook()
    nbf.write(nb, OUT_PATH)
    print(f"wrote {OUT_PATH} (unexecuted, {len(nb.cells)} cells)")
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(HERE)}})
    client.execute()
    nbf.write(nb, OUT_PATH)
    print(f"executed {OUT_PATH}")


if __name__ == "__main__":
    main()
