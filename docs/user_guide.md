# amlkg — User Guide

This guide walks you from install through a complete alert run on the
synthetic dataset, then explains how to plug in your own data and tune the
pipeline. For architecture and design rationale see
[`technical.md`](technical.md); for a function-by-function reference see
[`api.md`](api.md).

---

## 1. Install

```bash
pip install -e .
```

Dependencies: `numpy`, `pandas`, `networkx`, `matplotlib`, `scikit-learn`.

Verify:

```python
import amlkg
print(amlkg.__version__)
print(f"{len(amlkg.TYPOLOGIES)} typologies registered")
```

---

## 2. Three-minute tour

```python
import amlkg
from amlkg.typologies.runner import run_all_matchers, alerts_dataframe

ds = amlkg.build_synthetic_dataset()        # SyntheticDataset
kg = amlkg.build_transaction_kg(ds)         # TransactionKG
matches = run_all_matchers(kg)              # List[MatchResult]
alerts = alerts_dataframe(matches)
print(alerts.head(10))
```

That produces ~31 alerts on the seeded synthetic data, each with a final
score, component decomposition, evidence subgraph, and human-readable
explanation.

### 2.1 Geometry-enabled tour

When the optional `kge` package is available, you can train the full
geometry-enabled stack in one call:

```python
from amlkg import build_geometry_enabled_pipeline

pipeline = build_geometry_enabled_pipeline(kg)
matches = pipeline.run_matchers(kg)
leads = pipeline.discover_leads(kg)
benchmark = pipeline.benchmark(kg)
```

This builds:

1. a broad KGE mixture store for heterogeneous AML relations
2. a calibration suite for converting raw geometric scores to probabilities
3. a rotor-style flow store for circular-flow composition
4. a rotor-style ownership store for inverse contradiction on account control

The resulting alerts surface geometric fields directly in `MatchResult` rows
and investigator narratives. On the synthetic tutorial data, the current
geometry-enabled path preserved customer recall while reducing one false
positive customer relative to the baseline run.

---

## 3. Working with `SyntheticDataset` and `TransactionKG`

### 3.1 What's in the dataset

```python
ds = amlkg.build_synthetic_dataset(include_controls=True)
ds.customers       # 28 customer rows
ds.accounts        # 28 account rows
ds.counterparties  # 50 counterparty rows
ds.transactions    # 354 transaction rows
ds.relationships   # 30+ entity-link relationships
ds.documents       # 37 document rows linked to transactions
```

Set `include_controls=False` to recover only the designed-suspicious
seed (15 customers, 26 counterparties) — useful for isolated debugging.

### 3.2 Inspecting the KG

```python
kg = amlkg.build_transaction_kg(ds)

kg.graph                       # networkx.MultiDiGraph
kg.customer_name["C001"]       # "Northstar Industrial Supply LLC"
kg.cp_country["P002"]          # "HighRiskLand"
kg.cp_risk["P002"]             # 0.87
kg.customer_naics["C201"]      # "424990"
kg.customer_expected_naics["C201"]   # "31,32,33"
kg.txn_documents["X201_01"]    # list of doc records linked to that txn
```

These cached maps are how matchers access typed attributes without
re-traversing the graph on every call.

### 3.3 Plugging in real data

The library is dataset-shape agnostic. To use your own data:

1. Build six DataFrames with the columns documented in
   [`technical.md` § 6.1](technical.md#61-syntheticdataset).
2. Wrap them in a `SyntheticDataset(...)` (the name is historical — any
   dataset works).
3. Call `build_transaction_kg(ds)` and proceed.

You only need columns the matchers actually read. Extras are preserved on
the graph nodes as attributes and surface in `evidence_nodes`.

---

## 4. Running matchers

### 4.1 The convenience runner

```python
from amlkg.typologies.runner import run_all_matchers, alerts_dataframe

# KG-native engine (default)
matches = run_all_matchers(kg)

# Legacy imperative matchers (for regression comparison)
matches_imperative = run_all_matchers(kg, use_kg_engine=False)

alerts = alerts_dataframe(matches)         # pd.DataFrame ranked by final_score
```

### 4.2 Running one matcher

```python
from amlkg.typologies.trade_mismatch import TradeMismatchMatcher
from amlkg.entity_resolution import build_er_graph

er = build_er_graph(kg)
matcher = TradeMismatchMatcher(er_graph=er)
results = matcher.match(kg)
```

Sharing one ER graph across matchers avoids re-running entity resolution
per matcher.

### 4.3 Reading a `MatchResult`

```python
m = matches[0]

m.typology_id           # "TYP_TRADE_MISMATCH"
m.typology_name         # "Trade-Based Business Mismatch"
m.customer_id           # "C001"
m.customer_name         # "Northstar Industrial Supply LLC"
m.txn_ids               # ["T002"]
m.evidence_nodes        # ["Customer:C001", "Account:A001", "Transaction:T002", "Counterparty:P002"]
m.component_scores      # {"structure": ..., "constraints": ..., "path": ..., "context": ..., "evidence": ...}
m.weights               # weights this typology applied to those components
m.final_score           # 0.856
m.calibrated_score      # None until you fit and apply a calibrator
m.metrics               # matcher-specific named metrics surfaced for audit
m.evidence_subscores    # {"er": ..., "completeness": ..., "source": ..., "document": ..., "temporal": ...}
m.hard_gates_passed     # list of named gates this candidate satisfied
m.explanation           # one-paragraph human-readable narrative
```

`m.as_row()` returns a flat dict suitable for DataFrame construction; that's
what `alerts_dataframe` uses internally.

---

## 5. Customer-level aggregation

A customer may match multiple typologies. The per-customer score
accumulates them:

```python
from amlkg.aggregation import aggregate_customer_risk

rolled = aggregate_customer_risk(matches)
print(rolled.head())
```

`S_customer = 1 - prod_T (1 - pi_T * S_T)` where `pi_T` is the typology's
declared `severity`. This gives a single ranking suitable for routing to
the alert queue.

---

## 6. Calibration workflow

Raw final scores are severity, not probabilities. The calibration suite
turns them into per-typology calibrated probabilities.

### 6.1 Fit

```python
from amlkg.entity_resolution import build_er_graph
from amlkg.typologies.runner import build_matchers
from amlkg.calibration import MatcherCalibrationSuite, collect_labeled_samples
from amlkg.validation.ground_truth import is_positive

er = build_er_graph(kg)
matchers = build_matchers(er_graph=er)

# 1. Collect labeled candidates by relaxing the alert threshold
samples = collect_labeled_samples(matchers, kg, is_positive, threshold_override=0.0)

# 2. Fit Platt or isotonic
suite = MatcherCalibrationSuite(method="platt").fit(samples)

# Optional: inspect which typologies got their own calibrator vs the fallback
for tid, status in suite.coverage().items():
    print(f"  {tid}: {status}")
```

The threshold-override surfaces sub-threshold candidates — the matchers
*considered* these and rejected them. They become labeled negatives
against ground truth.

### 6.2 Apply

```python
alerts = []
for m in matchers:
    for r in m.match(kg):
        r.calibrated_score = suite.predict_proba(r.typology_id, r.final_score)
        alerts.append(r)

df = alerts_dataframe(alerts).sort_values("calibrated_score", ascending=False)
```

`predict_proba` routes to the per-typology calibrator when one is fit,
else to the global fallback, else returns 0.5.

### 6.3 Choosing Platt vs isotonic

| Method | When |
|---|---|
| `platt` (default) | Default choice. Parametric logistic; needs ≥2 positives and ≥2 negatives per typology. Robust on small label sets. |
| `isotonic` | More flexible (non-parametric monotone step function). Better on rich score distributions but overfits on small labelled sets. |

You can also use `select_calibrator(method)` to instantiate a single
calibrator if you want to roll your own per-typology bookkeeping.

### 6.4 Production: where do labels come from?

In production, labels come from one of:

- **SAR outcomes** — was this alert eventually filed as a Suspicious
  Activity Report?
- **Investigator dispositions** — TP / FP / inconclusive resolutions
  recorded in the case management system
- **Backtesting harness** — `amlkg.validation.injection` for synthetic
  pattern injection

You provide them as a callable `label_fn(customer_id, typology_id) -> bool`
to `collect_labeled_samples`.

---

## 7. Customizing scoring

### 7.1 Typology weights

Each typology's weights live in `amlkg.config.TYPOLOGIES`:

```python
from amlkg.config import get_typology
cfg = get_typology("TYP_TRADE_MISMATCH")
cfg.weights        # {'structure': 0.15, 'constraints': 0.25, ...}
cfg.path_weights   # {'amount': 0.10, 'time': 0.10, ...}
cfg.alert_threshold
```

`TypologyConfig` is a frozen dataclass — to change weights at runtime,
either edit `config.py` or build a new config with
`dataclasses.replace(cfg, weights=..., alert_threshold=...)` and inject
it. Validation: component weights and path weights each must sum to 1.

### 7.2 Adding a document type

Edit `_DOC_TYPE_WEIGHTS` in `amlkg/scoring/evidence.py`:

```python
_DOC_TYPE_WEIGHTS = {
    ...,
    "letter_of_credit": 0.92,
}
```

Then attach `doc_type="letter_of_credit"` rows in the documents
DataFrame and they automatically participate in the saturating
`1 - prod(1 - w_i)` aggregation.

### 7.3 Adding a source-system rating

Edit `SOURCE_RELIABILITY` in `amlkg/source_reliability.py`:

```python
SOURCE_RELIABILITY["my_internal_feed"] = 0.93
```

Then tag matching transactions with `source_system="my_internal_feed"`.

### 7.4 Adding a PSI feature

In `amlkg/scoring/context.py`, extend `_customer_outbound_features` to
derive your new column, then add it to `customer_history_psi`:

```python
out = {
    "log_amount": psi_numeric(...),
    "dst_country": psi_categorical(...),
    "channel": psi_categorical(...),
    "dst_naics2": psi_categorical(...),
    "your_new_feature": psi_categorical(baseline["your_col"], current["your_col"]),
}
```

---

## 8. Reporting and visualization

### 8.1 Investigator narrative

```python
from amlkg.reporting import investigator_report

print(investigator_report(kg, matches[0]))
```

Produces a multi-paragraph narrative with the matched typology, evidence
subgraph summary, component decomposition, and key metrics.

### 8.2 Graph viz

```python
from amlkg.reporting import (
    draw_typology, draw_match_evidence,
    plot_score_decomposition, plot_customer_risk,
)

draw_match_evidence(kg, matches[0])                  # evidence subgraph
plot_score_decomposition(matches[0])                 # bar chart of component scores
plot_customer_risk(aggregate_customer_risk(matches)) # ranked customer chart
```

Every viz returns the matplotlib `Figure` so you can save with
`fig.savefig(...)` or further customize.

---

## 9. Validation

### 9.1 Ground truth and confusion matrix

```python
from amlkg.validation import (
    SUSPICIOUS_GROUND_TRUTH, is_positive,
    per_typology_confusion, customer_level_confusion,
    overall_metrics,
)

per_typ = per_typology_confusion(matches)
overall = overall_metrics(matches)
```

`overall_metrics` returns precision, recall, F1 at the (customer,
typology) granularity. `per_typology_confusion` breaks it out per
typology so you can see which matchers are over- or under-firing.

### 9.2 Synthetic injection

```python
from amlkg.validation import inject_pass_through

ds2 = inject_pass_through(ds, customer_id="C100", inbound_amount=4_000_000)
kg2 = amlkg.build_transaction_kg(ds2)
matches2 = run_all_matchers(kg2)
```

Returns a new `SyntheticDataset` (the input is not mutated) with an
injected pass-through pattern. Useful for verifying matcher coverage on
borderline cases.

---

## 10. End-to-end script

Putting it all together:

```python
import amlkg
from amlkg.entity_resolution import build_er_graph
from amlkg.typologies.runner import build_matchers, alerts_dataframe
from amlkg.calibration import MatcherCalibrationSuite, collect_labeled_samples
from amlkg.aggregation import aggregate_customer_risk
from amlkg.validation.ground_truth import is_positive

# 1. Data + graphs
ds = amlkg.build_synthetic_dataset()
kg = amlkg.build_transaction_kg(ds)
er = build_er_graph(kg)
matchers = build_matchers(er_graph=er)

# 2. Calibrate
samples = collect_labeled_samples(matchers, kg, is_positive, threshold_override=0.0)
suite = MatcherCalibrationSuite(method="platt").fit(samples)

# 3. Run at production thresholds, apply calibrated scores
alerts = []
for m in matchers:
    for r in m.match(kg):
        r.calibrated_score = suite.predict_proba(r.typology_id, r.final_score)
        alerts.append(r)

# 4. Customer-level rollup
ranked = aggregate_customer_risk(alerts)
print(ranked.head(20))

# 5. Inspect a top alert
top = sorted(alerts, key=lambda a: -a.calibrated_score)[0]
print(top.explanation)
```

---

## 11. Tutorials

The notebooks under `notebooks/` are the canonical worked examples:

| Notebook | Topic |
|---|---|
| `aml_two_graph_tutorial.ipynb` | Introductory tour: build graphs, run matchers, anatomy of an alert, customer aggregation, injection validation. |
| `advanced_scoring_tutorial.ipynb` | NAICS industry mismatch, real document support, source reliability, history PSI, calibration with reliability diagram and end-to-end ranked alerts. |
| `aml_geometric_capstone.ipynb` | Capstone AML case study: geometry-enabled pipeline, contradiction and circularity signals, discovery leads, and baseline-vs-geometry benchmark. |

Each notebook is regenerated by its corresponding `build_*.py` script
under `notebooks/`. Re-run after library changes to refresh embedded
outputs and figures.

---

## 12. FAQ

**Why two matcher paths (imperative + KG-native)?**

The imperative path was written first as a clean procedural reference.
The KG-native path expresses each typology as a declarative graph
pattern + constraints + scoring spec, executed by a generic
`DetectionEngine`. Both use the same scoring helpers so they should
agree on shared candidates. The KG path is the long-term direction;
the imperative path is retained for ad-hoc patterns (sliding window
treasury concentration, ACH microstructuring) that don't fit a fixed
subgraph.

**Why does `customer_history_change_score` return 0.5 instead of 0 for thin-history customers?**

Returning 0.0 would mean "verified stable" — which we haven't verified.
0.5 is "unknown", which matches the upstream `history_change_score`
contract.

**Why is `calibrated_score` ≈ 1.0 for every alert on the synthetic data?**

Because the synthetic data has a clean separation: TP scores in [0.66,
0.91], FP scores in [0.50, 0.58], with a gap of +0.08. The calibrator
faithfully reflects this. In production with overlapping score
distributions the calibrator does more work; here it confirms the
upstream scoring is producing well-separated raw scores.

**Can I disable a typology?**

Yes — exclude it from `build_matchers()` by editing `MATCHER_CLASSES`
in `amlkg/typologies/runner.py`, or build your own matcher list.

**Where do the typology weights come from?**

The values in `amlkg/config.py` are calibrated by hand to the
designed-suspicious synthetic dataset. For a production deployment
you'd re-tune them against your labelled-outcomes dataset using
calibration metrics (Brier, log-loss, AUC-PR per typology).
