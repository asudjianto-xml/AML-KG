# amlkg — Technical Document

This document describes the design and architecture of `amlkg`, a two-graph
knowledge-graph AML detection library for commercial banking. It targets
engineers and quantitative analysts who need to understand how the library
makes decisions, not just how to call it.

For a how-to walkthrough see [`user_guide.md`](user_guide.md); for an exhaustive
function reference see [`api.md`](api.md).

---

## 1. Design goals

1. **Auditable scoring.** Every alert decomposes into five named components,
   each derived from named sub-signals. No alert is a black box.
2. **Honest signals.** Where the data is too thin to support a sub-score the
   helper returns a neutral default rather than fabricating evidence.
3. **Typology knowledge stays declarative.** A typology is a graph pattern +
   weights + a few constants — not a procedural rule.
4. **Two paths to the same answer.** An imperative matcher and a KG-native
   pattern engine produce identical alert lists; the two paths cross-check
   each other.
5. **Single source of truth for data.** Customers, counterparties, accounts,
   transactions, relationships, and documents flow from one
   `SyntheticDataset` (or a real ETL) into one `TransactionKG`.

---

## 2. The two graphs

| Graph | Role | Builder |
|---|---|---|
| **Transaction Knowledge Graph** | Observed evidence: customers, accounts, transactions, counterparties, entity-link relationships, documents | `amlkg.build_transaction_kg` |
| **Typology Knowledge Graph** | Detection knowledge: typologies + their declared constraints and component weights | `amlkg.build_typology_kg` |

A matcher reads the Transaction KG, consults the Typology KG for its weights
and constraints, and emits zero or more `MatchResult` objects.

The **Entity Resolution graph** is a derived view of the Transaction KG —
`amlkg.entity_resolution.build_er_graph(kg)` aggregates `SHARES_*` and
`RELATED_TO` edges into per-pair link confidences (multiple signals stack
via `1 - prod(1 - c_i)`). Matchers that need entity links share one ER
graph rather than rebuilding it.

---

## 3. Five-component scoring

Every typology's final score is a weighted average of five sub-scores:

```
final = w_structure * S_struct
      + w_constraints * S_constraints
      + w_path * S_path
      + w_context * S_context
      + w_evidence * S_evidence
```

Per-typology weights are declared in `amlkg.config.TYPOLOGIES` and must sum
to 1. The weights vary by typology — for example pass-through weights `path`
heavily because timing and amount preservation matter, while shell-cluster
weights `structure` heavily because the network shape is the load-bearing
signal.

### 3.1 Hard gates (binary)

Before scoring, each matcher evaluates a list of `HardGate` predicates
(`amlkg.scoring.gates.HardGate`). If any gate fails, the matcher returns
nothing for that candidate. Gates encode the typology's mandatory pattern —
e.g., trade-mismatch requires `amount >= min_amount` and
`geo_unexpected >= 0.5`. Passed-gate names are recorded on the
`MatchResult.hard_gates_passed` field for audit.

### 3.2 Structural score (S_struct)

`amlkg.scoring.components.StructuralEvidence` returns the weighted fraction
of the typology's declared pattern elements that are observed in the matched
subgraph. Each typology declares two element lists in its config:

- `structural_required` (omega-weighted) — assumed present once gates pass
- `structural_optional` (omega-weighted) — reported by the matcher when seen

The score is the weighted-present sum divided by the total declared mass.

### 3.3 Constraints score (S_constraints)

Free-form per-matcher composite of soft constraints — typically a mean over
smooth-thresholded quantities like
`smooth_threshold_high(amount, min_amount, softness=0.5)`,
`risk_accumulation([counterparty_risk, newness])`, etc. Defined in each
matcher's `match()` method.

### 3.4 Path score (S_path)

`amlkg.scoring.components.path_score` produces a weighted average over up to
six named sub-scores: `amount`, `time`, `risk`, `opacity`, `novelty`,
`circularity`. Weights are per-typology in
`TypologyConfig.path_weights`. Matchers may omit components they cannot
measure — the weighted average normalizes over the keys actually provided,
so the omitted mass is redistributed over present components.

| Sub-score | Computed by | Notes |
|---|---|---|
| `amount` | `amount_preservation_score` or `smooth_threshold_high` | high when amount survives the chain or exceeds threshold |
| `time` | `time_compression_score` | exponential decay over elapsed days |
| `risk` | `risk_accumulation([counterparty_risk, novelty])` | probability that at least one risk fires |
| `opacity` | `opacity_score` | 1 - mean profile completeness |
| `novelty` | `novelty_score` | new-counterparty fraction |
| `circularity` | `circularity_score` | 1 when path closes back to start / a related entity |

### 3.5 Context score (S_context)

`amlkg.scoring.context.context_score` is a weighted average of four
context sub-scores:

| Key | Sub-score | Source |
|---|---|---|
| `self_dev` | self-deviation from customer history | `self_deviation_score` (MAD-z) |
| `peer_dev` | peer-group deviation | `peer_deviation_score` |
| `kyc_inc` | KYC inconsistency (geography + volume + industry) | `kyc_inconsistency_score` |
| `history_change` | Population stability index across customer history | `customer_history_change_score` |

Default weights: `{self_dev: 0.30, peer_dev: 0.20, kyc_inc: 0.40, history_change: 0.10}`.

The industry component of `kyc_inc` routes through
`kg_industry_mismatch` which consults the NAICS ontology (section 5.1) when
codes are available, falling back to the keyword heuristic otherwise. The
history-change component routes through PSI on the customer's outbound
flow distribution (section 5.4).

### 3.6 Evidence score (S_evidence)

`amlkg.scoring.evidence.evidence_score` is a weighted average of five
evidence-quality sub-scores:

| Key | Sub-score | Source |
|---|---|---|
| `er` | mean pairwise ER confidence over entities in evidence | `er_confidence_score` |
| `completeness` | fraction of required transaction fields populated | `data_completeness_score` |
| `source` | mean reliability of the source systems that fed the cited txns | `source_reliability_score` |
| `document` | per-type weighted, saturating combination of linked docs | `document_support_score` |
| `temporal` | timestamp parsability + plausible span | `temporal_consistency_score` |

Default weights: `{er: 0.30, completeness: 0.20, source: 0.10, document: 0.25, temporal: 0.15}`.

### 3.7 Aggregation primitives

All sub-scores live in [0, 1]. The library uses three core transforms
(see `amlkg.scoring.primitives`):

- `clamp01(x)` — clip to [0, 1], NaN → 0
- `smooth_threshold_high(x, threshold, softness)` — logistic approaching 1 when `x > threshold`
- `risk_accumulation([r_i])` — `1 - prod(1 - r_i)`: probability ≥1 signal fires

Customer-level aggregation across multiple typology hits (`aggregation.aggregate_customer_risk`) uses the same accumulation:

```
S_customer = 1 - prod_T (1 - pi_T * S_T)
```

where `pi_T` is the typology's `severity` and `S_T` is the final score on
that typology. Severity acts as a per-typology importance multiplier.

---

## 4. Two matcher paths

### 4.1 Imperative matchers (`amlkg.typologies.*`)

Each typology has a Python `Matcher` subclass under `amlkg.typologies/`.
The base class (`amlkg.typologies.base.Matcher`) provides shared scaffolding:

- `_compute_evidence(kg, evidence_nodes, txn_ids) -> (subscores, evidence_score)`
- `_structural_score(present_optional) -> float`
- `_path_score(subscores) -> float`
- `_build_match(kg, ...) -> Optional[MatchResult]` — applies the typology's
  weights, checks the alert threshold, returns the result or `None`

Subclasses implement `match(kg) -> List[MatchResult]`:

1. Build candidate paths or subgraphs by traversing the Transaction KG
2. Evaluate hard gates
3. Compute the five component scores
4. Call `_build_match` to assemble + threshold-filter

The 12 imperative matchers cover: pass-through, shell cluster, circular
flow, trade mismatch, professional intermediary, vendor ring, multi-tier
layering, corridor shift, treasury concentration, loan diversion, hidden
related party, ACH microstructuring.

### 4.2 KG-native engine (`amlkg.kg.engine`)

A declarative path: each typology is a `TypologyDefinition` under
`amlkg.typologies_kg/` consisting of:

- A `Pattern` (named pattern nodes and edges)
- A tuple of `Constraint` objects (attribute / geography / amount)
- A `ScoringSpec` (component + path + structural weights)
- A `params` dict
- Optional resolver callbacks for structural elements, path subscores,
  explanation strings

`DetectionEngine(kg).run(definition)` does subgraph isomorphism over the
Transaction KG, evaluates constraints, scores via the same scoring
helpers used by the imperative path, and emits `MatchResult` objects.

The two paths use the **same** scoring functions (`scoring.context`,
`scoring.evidence`, `scoring.components`), so they should agree on any
candidate they both surface. Differences typically come from pattern
coverage: the imperative path can use ad-hoc procedural logic (e.g.,
sliding-window concentration in treasury) that doesn't fit a fixed
subgraph pattern, so it may surface candidates the KG path doesn't.

---

## 4.3 Geometry-enabled path

`amlkg` now includes an optional geometry layer under `amlkg.gms`:

- a **mixture KGE store** for broad heterogeneous AML relations
- a **per-relation calibration layer** for turning raw scores into probabilities
- a **rotor flow store** for algebraic composition on `sent_to` / `closes_to`
- a **rotor ownership store** for inverse contradiction on `owns_account` / `owned_by`

The intended one-shot entry point is:

```python
from amlkg import build_geometry_enabled_pipeline

pipeline = build_geometry_enabled_pipeline(kg)
matches = pipeline.run_matchers(kg)
leads = pipeline.discover_leads(kg)
benchmark = pipeline.benchmark(kg)
```

Current fusion points:

- **Evidence** can include `geometric_plausibility` and `geometric_er`
- **Circular-flow path scoring** can include `geometric_circularity` from the rotor flow store
- **Context scoring** can include `geometric_contradiction` from ownership inverse consistency and functional attribute coherence
- investigator narratives and alert rows surface these fields explicitly

Current benchmark on the synthetic tutorial dataset, using the `knowlytix`
GPU environment with 1-epoch teaching-scale training:

- baseline alerts: `33`
- geometry-enabled alerts: `33`
- customer recall: unchanged at `1.0`
- customer false-positive rate: improved from `0.1429` to `0.0714`

So the present geometry layer is not a wholesale rewrite of AML detection; it
is an external, calibrated structural signal that can suppress false positives
while preserving seeded suspicious-customer coverage. The key capstone point is
that composition and contradiction are handled by dedicated operator families,
not by pretending the heterogeneous mixture is one algebra everywhere.

---

## 5. Scoring extensions

### 5.1 NAICS-based industry mismatch (`amlkg.naics`)

Replaces a free-text keyword heuristic with hierarchical compatibility on
NAICS codes:

| Match level | Compatibility | Mismatch (1 − compat) |
|---|---|---|
| Identical 6-digit | 1.00 | 0.00 |
| Same 4-digit industry group | 0.90 | 0.10 |
| Same 3-digit subsector | 0.70 | 0.30 |
| Same 2-digit sector | 0.40 | 0.60 |
| Different sectors | 0.10 | 0.90 |
| One code missing | 0.50 (neutral) | 0.50 |

Customers declare `expected_counterparty_naics` — comma-separated prefixes
identifying the NAICS ranges they routinely transact with. A counterparty
whose NAICS starts with any declared prefix scores 0.0 mismatch
regardless of compatibility. This is the mechanism that prevents
legitimate importers / wholesalers / brokers from being flagged when
paying manufacturers in their declared supply chain.

`kg_industry_mismatch(kg, customer_id, counterparty_id, narrative)` is
the call-site-friendly helper that reads NAICS + expected prefixes from
the `TransactionKG` maps.

### 5.2 Real document support (`amlkg.scoring.evidence.document_support_score`)

The `SyntheticDataset.documents` table carries one row per real document
linked to a transaction. Document types and weights:

| Type | Weight |
|---|---|
| `escrow_agreement` | 0.90 |
| `loan_agreement` | 0.90 |
| `contract` | 0.85 |
| `bill_of_lading` | 0.85 |
| `customs_declaration` | 0.85 |
| `purchase_order` | 0.75 |
| `invoice` | 0.75 |
| other | 0.50 |

Multiple linked docs combine via `1 - prod(1 - w_i)` so a transaction
with PO + bill of lading + customs + invoice saturates near 1.0. When no
documents are linked, the helper falls back to a narrative+channel
heuristic: generic narratives ("settlement", "consulting", "services")
drop to 0.30, doc-bearing channels (LoanDisbursement, TradeFinance,
Escrow) lift to 0.65.

`TransactionKG.txn_documents` is the lookup map from `txn_id` to a list
of doc records — populated automatically when the KG is built from a
dataset that has a `documents` table. Document nodes are also added to
`kg.graph` with `HAS_DOCUMENT` edges from Transaction nodes, so
graph-based queries can traverse them.

### 5.3 Per-source reliability (`amlkg.source_reliability`)

Every transaction carries a `source_system` tag (assigned in
`SyntheticDataset` via channel → source mapping with a vendor-feed
override on `TV*` rows). `SOURCE_RELIABILITY` is a dict of source names
to [0, 1] ratings:

| Tier | Sources | Rating |
|---|---|---|
| Internal | `core_banking`, `wire_network`, `ach_network`, `card_network`, `rtp_network` | 0.85–0.97 |
| Mid | `branch_capture`, `third_party_processor` | 0.72–0.78 |
| External | `external_feed`, `vendor_feed`, `manual_entry`, `self_attested` | 0.40–0.65 |

`source_reliability_score(kg, txn_ids)` averages the per-row rating.
Unknown source values default to 0.5 — we surface unrated feeds rather
than silently treating them as reliable.

### 5.4 History-change PSI (`amlkg.history_psi`, `amlkg.scoring.context.customer_history_psi`)

Population Stability Index measures how much a feature's distribution
has shifted between two windows:

```
PSI = sum_i (p_i - q_i) * ln(p_i / q_i)
```

Conventional thresholds: < 0.10 no shift, 0.10–0.25 minor, > 0.25 major.

The `customer_history_psi` helper:

1. Pulls the customer's outbound transactions
2. Enriches with `dst_country` and `dst_naics2` from the counterparty maps
3. Splits at the median date — first half is baseline, second half is current
4. Computes PSI on four features: `log_amount` (numeric, 8 quantile bins),
   `dst_country`, `channel`, `dst_naics2`
5. Returns per-feature PSI + a `_composite` key holding the max

`customer_history_change_score` maps the composite through
`history_change_score(stability_index)` which is `smooth_threshold_high(psi, 0.25, softness=0.40)` — PSI 0.25 maps to 0.5, PSI 0.50 maps to ~0.92.

Customers with fewer than 10 outbound transactions return composite
`None` → score 0.5 (neutral). The helper refuses to claim stability
it hasn't measured.

### 5.5 Calibration (`amlkg.calibration`)

Raw matcher scores are interpretable as severity in [0, 1] but they are
not calibrated probabilities. The calibration module fits per-typology
calibrators (Platt sigmoid or isotonic regression) plus a global
fallback for typologies with insufficient labels.

Two-step usage:

1. `samples = collect_labeled_samples(matchers, kg, label_fn, threshold_override=0.0)` runs each matcher with a relaxed alert threshold so sub-threshold candidates are surfaced. Each candidate is labeled by the supplied `label_fn(customer_id, typology_id) -> bool`. Returns `(typology_id, score, label)` triples.
2. `MatcherCalibrationSuite(method='platt').fit(samples)` fits per-typology
   calibrators and a global fallback. Typologies with fewer than 2
   positives or 2 negatives use the fallback.
3. Apply via `suite.predict_proba(typology_id, raw_score) -> float` to set
   `MatchResult.calibrated_score`.

The threshold-override is implemented as a context manager that swaps in a
relaxed copy of each frozen `TypologyConfig` and restores the originals on
exit. No global state survives the call.

---

## 6. Data model

### 6.1 `SyntheticDataset`

```python
@dataclass
class SyntheticDataset:
    customers: pd.DataFrame
    accounts: pd.DataFrame
    counterparties: pd.DataFrame
    transactions: pd.DataFrame
    relationships: pd.DataFrame
    documents: pd.DataFrame
```

Columns in each frame:

- **customers**: `customer_id`, `name`, `industry`, `naics`,
  `expected_counterparty_naics`, `expected_monthly_volume`,
  `expected_geographies`, `segment`
- **accounts**: `account_id`, `customer_id`, `account_type`
- **counterparties**: `counterparty_id`, `name`, `country`, `industry`,
  `naics`, `risk_score`, `age_days`, `adverse_media`
- **transactions**: `txn_id`, `date`, `src_type`, `src_id`, `dst_type`,
  `dst_id`, `amount`, `channel`, `narrative`, `source_system`
- **relationships**: `src_type`, `src_id`, `rel`, `dst_type`, `dst_id`, `confidence`
- **documents**: `doc_id`, `doc_type`, `txn_id`, `reference`, `issue_date`, `amount`

Real-data adapters should produce frames with the same column contracts;
the rest of the library is column-agnostic above that layer.

### 6.2 `TransactionKG`

A wrapper around a `networkx.MultiDiGraph` of typed nodes (`Customer`,
`Account`, `Transaction`, `Counterparty`, `Vendor`, `Recipient`,
`BeneficialOwner`, `RiskIndicator`, `Document`) and edges (`OWNS`,
`SENT`, `TO`, `SHARES_*`, `RELATED_TO`, `HAS_DOCUMENT`, etc.). The dataclass
holds the source DataFrames plus a battery of cached lookup maps
(`cp_industry`, `cp_naics`, `customer_naics`, `customer_expected_naics`,
`txn_documents`, `account_to_customer`, etc.) that matchers consume.

---

## 7. Validation

`amlkg.validation` provides:

- **Ground truth**: `SUSPICIOUS_GROUND_TRUTH` maps customer_id → set of
  typology_ids an analyst would call alert-worthy. Includes both designed
  positives and cross-typology positives (a circular-flow pattern that
  also satisfies hidden-related-party).
- **Confusion**: `per_typology_confusion`, `customer_level_confusion`,
  `confusion_dataframe`, `overall_metrics` produce precision / recall
  tables.
- **Injection**: `inject_pass_through`, `inject_circular_flow`,
  `inject_shell_cluster` return new datasets with synthetic patterns
  appended, for backtesting matcher coverage.
- **Metrics**: `precision_at_k`, `calibration_curve`, `brier_score`.

The 12 base customers plus the 13 control / FP-bait / FN-bait fixtures
give the matchers a small but adversarial test set: every alert
firing on a control customer (`C100`–`C109`, `C200`, `C201`) is a real
false positive that must be debugged; the FN-bait (`C300`) is a real
suspicious pattern intentionally engineered to evade a single matcher's
gate while remaining catchable by others.

---

## 8. End-to-end pipeline

```
SyntheticDataset
    │
    ▼  build_transaction_kg
TransactionKG ──────────────►  build_er_graph  ──► ER graph
    │
    ▼  run_all_matchers (or DetectionEngine)
List[MatchResult]
    │
    ├─► collect_labeled_samples + ground_truth ──► MatcherCalibrationSuite
    │                                                       │
    ▼                                                       │
alerts_dataframe                                            │
    │                                                       │
    ├─► aggregate_customer_risk ──► customer-ranked table   │
    ▼                                                       ▼
investigator_report (per match)              calibrated_score per MatchResult
```

The KG-native path substitutes the second step:

```
TransactionKG ─► DetectionEngine.run(definition) ─► List[MatchResult]
```

Both paths emit the same `MatchResult` shape and feed downstream
aggregation, calibration, and reporting identically.

---

## 9. Extension points

| To add … | Touch |
|---|---|
| A new typology (imperative) | New file in `amlkg/typologies/`; register `TypologyConfig` in `amlkg/config.py`; add to `MATCHER_CLASSES` in `runner.py` |
| A new typology (KG-native) | New file in `amlkg/typologies_kg/` returning a `TypologyDefinition`; register in `typologies_kg/__init__.py` |
| A new evidence sub-score | Add helper in `amlkg/scoring/evidence.py`; add key to default weights in `evidence_score` |
| A new context sub-score | Add helper in `amlkg/scoring/context.py`; add key to `context_score` parts dict |
| A new document type | Extend `_DOC_TYPE_WEIGHTS` in `scoring/evidence.py` |
| A new source rating | Extend `SOURCE_RELIABILITY` in `source_reliability.py` |
| A new PSI feature | Add column derivation in `_customer_outbound_features`; add to feature dict in `customer_history_psi` |
| A new calibrator | Implement the `Calibrator` Protocol; register in `select_calibrator` |

The five-component decomposition is the architectural commitment; almost
everything below it is configurable without touching matchers.
