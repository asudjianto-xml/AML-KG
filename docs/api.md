# amlkg — API Guide

Module-by-module reference for the public surface area. Signatures match
the current source; defaults are shown. For design rationale see
[`technical.md`](technical.md); for workflow walkthroughs see
[`user_guide.md`](user_guide.md).

---

## Top-level (`amlkg`)

```python
from amlkg import (
    TYPOLOGIES, TypologyConfig, get_typology,
    SyntheticDataset, build_synthetic_dataset,
    TransactionKG, build_transaction_kg,
    build_typology_kg, build_flow_graph,
    GeometryEnabledPipeline, build_geometry_enabled_pipeline,
    Matcher, MatchResult,
    run_all_matchers, alerts_dataframe, build_matchers,
    aggregate_customer_risk,
    investigator_report,
)
```

| Symbol | Brief |
|---|---|
| `TYPOLOGIES` | `Dict[str, TypologyConfig]` — registry of all 12 typology configs |
| `TypologyConfig` | Frozen dataclass with weights, constraints, structural elements, alert threshold |
| `get_typology(typology_id)` | Lookup one config; raises KeyError if missing |
| `build_geometry_enabled_pipeline(kg, ...)` | Train the KGE components and return a convenience pipeline wrapper |
| `GeometryEnabledPipeline` | Convenience wrapper exposing `run_matchers`, `discover_leads`, and `benchmark` |
| `__version__` | Package version string |

---

## `amlkg.data.synthetic`

### `build_synthetic_dataset(include_controls: bool = True) -> SyntheticDataset`

Construct the deterministic tutorial dataset. With `include_controls=True`
(default), appends 13 control / FP-bait / FN-bait customers so the dataset
supports false-positive / false-negative estimation.

### `SyntheticDataset` (dataclass)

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

---

## `amlkg.graph.transaction`

### `build_transaction_kg(ds: SyntheticDataset) -> TransactionKG`

Build the multigraph + cached lookup maps from a dataset.

### `TransactionKG` (dataclass)

Holds `graph` (a `networkx.MultiDiGraph`) plus source DataFrames and these
cached lookup maps:

| Map | Type | Use |
|---|---|---|
| `account_to_customer` | `Dict[str, str]` | account_id → customer_id |
| `customer_name` | `Dict[str, str]` | customer_id → name |
| `account_to_customer_name` | `Dict[str, str]` | account_id → customer_name |
| `account_type` | `Dict[str, str]` | account_id → "Operating" \| "Escrow" \| "Concentration" |
| `cp_risk` | `Dict[str, float]` | counterparty_id → risk_score |
| `cp_age` | `Dict[str, float]` | counterparty_id → age_days |
| `cp_country` | `Dict[str, str]` | counterparty_id → country |
| `cp_industry` | `Dict[str, str]` | counterparty_id → industry label |
| `cp_naics` | `Dict[str, str]` | counterparty_id → NAICS code |
| `cp_adverse_media` | `Dict[str, int]` | counterparty_id → 0/1 |
| `cp_name` | `Dict[str, str]` | counterparty_id → name |
| `expected_vol` | `Dict[str, float]` | customer_id → expected monthly volume |
| `expected_geo` | `Dict[str, str]` | customer_id → declared geographies (csv) |
| `customer_industry` | `Dict[str, str]` | customer_id → industry label |
| `customer_segment` | `Dict[str, str]` | customer_id → segment |
| `customer_naics` | `Dict[str, str]` | customer_id → NAICS code |
| `customer_expected_naics` | `Dict[str, str]` | customer_id → declared NAICS prefixes (csv) |
| `txn_documents` | `Dict[str, List[Dict]]` | txn_id → list of `{doc_id, doc_type, reference, issue_date, amount}` |

Methods:

- `endpoint_label(ntype, nid) -> str` — human label for an endpoint node
- `endpoint_risk(ntype, nid) -> float` — risk score for a Counterparty, 0.1 otherwise
- `endpoint_age_days(ntype, nid) -> float` — age in days for a Counterparty, 9999 otherwise
- `endpoint_country(ntype, nid) -> Optional[str]`
- `get_customer_for_endpoint(ntype, nid) -> Optional[str]`
- `evidence_nodes_for_txns(txn_ids) -> List[str]` — all node keys touching these txns

### `node_key(node_type: str, node_id: str) -> str`

Canonical `"{node_type}:{node_id}"` formatter.

---

## `amlkg.graph.typology`

### `build_typology_kg(typologies: Iterable[TypologyConfig] | None = None) -> nx.DiGraph`

Build the typology knowledge graph: one `Typology` node per config plus its
`Constraint` and `ScoringComponent` children.

---

## `amlkg.graph.flow`

### `build_flow_graph(kg: TransactionKG) -> nx.DiGraph`

Aggregate transactions into a directed flow graph between endpoint nodes
(Account, Counterparty, Vendor, etc.) with summed amounts. Used by
multi-tier-layering and circular-flow matchers.

---

## `amlkg.config`

### `TypologyConfig` (frozen dataclass)

```python
@dataclass(frozen=True)
class TypologyConfig:
    typology_id: str
    name: str
    severity: float
    mandatory_pattern: str
    weights: Dict[str, float]                # must cover {structure, constraints, path, context, evidence}, sum to 1
    constraints: Dict[str, float]            # matcher-specific
    path_weights: Dict[str, float] = {}      # over {amount, time, risk, opacity, novelty, circularity}, sum to 1
    structural_required: Dict[str, float] = {}
    structural_optional: Dict[str, float] = {}
    alert_threshold: float = 0.65
```

Validation runs in `__post_init__`: component-weight coverage + sum-to-1
checks, path-weight key/sum checks, required/optional disjointness.

### `TYPOLOGIES: Dict[str, TypologyConfig]`

Mapping typology_id → config for all 12 typologies:

`TYP_PASS_THROUGH`, `TYP_SHELL_CLUSTER`, `TYP_CIRCULAR_FLOW`,
`TYP_TRADE_MISMATCH`, `TYP_PROF_INTERMEDIARY`, `TYP_VENDOR_RING`,
`TYP_MULTI_TIER_LAYERING`, `TYP_CORRIDOR_SHIFT`,
`TYP_TREASURY_CONCENTRATION`, `TYP_LOAN_DIVERSION`,
`TYP_HIDDEN_RELATED_PARTY`, `TYP_ACH_MICROSTRUCTURING`.

### `get_typology(typology_id: str) -> TypologyConfig`

Lookup wrapper. Raises `KeyError` on unknown ID.

---

## `amlkg.typologies.base`

### `MatchResult` (dataclass)

```python
@dataclass
class MatchResult:
    typology_id: str
    typology_name: str
    customer_id: str
    customer_name: str
    txn_ids: List[str]
    evidence_nodes: List[str]
    metrics: Dict[str, Any]
    component_scores: Dict[str, float]
    weights: Dict[str, float]
    final_score: float
    explanation: str
    hard_gates_passed: List[str] = []
    evidence_subscores: Dict[str, float] = {}
    calibrated_score: Optional[float] = None
```

`as_row()` returns a flat dict suitable for DataFrame construction.

### `Matcher` (ABC)

```python
class Matcher(ABC):
    typology_id: str = ""

    def __init__(self, er_graph: Optional[nx.Graph] = None) -> None: ...

    @abstractmethod
    def match(self, kg: TransactionKG) -> List[MatchResult]: ...
```

Subclasses set `typology_id` and implement `match`. The base provides
`_compute_evidence`, `_structural_score`, `_path_score`, and `_build_match`
helpers; see [`technical.md` § 4.1](technical.md#41-imperative-matchers).

### `make_score(typology, components) -> tuple[dict, dict, float]`

Apply a typology's weights to a `{structure, constraints, path, context, evidence}` dict and return `(component_scores, weights, final_score)`.

---

## `amlkg.typologies.runner`

### `MATCHER_CLASSES: List[type[Matcher]]`

The 12 imperative matcher classes in canonical order.

### `build_matchers(er_graph: Optional[nx.Graph] = None) -> List[Matcher]`

Instantiate every registered matcher, sharing one ER graph.

### `run_all_matchers(kg: TransactionKG, use_kg_engine: bool = True) -> List[MatchResult]`

Run every matcher and return a flat list of `MatchResult`. Default uses
the KG-native `DetectionEngine`; pass `use_kg_engine=False` for the
legacy imperative path.

### `alerts_dataframe(matches: List[MatchResult]) -> pd.DataFrame`

Convert matches to a ranked alert DataFrame, sorted by `final_score`
descending. Each row is the output of `MatchResult.as_row()`.

---

## `amlkg.kg.engine`

### `DetectionEngine`

```python
class DetectionEngine:
    def __init__(self, kg: TransactionKG): ...
    def run(self, definition: TypologyDefinition) -> List[EngineMatch]: ...
```

Runs subgraph matching for a `TypologyDefinition`, evaluates constraints,
scores the candidate, and emits `EngineMatch` records. The adapter at
`amlkg.kg.adapter.adapt(kg, engine_matches)` converts them to
`MatchResult` for parity with the imperative path.

---

## `amlkg.scoring.primitives`

| Function | Signature | Returns |
|---|---|---|
| `clamp01(x)` | `(float) -> float` | clip to [0, 1], NaN → 0 |
| `smooth_threshold_high(x, threshold, softness=0.15)` | `(float, float, float) -> float` | logistic → 1 when x > threshold |
| `smooth_threshold_low(x, threshold, softness=0.15)` | `(float, float, float) -> float` | logistic → 1 when x < threshold |
| `risk_accumulation(risks)` | `(Iterable[float]) -> float` | `1 - prod(1 - r_i)` |
| `weighted_average(scores, weights)` | `(dict, dict) -> float` | normalized weighted average over provided keys |
| `mad_zscore(x, history, eps=1e-6)` | `(float, Iterable[float], float) -> float` | robust z = (x - median) / (MAD + eps) |
| `bounded_zscore(x, history, scale=3.0)` | `(float, Iterable[float], float) -> float` | `1 - exp(-|z|/scale)` mapped to [0,1] |

---

## `amlkg.scoring.gates`

### `HardGate(name, predicate, description="")`

Frozen dataclass — `predicate: Callable[[Mapping[str, float]], bool]`.

### `GateResult(all_passed, passed, failed)`

Dataclass with `all_passed: bool`, `passed: List[str]`, `failed: List[str]`.

### `evaluate_gates(gates: List[HardGate], context: Mapping[str, float]) -> GateResult`

Evaluate every gate and return which passed / failed.

### Predicate helpers

- `ge(key, threshold)` — `ctx[key] >= threshold`
- `le(key, threshold)` — `ctx[key] <= threshold`
- `between(key, lo, hi)` — `lo <= ctx[key] <= hi`

---

## `amlkg.scoring.components`

### `structure_score(required_present, required_total, optional_present=0, optional_total=0) -> float`

Fraction of pattern elements present.

### `StructuralEvidence(required_weights, optional_weights)`

Dataclass; `score(present_optional, present_required=None) -> float` returns
the weighted-fraction-present score (paper §9.3).

### `path_score(subscores: Mapping[str, float], weights: Mapping[str, float]) -> float`

Weighted average over provided keys; weights normalize over present keys
only (paper §9.5).

### `amount_preservation_score(ratio, threshold, softness=0.20) -> float`
### `path_amount_preservation(amounts: List[float]) -> float`
Product over hops of `min/max` (paper §9.4).
### `time_compression_score(elapsed_days, lam=0.35) -> float`
### `retention_score(retained_ratio, max_retention, softness=0.40) -> float`
### `novelty_score(new_count: int, total_count: int) -> float`
### `opacity_score(profile_completeness_values: Iterable[float]) -> float`
### `circularity_score(start_node: str, end_node: str, related: bool) -> float`

---

## `amlkg.scoring.context`

### `self_deviation_score(observed, history, scale=3.0) -> float`
MAD-z self-deviation; 0.5 when history empty.

### `peer_deviation_score(observed, peer_values, scale=3.0) -> float`
Same math as self-dev, over a peer group.

### `geography_unexpected(kg, customer_id, country) -> float`
1.0 when country not in the customer's declared `expected_geographies`.

### `volume_inconsistency(kg, customer_id, observed_amount) -> float`
`smooth_threshold_high(amount / expected_vol, 1.0, softness=0.5)`.

### `industry_mismatch(customer_industry, counterparty_industry, narrative="", *, customer_naics="", counterparty_naics="", expected_counterparty_naics=()) -> float`

When NAICS codes are supplied and the counterparty matches a declared
expected prefix → 0. Otherwise if both NAICS supplied → uses
`naics_industry_mismatch`. Otherwise falls back to a keyword heuristic
over the free-text industry labels + narrative.

### `kg_industry_mismatch(kg, customer_id, counterparty_id, narrative="") -> float`

Call-site-friendly wrapper that reads NAICS + expected prefixes from the
`TransactionKG` and calls `industry_mismatch`.

### `kyc_inconsistency_score(kg, customer_id, *, counterparty_country=None, observed_amount=None, counterparty_industry=None, counterparty_id=None, narrative="") -> float`

Mean of available geo / volume / industry mismatch sub-scores. When
`counterparty_id` is supplied the industry component routes through
`kg_industry_mismatch`; else if `counterparty_industry` is supplied it
falls back to the keyword heuristic.

### `history_change_score(stability_index: Optional[float]) -> float`

PSI-style score: `smooth_threshold_high(psi, 0.25, softness=0.40)`.
Returns 0.5 (neutral) when `stability_index` is None.

### `customer_history_psi(kg, customer_id) -> Dict[str, float]`

Per-feature PSI for a customer's outbound flow, split at median date.
Keys: `log_amount`, `dst_country`, `channel`, `dst_naics2`, `_composite`
(the max). Returns `{"_composite": None}` when there's insufficient
history (< 10 outbound txns or fewer than 5 per side after split).

### `customer_history_change_score(kg, customer_id) -> float`

Maps the composite PSI through `history_change_score`. Returns 0.5
(neutral) for insufficient history.

### `context_score(self_dev=0.5, peer_dev=0.5, kyc_inc=0.5, history_change=0.5, weights=None) -> float`

Weighted average of the four context sub-scores. Default weights:
`{self_dev: 0.30, peer_dev: 0.20, kyc_inc: 0.40, history_change: 0.10}`.

### `customer_history(kg, customer_id, exclude_txn_ids=()) -> pd.DataFrame`

Customer's outbound transactions (other than the excluded ones) for
self-deviation history.

### `peer_volumes(kg, customer_id) -> List[float]`

Expected monthly volumes for customers in the same segment.

---

## `amlkg.scoring.evidence`

### `er_confidence_score(kg, evidence_nodes, er_graph=None) -> float`
Mean pairwise ER confidence over entity nodes in the evidence; default
0.85 when fewer than 2 entities.

### `data_completeness_score(kg, txn_ids, required=REQUIRED_TXN_FIELDS) -> float`
Fraction of required transaction fields populated.

### `source_reliability_score(kg, txn_ids) -> float`
Mean `reliability_for(source_system)` across cited txns. 0.5 when
`source_system` column missing.

### `document_support_score(kg, txn_ids) -> float`
Per-txn doc-type weights combined via `1 - prod(1 - w_i)`. Falls back to
narrative + channel heuristic when no documents are linked.

### `temporal_consistency_score(kg, txn_ids) -> float`
1.0 when timestamps parse and span ≤ 365 days; 0.4 / 0.5 / 1.0 tiers
depending on parsability.

### `evidence_score(kg, *, evidence_nodes, txn_ids, er_graph=None, weights=None) -> tuple[Dict[str, float], float]`

Returns the per-component dict + a single composite score. Default
weights: `{er: 0.30, completeness: 0.20, source: 0.10, document: 0.25, temporal: 0.15}`.

### Module constants

- `REQUIRED_TXN_FIELDS = ("txn_id", "amount", "date", "channel", "src_id", "dst_id")`
- `_DOC_BEARING_CHANNELS = {"LoanDisbursement", "TradeFinance", "Escrow"}`
- `_DOC_TYPE_WEIGHTS` — per-doc-type evidentiary weights (see [`technical.md` § 5.2](technical.md#52-real-document-support-amlkgscoringevidencedocument_support_score))

---

## `amlkg.naics`

### `naics_compatibility(a, b) -> float`
Hierarchical compatibility in [0, 1]; 0.5 when either code missing.

### `expected_counterparty_match(counterparty_naics, expected_prefixes) -> bool`
True if counterparty NAICS starts with any of the supplied prefixes.

### `parse_expected_prefixes(expected_str) -> List[str]`
Parse a comma-separated string of NAICS prefixes.

### `naics_industry_mismatch(customer_naics, counterparty_naics, expected_prefixes=(), fallback_score=0.3) -> float`
Returns 0 if declared expected prefix matches; else `1 - compatibility`.
Returns `fallback_score` only when both codes missing and no expected
prefixes.

---

## `amlkg.source_reliability`

### `SOURCE_RELIABILITY: Dict[str, float]`
Per-source rating table (lowercase keys). See [`technical.md` § 5.3](technical.md#53-per-source-reliability-amlkgsource_reliability).

### `reliability_for(source_system: Optional[str], default: float = 0.50) -> float`
Defensive lookup; unknown sources return `default`.

---

## `amlkg.history_psi`

### `psi(baseline_counts, current_counts) -> float`
Population Stability Index over two count vectors; epsilon-smoothed to keep `log` defined.

### `psi_categorical(baseline: pd.Series, current: pd.Series) -> float`
PSI over the union of observed categories.

### `psi_numeric(baseline: pd.Series, current: pd.Series, bins: int = 10) -> float`
PSI using quantile bin edges derived from `baseline`.

---

## `amlkg.calibration`

### `Calibrator` (Protocol)

```python
class Calibrator(Protocol):
    def fit(self, scores, labels) -> "Calibrator": ...
    def predict_proba(self, scores) -> np.ndarray: ...
    @property
    def fitted(self) -> bool: ...
```

### `PlattCalibrator`
Logistic sigmoid via `sklearn.linear_model.LogisticRegression(C=1e9)`.
`predict_proba` returns 0.5 if not fitted.

### `IsotonicCalibrator`
Monotone non-decreasing step function via `sklearn.isotonic.IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)`.

### `select_calibrator(method: str = "platt") -> Calibrator`
Factory; accepts `"platt"` or `"isotonic"`.

### `MatcherCalibrationSuite`

```python
@dataclass
class MatcherCalibrationSuite:
    method: str = "platt"
    per_typology: Dict[str, Calibrator]
    fallback: Optional[Calibrator]
```

Methods:

- `fit(samples: Iterable[tuple[str, float, int]]) -> MatcherCalibrationSuite` — fit per-typology calibrators plus a global fallback from `(typology_id, score, label)` triples
- `predict_proba(typology_id: str, score: float) -> float` — route to per-typology or fallback
- `coverage() -> Dict[str, str]` — for each typology, whether it got its own fit or fell back

Typologies need ≥2 positives and ≥2 negatives to get their own calibrator.

### `collect_labeled_samples(matchers, kg, label_fn, *, threshold_override=0.0) -> List[tuple[str, float, int]]`

Run every matcher with a relaxed alert threshold to surface sub-threshold
candidates, label each via `label_fn(customer_id, typology_id)`, and
return `(typology_id, final_score, label)` triples. Thresholds are
restored on exit even if matchers raise.

---

## `amlkg.entity_resolution`

### `LINK_RELS: Set[str]`
Relationship kinds that count as entity linkage:
`SHARES_ADDRESS_WITH`, `SHARES_SIGNER_WITH`, `SHARES_PHONE_WITH`,
`SHARES_OWNER_WITH`, `SAME_AS`, `RELATED_TO`,
`OWNED_BY_SPOUSE_OF_EXECUTIVE`.

### `build_er_graph(kg: TransactionKG) -> nx.Graph`
Undirected graph of entity-linkage confidences keyed by `node_key`
pairs. Multiple signals between the same pair stack via
`risk_accumulation`.

### `er_confidence(er_graph, u, v, max_hops=2, damping=0.85) -> float`
Confidence that `u` and `v` are linked, with transitive chains and
per-hop damping.

### `related_entities(er_graph, node, max_hops=2, damping=0.85) -> Dict[str, float]`
Map of every reachable entity within `max_hops` to its confidence.

---

## `amlkg.aggregation`

### `aggregate_customer_risk(matches: Iterable[MatchResult]) -> pd.DataFrame`

Per-customer accumulation `1 - prod_T (1 - pi_T * S_T)` where `pi_T` is
each typology's `severity`. Returns a DataFrame with columns
`customer_id`, `customer_name`, `customer_risk_score`, `num_matches`,
`matched_typologies`, `top_typology`, `top_score`, sorted by
`customer_risk_score` descending.

---

## `amlkg.validation`

### `SUSPICIOUS_GROUND_TRUTH: Dict[str, Set[str]]`
Customer ID → set of typology IDs an analyst would call alert-worthy.
Covers seeded suspicious customers, control customers (all empty), and
the FN-bait C300.

### `is_positive(customer_id, typology_id) -> bool`
True if the customer is a known positive for the given typology.

### `is_suspicious_customer(customer_id) -> bool`
True if the customer should trigger at least one typology.

### Confusion / metrics

- `TypologyConfusion` (dataclass) — `typology_id`, `tp`, `fp`, `fn`, plus `precision`, `recall`, `f1` properties
- `CustomerConfusion` (dataclass) — same shape, aggregated to customer granularity
- `per_typology_confusion(matches) -> List[TypologyConfusion]`
- `customer_level_confusion(matches) -> CustomerConfusion`
- `confusion_dataframe(per_typology) -> pd.DataFrame`
- `overall_metrics(per_typology) -> Dict[str, float]` — micro-averaged precision / recall / F1

### Calibration metrics

- `precision_at_k(scores, labels, k) -> float`
- `brier_score(probabilities, labels) -> float`
- `calibration_curve(probabilities, labels, n_bins=10)` — bin centers + observed positive rate

### Injection (for backtesting)

- `inject_pass_through(ds, *, inbound_amount=4_000_000, outbound_amount=3_800_000, elapsed_days=1, inbound_date="2026-04-10", customer_id=None) -> SyntheticDataset`
- `inject_circular_flow(ds, *, customer_id, start_amount=1_500_000, preservation=0.90, start_date="2026-04-15", hops=3) -> SyntheticDataset`
- `inject_shell_cluster(ds, *, cluster_size=3, flow_amount=800_000, preservation=0.92, start_date="2026-04-20") -> SyntheticDataset`

All three return new datasets; the input is not mutated.

---

## `amlkg.reporting`

### `investigator_report(kg: TransactionKG, match: MatchResult) -> str`

Multi-paragraph human-readable narrative of the alert.

### Visualization

All viz functions return the matplotlib `Figure`:

- `draw_graph(G, title=None, figsize=(10, 7), seed=7, node_size=900, font_size=8, show=True)`
- `draw_typology(typology_kg: nx.DiGraph, typology_id: str, **kwargs)`
- `draw_match_evidence(kg: TransactionKG, match: MatchResult, **kwargs)` — evidence subgraph
- `plot_score_decomposition(match: MatchResult, figsize=(10, 5), show=True)` — component bars
- `plot_customer_risk(customer_risk: pd.DataFrame, top_n=12, figsize=(12, 6), show=True)` — ranked customer chart
- `extract_subgraph_for_nodes(G, nodes: Iterable[str], include_neighbors: bool = False) -> nx.MultiDiGraph`

---

## Typology matchers (`amlkg.typologies.*`)

Each module exposes one matcher class with `typology_id` and `match(kg)`:

| Module | Class | Typology |
|---|---|---|
| `pass_through` | `RapidPassThroughMatcher` | `TYP_PASS_THROUGH` |
| `shell_cluster` | `ShellClusterMatcher` | `TYP_SHELL_CLUSTER` |
| `circular_flow` | `CircularFlowMatcher` | `TYP_CIRCULAR_FLOW` |
| `trade_mismatch` | `TradeMismatchMatcher` | `TYP_TRADE_MISMATCH` |
| `professional_intermediary` | `ProfessionalIntermediaryMatcher` | `TYP_PROF_INTERMEDIARY` |
| `vendor_ring` | `VendorRingMatcher` | `TYP_VENDOR_RING` |
| `multi_tier_layering` | `MultiTierLayeringMatcher` | `TYP_MULTI_TIER_LAYERING` |
| `corridor_shift` | `CorridorShiftMatcher` | `TYP_CORRIDOR_SHIFT` |
| `treasury_concentration` | `TreasuryConcentrationMatcher` | `TYP_TREASURY_CONCENTRATION` |
| `loan_diversion` | `LoanDiversionMatcher` | `TYP_LOAN_DIVERSION` |
| `hidden_related_party` | `HiddenRelatedPartyMatcher` | `TYP_HIDDEN_RELATED_PARTY` |
| `ach_microstructuring` | `AchMicrostructuringMatcher` | `TYP_ACH_MICROSTRUCTURING` |

Each is a `Matcher` subclass — instantiate with an optional `er_graph`
and call `.match(kg)`.

---

## KG-native definitions (`amlkg.typologies_kg.*`)

Each module exposes `definition() -> TypologyDefinition` consumed by
`amlkg.kg.engine.DetectionEngine`. The list of available definitions is
in `amlkg.typologies_kg.registry`; the convenience runner uses them via
`run_all_definitions(kg)`.
