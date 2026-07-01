# Chapter — Geometric AML Investigation as a Truthful Hybrid System

This chapter documents the AML case study implemented in this repository as a
capstone example of geometric knowledge-graph reasoning. The point of the
chapter is not to claim that everything in AML detection is now geometric. The
point is to show how to use geometry where operator structure is real, keep the
rest symbolic and auditable, and expose the resulting signals inside an actual
investigation workflow.

The implementation described here is the code in this repository. That is what
makes the chapter useful: it is narrower than an aspirational all-geometric
system, but it is truthful to what actually runs.

## 1. The AML setting

`amlkg` models suspicious activity detection as a two-graph problem.

- The **Transaction KG** is the evidence graph. It contains customers,
  accounts, transactions, counterparties, documents, and typed relationship
  edges.
- The **Typology KG** is the detection-knowledge graph. It contains suspicious
  activity patterns, hard constraints, and the five-component scoring
  decomposition.

Every alert is scored through the same named components:

1. `structure`
2. `constraints`
3. `path`
4. `context`
5. `evidence`

That symbolic structure remains the governance layer. Geometry is added under
it, not in place of it.

## 2. The geometric stack we actually implemented

The geometric components live under [amlkg/gms](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms).

### 2.1 Broad heterogeneous geometric memory

[amlkg/gms/triples.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/triples.py:1)
and [amlkg/gms/model.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/model.py:1)
adapt the AML transaction graph into triples and train a broad geometric store
over:

- flow relations such as `sent_to` and `closes_to`
- ownership relations such as `owns_account` and `owned_by`
- entity-link relations such as `shares_address`, `shares_signer`, `same_as`,
  and `related_to`
- attribute relations such as `has_country`, `has_naics`, `has_risk_band`,
  `has_age_band`, and `assigned_segment`
- supervision edges such as `maps_to_typology`

This store uses a heterogeneous `MixtureKGE` route because AML relations do not
all have the same algebraic shape. Some are roughly symmetric, some are
directional, and some are many-to-one attributes.

This broad store powers:

- plausibility scoring
- missing-link ranking
- entity embedding similarity
- typology plausibility signals

### 2.2 Rotor flow geometry

[amlkg/gms/rotor.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/rotor.py:1)
trains a dedicated rotor model on the flow-only relation family:

- `sent_to`
- `closes_to`

This model exists because circular laundering paths are genuinely
composition-oriented objects. It exposes:

- `cycle_residual(...)`
- `cycle_geometric_circularity(...)`

That signal is fused into circular-flow path scoring and surfaced as
`path_geometric_circularity`.

### 2.3 Rotor ownership geometry

[amlkg/gms/ownership.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/ownership.py:1)
trains a dedicated rotor model on:

- `owns_account`
- `owned_by`

This model exists because inverse consistency is a different algebraic object
from path composition. It exposes:

- ownership triple scoring
- inverse residual via `kge.diagnostics.inverse_residual(...)`
- `ownership_consistency(...)`

That signal is fused into context scoring as `geometric_contradiction`.

## 3. Why this system is hybrid

The key truthfulness point is that the broad AML store is not treated as one
global operator algebra.

That would be mathematically wrong for this codebase. The broad store is a
mixture model chosen because AML relations are heterogeneous. A mixture of
experts is excellent for plausibility and ranking, but it is not the same thing
as one cleanly composable operator family.

So the implementation separates roles:

- the **MixtureKGE store** handles broad plausibility, discovery ranking, and
  evidence similarity
- the **rotor flow store** handles honest multi-hop composition
- the **rotor ownership store** handles honest inverse diagnostics

This is why the system should be described as a truthful hybrid geometric AML
stack, not a pure end-to-end geometric replacement of symbolic AML logic.

## 4. How geometric signals enter scoring

### 4.1 Evidence

[amlkg/gms/fusion.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/fusion.py:1)
computes:

- `geometric_plausibility`
  - calibrated plausibility of `customer -> maps_to_typology -> typology`
- `geometric_er`
  - average pairwise embedding similarity over evidence entities

These are fused into
[amlkg/scoring/evidence.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/scoring/evidence.py:1)
and stored in `MatchResult.evidence_subscores`.

### 4.2 Path

The rotor flow signal is fused into
[amlkg/scoring/components.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/scoring/components.py:1)
through `geometric_circularity`.

That path signal is currently specialized to circular-flow alerts, which is
where it is actually meaningful.

### 4.3 Context

The contradiction layer is computed in
[amlkg/gms/fusion.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/fusion.py:1)
from:

- ownership inverse inconsistency from the rotor ownership store
- attribute coherence checks over observed functional attributes:
  - `has_country`
  - `has_naics`
  - `has_risk_band`
  - `has_age_band`
  - `assigned_segment`

These are combined into `geometric_contradiction`, passed into
[amlkg/scoring/context.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/scoring/context.py:237),
and surfaced in alert metrics.

## 5. Where the wiring happens

The shared fusion wiring lives in:

- [amlkg/typologies/base.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/typologies/base.py:1)
- [amlkg/typologies/runner.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/typologies/runner.py:1)
- [amlkg/kg/engine.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/kg/engine.py:1)
- [amlkg/typologies_kg/registry.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/typologies_kg/registry.py:1)

That means both the declarative KG-native engine and the retained imperative
reference matchers can consume the same geometric components.

The one-shot entry point is:

```python
from amlkg import build_geometry_enabled_pipeline

pipeline = build_geometry_enabled_pipeline(kg)
```

implemented in
[amlkg/gms/pipeline.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/pipeline.py:1).

The resulting pipeline contains:

- `geometric_store`
- `geometric_scorer`
- `geometric_calibration`
- `ownership_store`
- `ownership_scorer`
- `rotor_flow_store`
- `rotor_flow_scorer`

and exposes:

- `run_matchers(kg)`
- `discover_leads(kg)`
- `benchmark(kg)`

## 6. What the system can do now

### 6.1 Investigation alerts

Alerts now surface geometric fields directly, including:

- `evidence_geometric_plausibility`
- `evidence_geometric_er`
- `metric_path_geometric_circularity`
- `metric_geometric_contradiction`

The narrative layer in
[amlkg/reporting/narrative.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/reporting/narrative.py:1)
also surfaces these when present.

### 6.2 Discovery leads

[amlkg/gms/discovery.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/discovery.py:1)
uses missing-link ranking to propose:

- likely typology mappings
- possible undeclared related-party links

These are investigative leads, not confirmed facts.

### 6.3 Benchmarking

[amlkg/gms/benchmark.py](/home/asudjianto/jupyterlab/aml-graph/amlkg/gms/benchmark.py:1)
compares baseline vs geometry-enabled alerts on the synthetic labeled dataset.

In the validated `knowlytix` GPU run used for this chapter:

- baseline alerts: `33`
- geometry-enabled alerts: `33`
- customer recall: `1.0` in both cases
- customer false-positive rate improves from `0.1429` to `0.0714`

That is a modest but real result. The geometry layer improves selectivity
without losing seeded suspicious-customer coverage.

## 7. What this chapter does not claim

This implementation does not claim:

- one single globally composable operator algebra across every AML relation
- a complete replacement of the symbolic matcher architecture
- real-world external-label validation beyond the synthetic benchmark in this repo

It does claim:

- a symbolic AML detection core
- a broad geometric plausibility and discovery memory
- an honest composition model for circular flow
- an honest inverse model for ownership contradiction
- calibrated integration of those signals into actual alerts

That is the right capstone scope: concrete, useful, and mathematically honest.

## 8. End-to-end workflow

```python
from amlkg import build_synthetic_dataset, build_transaction_kg, build_geometry_enabled_pipeline

ds = build_synthetic_dataset()
kg = build_transaction_kg(ds)

pipeline = build_geometry_enabled_pipeline(kg)
matches = pipeline.run_matchers(kg)
leads = pipeline.discover_leads(kg)
benchmark = pipeline.benchmark(kg)
```

The companion executable notebook is:

- [notebooks/aml_geometric_capstone.ipynb](/home/asudjianto/jupyterlab/aml-graph/notebooks/aml_geometric_capstone.ipynb:1)

and it is regenerated by:

- [notebooks/build_geometric_capstone.py](/home/asudjianto/jupyterlab/aml-graph/notebooks/build_geometric_capstone.py:1)

## 9. The capstone lesson

The lesson is not "use embeddings everywhere."

The lesson is:

1. keep the symbolic AML graph as the provenance and governance layer
2. use heterogeneous geometry for plausibility and discovery
3. use specialized operator models where algebraic diagnostics are actually real
4. calibrate the resulting signals
5. surface them inside investigator-facing alerts rather than hiding them inside one score

That is what this repository implements today, and that is the truthful version
of the chapter.
