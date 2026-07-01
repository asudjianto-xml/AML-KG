# Plan — Geometric KGE memory for `amlkg`

Apply the `kge` geometric-operator methodology (`~/jupyterlab/KG-embedding`) as a
structured, calibrated, relation-aware **belief geometry** beneath `amlkg`'s
detection. The frontier LLM becomes the language, planning and explanation layer;
the trained `kge` operator model becomes the memory of record, plausibility engine
and governance signal. The LLM proposes and explains; the geometry scores.

The architecture is the one in the brief: extract → symbolic KG with provenance →
geometric KGE operator model → plausibility / multi-hop / contradiction scoring →
context compiler → LLM plans and explains → action gate → validated write-back.

---

## 0. Where this lands in the existing code

| Brief's layer | Existing `amlkg` asset | Action |
|---|---|---|
| Symbolic KG + provenance | `TransactionKG`, `SyntheticDataset` frames (`source_system`, `date`) | reuse; surface provenance into triples |
| Flow substrate (holonomy) | `amlkg/gms/flow.py` (`sent_to`, `closes_to`, `FlowCycle`) | reuse — already built for this |
| Markdown context compiler | `amlkg/gms/render.py` | extend to emit facts **+ scores + missing facts** |
| KGE scorer / operators | — (new) | `kge.MixtureKGE.from_structure`, `kge.diagnostics` |
| Calibration | `amlkg/calibration.py` (Platt/isotonic, per-typology) | superset by `kge.calibrate`; add per-relation + action-tiered thresholds |
| Entity resolution | `amlkg/entity_resolution.py` (`build_er_graph`) | augment edge confidence with geometric similarity |
| Five-component score | `scoring/`, `typologies/base.MatchResult` | add geometric sub-scores; keep decomposition |
| LLM brain + action gate | — (new) | tool wrappers around the scorer |

**Reconcile `gms/`.** The current `gms/` scaffold targets a separate "GEODE"
markdown-ingest store (not a Python module, not installed). It built the right
*flow substrate* but not a scorer. Pivot `gms/` onto the installed `kge` library as
the geometric backend: keep `flow.py` (the `sent_to` / `closes_to` derivation is
exactly what holonomy reads), replace the GEODE-store intent with a `kge` operator
model. `render.py` stays as the context compiler.

---

## Phase 1 — Triple adapter: `TransactionKG` → `kge.TripleFactory`

New module `amlkg/gms/triples.py`.

Emit typed `(head, relation, tail)` triples from the KG and flow substrate, over a
shared lowercased entity vocabulary (matching `gms/render._ent`). Relation families,
chosen so structure identification (Phase 2) sees real heterogeneity:

- **Flow** — `sent_to` (from `gms.flow.flow_triples`).
- **Ownership** — `owns_account` and its inverse `owned_by` (tests inverse residual).
- **Entity links** — `shares_address`, `shares_signer`, `shares_phone`,
  `shares_owner`, `same_as`, `related_to` (from `relationships`; `LINK_RELS`).
  Symmetric by construction → should route to a rotor/involution.
- **Attributes** — `has_country`, `has_naics`, `has_risk_band`, `has_age_band`,
  `assigned_segment` (many-to-one → singular stretch).
- **Typology hits** — `maps_to_typology` linking a customer to a fired typology
  (built from `run_all_matchers`), so link prediction can rank *which* typology a
  customer's pattern supports and surface missing ones.

Deliverable: `build_triple_factory(kg, *, matches=None, add_reciprocal=False) ->
kge.TripleFactory` with a train/valid/test split and the filter index. Keep
`add_reciprocal=False` and instead emit `owned_by` explicitly so inversion is a
*learned* property the diagnostics can audit, not a built-in.

---

## Phase 2 — Train a structure-gated mixture model

New module `amlkg/gms/model.py`.

1. `relation_signatures(data.train, data.n_relations)` → measure `sym_rate`,
   `heads_per_tail`, `tails_per_head` for every AML relation.
2. `MixtureKGE.from_structure(data, dim=...)` → each relation gets the minimal
   operator its structure demands (symmetric link relations → rotation/involution;
   `has_country` / `assigned_segment` → singular stretch). The gate is a
   *measurement*, frozen — auditable, not learned by ranking loss.
3. `Trainer(model, data, TrainConfig(mode="1vsall", epochs=..., weight_decay=...))`.
   Graph is teaching-scale → trains in seconds on CPU, faster on the GB10.
4. Persist: `save_store(model, data, path)` / `load_store(path)` — entity/relation
   tables + the frozen routing + vocab. This is the "memory of record."

Deliverable: a trained store plus an `info` dict recording the operator type chosen
per relation and its measured signature (the audit trail the brief requires).

---

## Phase 3 — Geometric scorer API (the belief geometry)

New module `amlkg/gms/score.py` — the tool surface the brief lists, wrapping the
trained store:

- `score_triple(h, r, t) -> float` — raw plausibility `s(h,r,t)`.
- `rank_missing_edges(h, r, k) -> [(tail, score)]` — `model.score_all_tails`;
  hypothesis generation (hidden related parties, undisclosed account control).
- `entity_similarity(a, b) -> float` — `calibrate.cosine_similarity` on entity
  embeddings; geometric ER.
- `path_consistency(path) -> float` — compose relation operators along a flow path.
- `holonomy_residual(cycle: FlowCycle) -> float` — compose `sent_to` operators around
  the loop and compare to the `closes_to` edge via `diagnostics.composition_residual`
  / `inverse_residual`. **Low residual on an amount-preserving closing loop is the
  round-tripping detector** — exactly what `gms/flow.py` was built to feed.
- `inverse_check(r, s) -> float` — `diagnostics.inverse_residual`; flags
  `owns_account` / `owned_by` inconsistencies (account owned by a different customer).

All raw; calibration is Phase 4.

---

## Phase 4 — Calibration and action-tiered thresholds

New module `amlkg/gms/calibrate.py`, built on `kge.calibrate` (superset of the
existing `amlkg.calibration`).

- Fit per-relation (and per-typology, reusing `SUSPICIOUS_GROUND_TRUTH` /
  `collect_labeled_samples`) calibrators: Platt / isotonic, with a global fallback
  for sparse relations — same fallback discipline already in `amlkg.calibration`.
- `calibrate_score(score, relation) -> p_true`.
- Decision tiers keyed by action cost (`bayes_threshold(cost_fp, cost_fn)`):

  | Action | Threshold |
  |---|---|
  | retrieve more evidence | low |
  | draft narrative / report | medium |
  | raise alert for review | higher |
  | update system of record | high |
  | file SAR / freeze | very high + human approval |

Under the heavy class imbalance of AML, report **PR-AUC** (`average_precision`), not
ROC-AUC. Never threshold on a raw score.

---

## Phase 5 — Fuse into the five-component score (keep the decomposition)

The architectural commitment in `technical.md` is the named decomposition; preserve
it. Add geometric signals as **named sub-scores**, not a black box:

- **Evidence** — add `geometric_plausibility` (calibrated `maps_to_typology` score)
  and lift `er` confidence with `entity_similarity` in `scoring/evidence.py`.
- **Path** — replace/augment the `circularity` sub-score with the calibrated
  `holonomy_residual` (geometric round-tripping) in `scoring/components.py`.
- **Context** — add a `contradiction` sub-score from `inverse_check` residuals.

Every added sub-score is calibrated, recorded on `MatchResult.evidence_subscores` /
`component_scores`, and explainable. The KGE path runs alongside the imperative and
KG-native paths as a **third cross-check**, the role `gms/` was scaffolded for. Add a
`GeometricEngine.run()` mirroring `kg.engine.DetectionEngine`.

---

## Phase 6 — Discovery matcher (KGE completion as hypothesis generation)

New typology-like producer using `rank_missing_edges`: surface top calibrated missing
links — `related_to`, `controlled_by`, `maps_to_typology` — as investigative leads.
This directly augments the existing `hidden_related_party` typology: where that
matcher needs a declared `SHARES_*` edge, KGE link prediction proposes the *undeclared*
one with a calibrated probability. Emit as `MatchResult`s with an explanation naming
the supporting paths.

---

## Phase 7 — LLM agent loop (the brain and the governance gate)

Thin tools around Phases 3–4, callable by a frontier LLM (Claude) — no change to the
geometric core:

```
extract_triples(text)      score_triple(h,r,t)     rank_missing_edges(query)
resolve_entity(name)       compose_path(path)       check_inverse(r,s)
check_action(action_json)  retrieve_evidence(t)     calibrate_score(s, rel)
compile_context(...)       # gms/render.py extended: facts + scores + missing + thresholds
```

Runtime loop: LLM parses intent and proposes candidate facts/actions → triple
compiler → KGE scores plausibility / contradiction / missing facts → symbolic KG
retrieves exact facts + provenance → `render.py` compiles a markdown packet → LLM
answers / plans → **action gate** validates the tool call against calibrated score +
symbolic policy (execute / reject / repair / escalate) → memory manager writes back
**only validated facts** with provenance and effective date.

Worked target: complaint → typology mapping returns *mapping + calibrated score +
decisive missing facts + action boundary*, not a bare assertion.

---

## Scope discipline (do not overclaim)

Per the `kge` book's standing positioning: the geometry gives the LLM a structured,
calibrated, relation-aware memory and an external verifier. It does not make the LLM
reason perfectly. Disjunction / negation need a set-logic layer; the operator does not
absorb everything. The claim is narrow and load-bearing: **KGE makes the LLM
governable.** Negative results (a relation the geometry cannot fit, a typology where
the geometric path disagrees with the imperative one) are reported plainly and are
themselves signal.

---

## Build order and checkpoints

1. **Phase 1–2** — adapter + trained structure-gated store; checkpoint: print the
   operator type chosen per AML relation and confirm symmetric link relations route
   to rotors and attribute relations to singular stretches.
2. **Phase 3** — scorer API; checkpoint: `holonomy_residual` is low on an injected
   `inject_circular_flow` round-trip and high on a clean chain.
3. **Phase 4** — calibration; checkpoint: PR-AUC and a calibration curve on the
   ground-truth fixtures.
4. **Phase 5** — fuse sub-scores; checkpoint: the geometric path's alerts agree with
   the imperative path on the 12 base customers and the controls stay clean.
5. **Phase 6** — discovery matcher; checkpoint: recovers a held-out related-party edge.
6. **Phase 7** — LLM loop + action gate; checkpoint: the complaint→policy worked
   example.

Each phase ships with tests under `tests/` and follows the repo's existing dual-path
cross-check discipline. `kge` (0.3.0) is already importable in the spark-venv.

## Open questions before building

1. **Scope of this pass** — the geometric *detection* core (Phases 1–6), or the full
   LLM agent loop (through Phase 7)? The first is the enhancement to "the current
   approach in this directory"; the second is the broader agent vision in the brief.
2. **`gms/` disposition** — pivot it onto `kge` as proposed (recommended), or keep the
   GEODE-store intent and add `kge` as a parallel backend?
3. **Data** — train on the synthetic dataset only, or wire a real-ETL adapter path now?
