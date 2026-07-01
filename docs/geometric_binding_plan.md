# Plan — Two-Graph Geometric Binding for AML Detection

**Status:** design, ready to build. **Owner:** continue from here.
**Companions:** `docs/kge_integration_plan.md` (the first pass, now judged a bolt-on),
`~/jupyterlab/KG-embedding` (the operator methodology and the book).

---

## 0. Why this exists — the objection with the current approach

The current geometric layer (`amlkg/gms/*` fusion) bolts three extra sub-scores onto
the existing five-component score with `setdefault` weights. It works and is auditable,
but it is a **scoring hack**: the geometry is an additive correction term, not the
scoring principle. The five components themselves are still hand-assembled with hand-set
weights and hard Boolean gates. A near-miss (the `C300` fixture — a pass-through that
arrives 6 days late instead of 3) fails the gate and scores zero, because binding is a
Boolean subgraph-isomorphism test, not a graded quantity.

This plan replaces that with the book's own methodology. A typology is a **query graph**;
detection is the **binding** of a customer's transaction subgraph into that query graph;
and the score of a binding is a **geometric quantity derived from the operator algebra**
(`F_r(x)=U_r\Sigma_r V_r^\top x + c_r`), not a weighted average of hand-built parts. The
five components do not disappear — they are *recovered* as named geometric factors of one
binding score, so the audit trail survives while the methodology becomes principled.

---

## 1. The reframe

Two graphs, already both present in the codebase, now used as intended:

| Graph | Object | Role |
|---|---|---|
| **Transaction KG** | `build_transaction_kg` | observed evidence; the entities/relations that are embedded |
| **Typology query graph** | new `TypologyPattern` (reframes `typologies_kg/` + `build_typology_kg`) | a motif of typed pattern edges + algebraic conditions over abstract **roles** |

Both live in **one shared embedding space**: the KGE store trained on the transaction
triples supplies entity vectors and per-relation operators. A typology's roles are not
entities — they are **regions/prototypes** in that space (§4). Detection is: enumerate
candidate bindings of roles → entities, then **score each binding geometrically** (§3).

```
Transaction KG ──embed──►  shared operator space  ◄──roles/regions── Typology query graph
                                    │
                          candidate binding β: role → entity
                                    │
                     geometric binding score B(β) ∈ [0,1]  (calibrated, decomposed)
                                    │
              alert = (customer, typology, β, B(β), decomposition, provenance)
```

---

## 2. Typology as a query graph

A `TypologyPattern` (new `amlkg/binding/pattern.py`) has:

- **roles** `ρ_1..ρ_k` — named variables (e.g. `origin`, `intermediary`, `terminal`,
  `beneficiary`), each with an entity-type tag (Account/Counterparty/Customer) and an
  optional attribute profile (`has_risk_band=high`, `has_age_band=new`,
  `has_country∈high_risk`). The attribute profile defines the role's region (§4).
- **pattern edges** `Ω` — typed relation edges over roles, `(ρ_h, r, ρ_t)` with `r` from
  the shared transaction vocabulary (`sent_to`, `owns_account`, `owned_by`,
  `shares_*`, `related_to`, `closes_to`, attribute relations). Edges may be *fixed*
  (single hop) or *path* (variable-length `sent_to` chain, hop-bounded).
- **algebraic conditions** `Λ` — the relational identities the motif requires:
  - *composition/holonomy* — a `sent_to` path from `origin` to `terminal` should compose
    to the `closes_to` edge (circular flow, layering);
  - *inverse* — `owns_account`∘`owned_by` ≈ identity (ownership contradiction);
  - *symmetry* — `shares_address` is an involution (entity resolution).

The 12 existing typologies translate into this form; `typologies_kg/` already encodes the
structural patterns and constraints, so this is a re-expression, not new domain knowledge.
Start with `circular_flow` and `pass_through`; they exercise path-composition and
role-attribute conditions respectively.

---

## 3. The binding score (replaces the five components)

For a candidate binding `β` of typology `T`, every factor is in `[0,1]`, is a **calibrated
plausibility**, and is **named** (kept on the alert for audit). No hand weights.

**(a) Role membership** `m(ρ_i, β(ρ_i))` — does the bound entity fit the role's region?
Attribute-based (default): soft-AND over the role's required attribute edges of the
calibrated triple score `g(s(e, has_attr, value))`. Region-based (extension, §4): cap
membership. This recovers the old **structure/context** components as geometry.

**(b) Edge plausibility** `p(e)` — for each pattern edge `e=(ρ_h, r, ρ_t)` bound to
`(h,r,t)`, the calibrated relation score `g_r(s(h,r,t))`. Graded, not Boolean: a plausible
but unobserved edge still scores. This recovers **evidence/constraints** as geometry.

**(c) Algebraic consistency** `a(λ)` — for each condition `λ∈Λ`, map the operator residual
to `[0,1]`, e.g. `a = exp(-κ·ρ)`:
- circular flow / layering → holonomy or composition residual
  `ρ = ‖F_{sent_to}^{L} − F_{closes_to}‖ / ‖F_{closes_to}‖` (rotor flow store);
- ownership → inverse residual `‖g_{owns}·g_{owned} − 1‖` (rotor ownership store).
This recovers the **path** component as the book's diagnostics.

**Binding score** — a principled soft-AND (conjunction of a query graph, per the book's
region/caps chapter), *not* a weighted average:

```
B(β) = SOFT_AND( {m(ρ_i)}, {p(e)}, {a(λ)} )
```

Default: product of calibrated probabilities (conditional-independence assumption, the same
`risk_accumulation` primitive the library already uses). Ablate against a floored geometric
mean (robust to a single zero factor). The soft-AND operator and floors are a milestone
decision (M4), chosen by calibration quality (ECE/PR-AUC), never hand-tuned.

**Customer × typology score** `= max_β B(β)` — the single strongest binding, whose role map
is the alert's provenance. (Accumulate over bindings only if multiplicity itself is signal.)

**Why this is not a hack.** The five components are not stapled on; they are the *derived
factors* of one score computed from one methodology:

| Old hand-built component | Becomes |
|---|---|
| structure (Boolean pattern present) | role membership + edge plausibility (graded) |
| constraints (hand thresholds) | attribute-edge plausibility (calibrated) |
| path (hand sub-scores) | composition / holonomy residual (operator algebra) |
| context (hand weights) | role-region deviation / attribute contradiction |
| evidence (hand weights) | edge plausibility + ER embedding similarity |

The alert still decomposes into named factors, so auditability is preserved — but each
factor is geometric, learned and calibrated.

---

## 4. Role regions

A role is a region in the shared embedding space. Two constructions, prototype first:

1. **Attribute-defined (default).** The role's region is the conjunction of its required
   attribute edges. Membership = soft-AND of calibrated attribute-edge plausibilities.
   Needs no role labels; reuses the `has_*` relations already emitted by `gms/triples.py`.
2. **Cap/ellipsoid (extension, matches the book's regions chapter).** Fit an ellipsoid to
   the embeddings of entities that filled the role in bootstrap bindings; membership via
   power-of-point / real-radius admissibility (affine-first, per the book's established
   presentation). Needs role-labeled examples; use bootstrap bindings to seed.

Start with (1); add (2) as the explicit tie to the regions/caps chapter.

---

## 5. Candidate binding generation

Keep provenance and tractability; relax the Boolean filter:

- **Anchor-based enumeration.** Keep VF2 subgraph isomorphism (`amlkg/kg/engine.py`) but
  only on the *anchor* edges of the pattern (the must-exist backbone), so near-misses that
  fail soft constraints are still generated as candidates and scored geometrically.
- **KGE-proposed roles (extension).** Fill open roles by `rank_missing_tails` from the
  store, so the binder can propose entities for a role the graph does not explicitly link
  (undisclosed related party). This is discovery folded into binding.
- Hop-bound path edges; cap candidates per typology; `log()` any truncation (no silent caps).

The binder returns each `β` with its symbolic role→entity map — the audit trail regulators
need — alongside the geometric score.

---

## 6. Which stores train what (reuse `gms`)

`gms/` becomes the **substrate** (embeddings + operators + calibration primitives); the new
`binding/` package is the **engine** that consumes it. One binding score, fed by:

- `MixtureKGE` (structure-gated) → edge plausibility for the heterogeneous relations.
- `RotorModel` flow store → composition/holonomy residual for `sent_to`/`closes_to`.
- `RotorModel` ownership store → inverse residual for `owns_account`/`owned_by`.

All seeded (the `seed` plumbing is already in place). The three stores now feed **one**
decomposed score instead of three bolt-on sub-scores.

---

## 7. Calibration and decision (honest supervision)

The circularity we flagged (training `maps_to_typology` on the matchers' own alerts) is
**dropped**. Supervision is clean:

- label `y(customer, T)` = `SUSPICIOUS_GROUND_TRUTH` (analyst judgement).
- feature = the geometric binding score `B(β*)` (computed from structure + operators, not
  from the detector's own output).
- fit per-typology Platt/isotonic with a global fallback for thin typologies
  (`kge.calibrate`), report PR-AUC and ECE, threshold by action cost (`bayes_threshold`).

Because `B` is built from the graph and the operators, it is not re-predicting the detector,
so calibration and the benchmark are no longer contaminated.

---

## 8. Evaluation protocol

Compare three detectors on the labeled synthetic corpus, multi-seed (the seed plumbing
exists), report mean±range:

- **A** baseline five-component (`run_all_matchers`).
- **B** current `gms` bolt-on fusion (the thing this replaces).
- **C** geometric binding (this plan).

Metrics: customer precision/recall/FPR, overall precision/recall, PR-AUC, ECE. **Primary
target metric: near-miss recovery** — does **C** catch `C300` (the FN-bait the Boolean gate
misses) *without* adding false positives on the controls (`C100–C109`, `C200/201`)? That is
the honest, non-wash win a graded binding should deliver and the Boolean binder cannot.
Report it plainly whichever way it lands.

Ablations: soft-AND operator (product vs floored geometric mean); role region (attribute vs
cap); candidate generation (VF2-anchor vs KGE-proposed).

---

## 9. Module layout

```
amlkg/binding/
├── __init__.py       # lazy exports, kge optional-dependency guard (mirror gms/)
├── pattern.py        # TypologyPattern, Role, PatternEdge, AlgebraicCondition + registry
├── regions.py        # role membership: attribute-based (default), cap/ellipsoid (ext)
├── binder.py         # candidate binding generation (VF2-anchor + KGE-proposed), provenance
├── score.py          # decomposed geometric binding score B(β) + soft-AND
├── calibrate.py      # per-typology binding calibration vs ground truth (honest)
├── engine.py         # GeometricBindingEngine.run(T) -> alerts (score + decomposition + role map)
└── report.py         # investigator narrative from the decomposition
```

`gms/` stays as the substrate. The `gms` fusion helpers and the five-component matchers are
**kept for comparison** during migration (as the imperative matchers were kept next to the
KG-native engine), then retired once **C** is validated.

---

## 10. Book alignment (this is the methodology-true capstone)

Every mechanism maps to a chapter, which is why this matches the book where the current
bolt-on does not:

| Binding mechanism | Book chapter |
|---|---|
| edge plausibility via `F_r` | unified operator (ch9) |
| heterogeneous relations | mixture (ch10) / structure identification (ch11) |
| composition / inverse / holonomy | diagnostics (ch13) |
| role regions + soft-AND conjunction | regions/caps (frontiers) |
| calibration + cost thresholds | calibration chapter |

This should become the **real Ch15 capstone** (or Ch16), replacing the current bolt-on case
study: one investigation workflow that uses the entire operator toolkit as designed. The
notebook reproduces it; the chapter grades it by near-miss recovery, not a metric wash.

---

## 11. Phased build (with checkpoints)

- **M0 — spec.** `TypologyPattern` schema; translate `circular_flow` + `pass_through` into
  query-graph form (roles, edges, algebraic conditions).
  *Checkpoint:* the two patterns round-trip to the existing `typologies_kg` structural defs.
- **M1 — roles.** Attribute-based role membership on the trained `gms` store; unit-test
  membership on known entities (a high-risk offshore CP scores high on a `terminal` role).
- **M2 — binder.** Anchor-based candidate generation for the two typologies with provenance;
  compare candidate sets to VF2 (must be a superset that includes `C300`'s near-miss).
- **M3 — score.** Implement decomposed `B(β)`; wire mixture plausibility + rotor residuals;
  emit alerts for the two typologies. *Checkpoint:* seeded suspicious customers still alert;
  `C300` now gets a nonzero circular/pass-through binding score.
- **M4 — calibrate + eval.** Per-typology calibration vs ground truth; multi-seed A/B/C
  benchmark; measure `C300` recovery and control FPs. Decide soft-AND operator by ECE/PR-AUC.
- **M5 — scale.** Translate the remaining 10 typologies; full benchmark; ablations (§8).
- **M6 — write-up.** Methodology-true capstone chapter + reproducing notebook.

---

## 12. Risks and honest limits

- **Small graph.** Role regions, composition residuals and per-typology calibration are
  thin on the synthetic corpus; report as a prototype demonstration, not a benchmark claim.
- **Soft-AND collapse.** A single near-zero factor zeroes a product; use calibrated factors
  bounded away from 0 or a floored geometric mean. Decide by measurement (M4).
- **Enumeration cost.** VF2 on variable-length paths blows up; hop-bound and cap, and
  `log()` truncation.
- **Provenance.** The symbolic role→entity map must ride alongside the geometric score, or
  the audit trail regulators require is lost.
- **Honest result.** The win to target is near-miss recovery, not headline precision. If
  **C** is a wash on headline metrics like **B** was, say so; the contribution is then the
  principled derivation and graded binding, not a metric gain.

---

## 13. Open questions to resolve first (tomorrow)

1. **Role definition** — start attribute-based, or invest in cap/ellipsoid regions (closer
   to the book's regions chapter) from the outset?
2. **Soft-AND operator** — product (independence) vs floored geometric mean (robust). Pick
   after M4, but choose a default to build against.
3. **Candidate generation** — VF2-anchor only, or KGE-proposed roles from the start (folds
   discovery into binding but enlarges the candidate set)?
4. **Migration** — retire the `gms` fusion bolt-on immediately, or keep it as comparator
   **B** through M5?
5. **Home** — does this become the new Ch15, a new Ch16, or a research probe first
   (`KG-embedding/research/`) gated on the near-miss result?
```
