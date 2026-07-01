# Two-Graph Geometric Binding for AML Detection

This chapter develops anti-money-laundering detection as a binding problem between
two knowledge graphs. A typology is a query graph of typed pattern edges and
algebraic conditions over abstract roles; a customer's transaction subgraph is
the evidence; and an alert is a binding of the query graph's roles onto concrete
entities, scored by a calibrated geometric quantity derived from the operator
algebra. The construction
reuses the operator store of the earlier chapters as its substrate: the mixture
model of the operator-mixture chapter supplies entity vectors and per-relation
operators, the rotor models supply the composition and inverse diagnostics of the
diagnostics chapter, and the region calculus of the frontiers chapter supplies
role membership.

The development is incremental and every step is reproducible from the code in
this repository. The sections below follow the build order. Each states what the
step defines, gives a worked example against the synthetic corpus, and lists the
commands that reproduce it. All numbers are from the module-scoped store trained
with embedding dimension `32`, seed `0`, and 60 epochs on the synthetic dataset
with controls included; a different seed or dimension moves the magnitudes but
not the qualitative result.

The package layout is

```
amlkg/binding/
├── pattern.py    # query-graph schema: roles, pattern edges, algebraic conditions
├── patterns.py   # the starter typologies in query-graph form
├── regions.py    # role membership as rounds (projection round, covariance ellipsoid)
├── binder.py     # candidate binding generation (later section)
├── score.py      # the decomposed geometric binding score (later section)
├── calibrate.py  # per-typology calibration against ground truth (later section)
└── engine.py     # the detection engine (later section)
```

with `amlkg/gms` as the operator substrate.

## The two graphs

Detection binds a query graph into an evidence graph, so the two objects are
distinct in kind, and it is worth making the distinction concrete before the
formalism.

The **transaction knowledge graph** is grounded: every triple relates concrete
entities or a concrete entity to a literal attribute value. It is produced by
`amlkg.gms.triples.build_triples`, which emits the shared vocabulary the embedding
store trains on. On the synthetic corpus it contains 739 triples over 14
relations. Representative triples are

```
(c001, owns_account, a001)                  ownership
(a001, owned_by, c001)                       ownership, the inverse direction
(a001, sent_to, p002)                        funds flow
(p004, closes_to, p006)                      a closing edge of a cycle
(c006, related_to, p006)                     entity resolution
(p002, has_country, country:highriskland)    attribute to a literal
(p002, has_risk_band, risk_band:high)         attribute to a literal
(p002, has_age_band, age_band:new)            attribute to a literal
(c002, shares_address, c003)                 a symmetric link
```

Entity identifiers are the lowercased bare form; literal attribute values carry a
`prefix:value` form so that a value such as `risk_band:high` is a single node in
the shared space.

The **typology query graph** is a schema-level object: its subjects and objects
are roles, which are variables, not entities. It carries the same relation
vocabulary but over roles. For the rapid pass-through typology the pattern triples
are

```
(originator,  owns_account, hub_account)     anchor
(source,      sent_to,      hub_account)      anchor, the inbound leg
(hub_account, sent_to,      destination)      anchor, the outbound leg
```

together with the role `destination` carrying an attribute profile
`has_risk_band = high` and `has_age_band = new`.

Detection is the binding of the roles of the query graph onto entities of the
transaction graph, followed by a geometric score of that binding. A pass-through
binding for the customer `C300`, for example, maps `originator` to that customer,
`hub_account` to its account, and `destination` to a counterparty in a high-risk
jurisdiction. The remainder of the chapter constructs the pieces this requires.

Reproduction:

```python
from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.graph.transaction import build_transaction_kg
from amlkg.gms.triples import build_triples

ds = build_synthetic_dataset(include_controls=True)
kg = build_transaction_kg(ds)
triples = build_triples(kg)          # 739 grounded triples over 14 relations
```

## A typology as a query graph

A typology is expressed as a `TypologyPattern` (`amlkg/binding/pattern.py`) with
three parts.

**Roles** are named variables, each tagged with one or more entity types from the
transaction graph — `Customer`, `Account`, `Counterparty`, `Transaction`,
`Vendor`, `Recipient` — and an optional attribute profile. A role admits several
types where the symbolic definition does: the inbound `source` of a pass-through
may be a counterparty or an account, and the outbound `destination` may be a
counterparty, a vendor or a recipient. The attribute profile is a conjunction of
`has_*` conditions, for instance `has_risk_band = high`, and it defines the role's
membership region, treated in the next section. A `RegionKind` records whether the
region is realized as a covariance ellipsoid or an attribute projection round.

**Pattern edges** are directed and typed, `(ρ_h, r, ρ_t)`, with `r` drawn from the
shared transaction vocabulary. An edge is *fixed* — a single typed hop — or a
*path*, a variable-length `sent_to` chain bounded by `[min_hops, max_hops]`. An
edge is flagged *anchor* when it belongs to the must-exist backbone the binder
uses for candidate generation; edges that are not anchors are scored but are not
required to bind, so a near-miss that fails a soft edge is still generated as a
candidate and scored geometrically.

**Algebraic conditions** are the relational identities the motif requires, each
mapped to an operator residual at scoring time. Four kinds are defined:
composition, holonomy, inverse and symmetry. A composition condition asserts that
a relation path composes to a single target relation — a `sent_to` chain that
should compose to `closes_to` — and it is scored by the rotor flow residual
`‖F_{sent\_to}^{L} − F_{closes\_to}‖ / ‖F_{closes\_to}‖`. An inverse condition
asserts that two relations are mutual inverses, `owns_account` and `owned_by`, and
is scored by the ownership store's inverse residual. A symmetry condition asserts
that a relation is an involution, `shares_address`, and is scored by the
mixture-store diagnostic. The condition carries a sharpness `κ` used to map the
residual `ρ` to a plausibility `a = exp(−κρ)`; the sharpness is a calibration
parameter, fixed later by calibration quality, not a hand weight.

The schema validates against the shared vocabulary. A pattern edge naming a
relation outside `RELATION_VOCAB`, a path edge on any relation other than
`sent_to`, or a condition referencing an unknown role each raise at construction.

### The two starter typologies

Two typologies exercise the two distinct condition families. Circular flow
exercises path composition; rapid pass-through exercises role-attribute regions.

**Circular flow** re-expresses the symbolic definition `TYP_CIRCULAR_FLOW`. An
originating customer's account sends funds along a `sent_to` chain of two to four
hops that returns to a related entity. Its query graph is

```
roles:   originator:Customer   origin:Account   terminal:Account

edges:   (originator, owns_account, origin)          [anchor]
         (origin,     sent_to,      terminal)        [anchor, 2–4 hops]
         (origin,     closes_to,    terminal)        [soft]
         (terminal,   related_to,   originator)      [soft]

condition: composition  sent_to^L should compose to closes_to over (origin, terminal)
```

**Rapid pass-through** re-expresses `TYP_PASS_THROUGH`. Inbound funds arrive at a
customer's hub account and move outbound to a fresh, high-risk destination. Its
query graph is

```
roles:   originator:Customer   hub_account:Account   source:Counterparty
         destination:Counterparty  [region: has_risk_band=high, has_age_band=new]

edges:   (originator,  owns_account, hub_account)     [anchor]
         (source,      sent_to,      hub_account)     [anchor]
         (hub_account, sent_to,      destination)     [anchor]

conditions: none
```

Pass-through carries no algebraic condition. Its discriminating power is the
`destination` role region together with the plausibility of the inbound and
outbound `sent_to` edges.

### The round-trip and the missing time gate

Each query graph is a re-expression of an existing symbolic definition, not new
domain knowledge, so it round-trips: the same typology identifier, an anchor role
of type `Customer`, relations drawn only from the shared vocabulary, and the
structural backbone of the symbolic pattern represented — a hop-bounded `sent_to`
path for circular flow, an inbound-hub-outbound triple for pass-through. The test
`tests/test_binding_pattern.py` pins these correspondences.

One element of the symbolic definitions does not survive the translation, and its
absence is deliberate. The symbolic pass-through matcher gates on elapsed time
with a hard three-day window, and the symbolic circular-flow matcher gates on a
fourteen-day window. Elapsed time is a transaction-level quantity that the
`sent_to` operator does not carry, so no time gate is representable in the query
graph. The synthetic fixture `C300` is a genuine pass-through whose outbound leg
occurs six days after the inbound leg; the symbolic matcher's three-day gate
rejects it, and it is a designed false negative for that matcher. In the query
graph the discriminating power sits in the `destination` region and the edge
plausibilities, none of which reference elapsed time, so `C300` binds and receives
a nonzero score. The legitimate control `C200`, a real-estate escrow with rapid
disbursements, stays low for a different reason: its destinations are domestic,
established and low-risk, so they fall outside the `destination` region. Recovery
of `C300` without lighting the controls is the target the later benchmark measures.

Reproduction:

```python
import amlkg.binding as binding

binding.register_starter_patterns()
p = binding.get_pattern("TYP_PASS_THROUGH")
print(p.anchor_role)                                  # originator
print([(e.from_role, e.relation, e.to_role) for e in p.anchor_edges()])
print([(a.relation, a.value) for a in p.role_index()["destination"].attributes])
```

## Role membership as regions

A role is a region in the shared embedding space, not a point. The frontiers and
unified-operator chapters give the construction the library runs: a round is an
ellipsoid `E(c, A) = { x : (x − c)^T A (x − c) ≤ 1 }`, a point is its radius-zero
case, and a relation transports a round by the operator pushforward. Membership is
the power of the point, `1 − (x − c)^T A (x − c)`, the affine-space form of the
conformal cap test.

The region of an **attribute-defined** role is built by *existential projection*.
For each required attribute edge `(e, has_r, t)`, the round of plausible heads is
the literal `t` pulled back through the relation operator `F_r(x) = M_r x + c_r`:

$$
 \mu_r = F_r^{-1}(t) = M_r^{-1}(t - c_r), \qquad
 A_r = M_r^{\top} M_r, \qquad
 q_r(x) = (x - \mu_r)^{\top} A_r (x - \mu_r) = \lVert F_r(x) - t\rVert^2 .
$$

`μ_r` is computed by `GeometricOperator.inverse` and `M_r` by probing the operator
on the identity — geometric algebra run as linear algebra, with Cayley and
Woodbury underneath, never a multivector. Each round is normalized by a radius
`ρ_r²`, the median of `‖F_r(e) − t‖²` over the relation's known heads, so the
round's scale is the spread of its true members rather than a hand-set constant.

The role's region is the **meet** of its attribute rounds. In the log-linear
(information) form the joint membership is the product of the per-round cap
memberships,

$$
 m(x) = \prod_r \exp\!\Big(-\tfrac12\, q_r(x)/\rho_r^2\Big)
      = \exp\!\Big(-\tfrac12 \sum_r q_r(x)/\rho_r^2\Big),
$$

which is at once the book's soft-AND of cap memberships and the information-form
meet, because `Σ_r q_r(x) = (x − μ)^T A (x − μ) + D` with `A = Σ A_r`,
`μ = A^{-1} Σ A_r μ_r`. The residual `D` is the amount by which the rounds fail to
agree at the meet center — the **admissibility** of the meet — so the joint
membership already carries it, and `admissibility = exp(−½ D)` is reported for the
audit trail. A non-informative attribute is a near-singular round (the operator's
small singular value opens a wide "don't care" direction), so it contributes
little to the sum and cannot collapse the product; the meet needs no floor.

There is no sample-covariance fit on raw entity vectors. A profile-less role
(`origin`, `terminal`, `hub_account`) carries no attribute round and is neutral
(membership 1) until a region is transported to it from a binding; fitting a
covariance ellipsoid to the raw vectors of an attribute class was tried and does
not generalize (leave-one-out membership becomes class-independent), because the
attribute distinction is carried by the relation operator, not the raw geometry.

For the pass-through `destination` role — the meet of the `has_risk_band=high`,
`has_age_band=new` and `has_geo_risk_band=high` rounds — membership ranks high-risk
offshore counterparties above clean domestic ones (seed 0, benchmark corpus):

```
 cp     jurisdiction     risk  age          | membership
 p301   highriskland     high  new          |  0.231     (the C300 destination)
 p002   highriskland     high  new          |  0.248
 p009   offshorecenter   high  new          |  0.280
 p001   us               low   established   |  0.199
 p004   us               low   established   |  0.170
 p100   us               low   established   |  0.193
```

with `admissibility(destination) = 0.43`. This projection round is parameter-free
— read directly off the store — and its separation is real but modest, because the
operators were trained by the ranking objective alone. The default region the
engine uses is the trained **cap-admissibility detector** (see "Training the
geometry" below), which sharpens the same region so that `p301` sits inside and
every clean US destination sits outside; the projection round is the methodology-
pure baseline that motivates it.

Reproduction (the parameter-free projection round):

```python
from amlkg.binding.patterns import pass_through_pattern
from amlkg.binding.regions import RoleRegionModel
from amlkg.binding.engine import build_benchmark_dataset
from amlkg.graph.transaction import build_transaction_kg
from amlkg.gms.model import GeometricStoreConfig, train_geometric_store
from amlkg.gms.score import GeometricScorer

kg = build_transaction_kg(build_benchmark_dataset())
store = train_geometric_store(kg=kg, config=GeometricStoreConfig(dim=32, seed=0, train={
    "mode": "1vsall", "batch_size": 256, "lr": 1e-3, "weight_decay": 0.0,
    "epochs": 50, "eval_every": 50, "entropy_weight": 0.0}))
regions = RoleRegionModel(GeometricScorer(store))
role = pass_through_pattern().role_index()["destination"]
print(regions.membership(role, "p301"))   # high-risk destination of C300
print(regions.membership(role, "p001"))   # clean domestic counterparty
print(regions.admissibility(role))
```

The checkpoint tests for this section are in `tests/test_gms_regions.py`.

## Enumerating candidate bindings

A binding is a map from the roles of a query graph to concrete entities of the
transaction graph. Candidate generation enumerates these maps, and it is the step
that decides which cases reach the score at all. The construction here enumerates
against the anchor edges alone and leaves every soft constraint to the score,
which is what admits the near-misses a Boolean subgraph-isomorphism gate rejects.
Candidate generation produces bindings and their provenance; it assigns no score.

### The evidence graph

The binder operates over the shared-vocabulary triple set rather than the raw
transaction graph, so entity identifiers and relations match the store the score
reads and no translation is needed. `EvidenceGraph.from_kg`
(`amlkg/binding/binder.py`) indexes the triples into forward and reverse
adjacency, `out[r][h]` and `inn[r][t]`; records each entity's transaction-graph
types; builds the `sent_to` graph used for path edges; and maps each account to
its owning customer. On the synthetic corpus the `sent_to` graph has 348 edges
over 391 typed entities. Around the account of the `C300` fixture the evidence is

```
owns_account⁻¹(a300) = {c300}     sent_to → a300 = {p300}     a300 → sent_to = {p301}
```

the owning customer, the inbound sender, and the single observed outbound
destination.

### Anchor-based enumeration

Enumeration is a backtracking search over the anchor edges. It seeds the role of
highest anchor-edge degree with every entity of that role's admitted types, then
repeatedly extends along an anchor edge that has exactly one endpoint bound: a
fixed edge follows the forward or reverse adjacency of its relation, and a path
edge enumerates the simple `sent_to` paths from the bound head with hop count in
the edge's bounds. A candidate must match its role's types and must not reuse an
already-bound entity. When every role is bound the search verifies that all anchor
edges hold and emits a `Binding` carrying the role→entity map, the flow path of
each path edge, the anchor customer, and the set of roles filled by prediction.
Enumeration is bounded: a per-node path cap and a per-typology candidate cap both
log a truncation warning rather than dropping candidates silently.

For rapid pass-through the binder emits 15 bindings over 7 candidate customers,
`{c001, c004, c008, c012, c106, c200, c300}`. The binding for `C300` is

```
roles      : {originator: c300, hub_account: a300, source: p300, destination: p301}
provenance : [TYP_PASS_THROUGH] destination=p301, hub_account=a300, originator=c300, source=p300
```

The symbolic pass-through matcher does not report `C300`, because its outbound leg
falls outside the three-day window; the binder generates it, because no anchor
edge references elapsed time. This is the concrete form of the recovery the whole
construction targets. The remaining candidates are the anchored customers the
matcher does report together with near-misses such as `c200`, the legitimate
escrow, which the score is left to separate.

The relationship to the symbolic engine is a superset. Across both starter
typologies the set of customers the binder generates a candidate for contains
every customer the symbolic engine matches, and for pass-through it additionally
contains `C300`. For circular flow the binder generates the designed cycle of the
`C006` fixture,

```
[TYP_CIRCULAR_FLOW] origin=a006, originator=c006, terminal=p006  |  origin->terminal: a006->p004->p005->p006
```

a two-to-four hop `sent_to` path that returns to the related party `p006`,
alongside non-closing near-misses whose paths do not reach a related entity. The
soft closure and the composition condition are not applied here; they are scored.

### KGE-proposed roles

A role can be filled by the store's ranked predictions rather than an observed
edge, which folds discovery into binding. Given a set of anchor bindings,
`proposed_bindings` refills a named role from the top-ranked tails of a relation
out of an already-bound entity — the plausible destinations of an account under
`sent_to` — keeping those that match the role's types and are not the observed
filler, and flagging the role as proposed. From the `C300` hub the store proposes
destinations the account is embedding-predicted to pay although no such payment is
recorded:

```
[TYP_PASS_THROUGH] destination=r002*, hub_account=a300, originator=c300, source=p300   proposed={destination}
[TYP_PASS_THROUGH] destination=r041*, hub_account=a300, originator=c300, source=p300   proposed={destination}
[TYP_PASS_THROUGH] destination=v009*, hub_account=a300, originator=c300, source=p300   proposed={destination}
```

The asterisk marks the proposed role in the provenance, so an alert built from a
proposed binding is distinguishable from one built entirely from observed edges.

Reproduction:

```python
from amlkg.binding.patterns import pass_through_pattern
from amlkg.binding.binder import EvidenceGraph, Binder
from amlkg.data.synthetic import build_synthetic_dataset
from amlkg.graph.transaction import build_transaction_kg

kg = build_transaction_kg(build_synthetic_dataset(include_controls=True))
evidence = EvidenceGraph.from_kg(kg)

binder = Binder(pass_through_pattern(), evidence)
bindings = binder.bindings()
c300 = next(b for b in bindings if b.anchor_customer == "c300")
print(c300.provenance())
```

The checkpoint tests for this section are in `tests/test_gms_binder.py`.

## Scoring a binding

The score of a candidate binding is a single quantity in `[0, 1]` computed from
the operator store, together with the named factors it is built from. The factors
fall into three families, each a calibrated plausibility, and the score is their
soft conjunction:

$$
 B(\beta) = \operatorname{SOFT\_AND}\big(\{m(\rho)\},\ \{p(e)\},\ \{a(\lambda)\}\big).
$$

`BindingScorer.score` (`amlkg/binding/score.py`) returns the value and the three
factor dictionaries, so an alert decomposes into the reasons for its score.

**Role membership** ``m(ρ)`` is the meet-of-projection-rounds membership of the
previous section. An attribute-defined role scores by the meet of its attribute
rounds; a profile-less role contributes membership 1, so it does not constrain the
score until a region is transported to it.

**Edge plausibility** ``p(e)`` is graded only where plausibility is informative.
An **observed anchor edge is evidence** — the binding exists because that edge was
observed — so it contributes factor 1 and is not re-scored; re-scoring an observed
edge let a calibration artifact on a held-out functional triple zero a whole
binding. Plausibility is the calibrated mixture-store score only for **soft edges**
and for edges incident to a **KGE-proposed role**, which are predicted rather than
observed; a path edge takes the geometric mean of its per-hop plausibilities.

**Algebraic consistency** ``a(λ)`` maps each condition's operator residual ``ρ``
to a plausibility ``a = e^{-κ ρ}``. For a composition condition the residual is the
rotor flow store's ``cycle_point_residual`` — the per-cycle holonomy of the origin
transported around the loop — which is discriminative once the flow rotors are
trained with the path-consistency objective (see "Training the geometry" below).

The conjunction is the soft-AND of the factors — their product, the book's ranking
conjunction under conditional independence. Robustness to a single near-zero
factor is supplied inside the role region by the meet (a non-informative attribute
is a wide "don't care" round), not by a floored mean, so no factor is
hand-weighted. The score of a customer under a typology is the maximum binding
score over that customer's candidates, ``max_β B(β)``, and the maximizing binding
is the alert's provenance.

### A worked binding

The pass-through binding for `C300` (seed 0, benchmark corpus) scores as follows.
Its three edges are all observed anchors, so they are evidence and the score rests
on the destination region membership:

```
B(β) = 0.231
  m[destination]                          = 0.231     (meet of the destination rounds)
  m[originator], m[hub_account], m[source] = 1.000    (profile-less, neutral)
  p[originator-owns_account->hub_account] = 1.000     (observed anchor = evidence)
  p[source-sent_to->hub_account]          = 1.000
  p[hub_account-sent_to->destination]     = 1.000
  (no algebraic condition for pass-through)
```

The value is exactly the product of the factors. Taking the maximum binding per
customer gives the customer-level pass-through scores

```
c008: 0.280
c001: 0.248
c200: 0.245
c300: 0.231
c004: 0.203
c106: 0.178
```

`C300` receives a nonzero score, in the band of the seeded suspicious customers
and above the pure negative control `c106`. It does **not** rank above the
adversarial escrow `c200`, whose destinations are also scored by the same region;
that separation is not robust here, and the reason is the one stated below — the
attribute operators are trained by ranking alone. The score is graded: the
near-miss is neither rejected nor treated as certain, but ranked by how well its
binding fits the query graph.

For circular flow the composition condition and the soft closure edges carry the
score, since the observed flow path is evidence. The designed cycle of the `C006`
fixture is the top circular-flow alert, and its decomposition shows the graded
factors:

```
c006: B=0.605   a[chain_composes_to_closure]=0.688
                p[origin-closes_to->terminal]=0.881   p[terminal-related_to->originator]=0.999
```

Reproduction:

```python
from amlkg.binding.engine import build_benchmark_dataset, build_substrate, GeometricBindingEngine
from amlkg.graph.transaction import build_transaction_kg

kg = build_transaction_kg(build_benchmark_dataset())
substrate = build_substrate(kg, seed=0, dim=32, epochs=50)
scores = GeometricBindingEngine(substrate).score_all()
print(scores["TYP_PASS_THROUGH"]["c300"].explain())
print(scores["TYP_CIRCULAR_FLOW"]["c006"].explain())
```

The checkpoint tests for this section are in `tests/test_gms_binding_score.py`.

## Training the geometry: objective-specialized detectors

Read off a store trained by the ranking objective alone, the geometric signals are
weak: the destination region separates high-risk from clean counterparties only
slightly, and a holonomy loop residual does not rank real cycles above random paths
(area under the ROC curve near one half). This is not a flaw in the scoring
construction. The heterogeneous-relations chapter shows that a router optimizing
the ranking score recovers no structure while posting a *higher* rank metric — a
score does not reward correct structure — so the geometry must be imposed by a
constraint on the architecture, hard as a frozen assignment or soft as a penalty in
the loss. The soft form names exactly the terms these regions and residuals need: a
symmetry term, a composition term, a path-holonomy residual, and a region-radius
regularizer.

Since detection is organized by typology, the objective is specialized by typology:
each typology's geometric definition — its role regions and algebraic conditions —
is also the training objective of a store dedicated to detecting it. The objectives
are self-supervised on the graph's own structure, so the scarce analyst labels are
spent only on the final calibration.

### The circular-flow holonomy detector

Circular flow is defined by a closed loop, so its detector trains the flow rotors
with a path-consistency and holonomy objective on the observed cycles
(`amlkg/gms/rotor.py`, `train_rotor_flow_store(..., path_consistency=True)`):

$$
 \mathcal{L}_{\text{path}} = \tfrac{1}{|P|}\sum_{P}\Big[\,d\big(\text{sandwich}(R_{\text{sent}}^{L}, e_{\text{origin}}),\ e_{\text{terminal}}\big) + \mu\,e^{-\alpha L}\big\lVert R_{\text{sent}}^{L} R_{\text{closes}}^{-1} - I\big\rVert\,\Big].
$$

The first term makes the origin transport along the `sent_to` chain onto the
terminal; the second makes the composed chain rotor match the `closes_to` rotor.
The score reads the per-cycle residual `cycle_point_residual` — how far the origin
lands from the terminal after transport around the loop — through `a = e^{-\rho}`.

Trained, the residual separates the designed `C006` cycle from random circular
candidates at AUC 0.83, against 0.36 for the same residual on the untrained store.
End to end, `C006` is the top circular-flow alert on three of five seeds; the
residual losses are to shell-cluster customers whose chains are genuinely
cycle-like, not to random paths.

### The pass-through cap-admissibility detector

Pass-through is defined by a fresh, high-risk, foreign destination, so its detector
trains a cap per attribute value (`amlkg/gms/cap.py`) — a learned ball of learned
radius about a learned center — with authorized heads inside the cap and sampled
negatives outside by a margin:

$$
 \mathcal{L}_{\text{cap}} = \lambda_{\text{pos}}\,\text{softplus}\big(\alpha(d-\rho)\big) + \lambda_{\text{neg}}\,w\,\text{softplus}\big(\alpha(\rho+m-d)\big) + \lambda_s\,\rho^2 .
$$

Learnable embeddings are necessary: a cap fitted on the fixed ranking-trained
vectors cannot separate attribute classes the base embedding did not already
separate. The destination role membership is the meet — the product — of the caps
of its three attribute conditions.

Trained, the destination cap places `C300`'s HighRiskLand destination `p301` inside
the region and every one of `C200`'s clean US destinations outside it: the
membership separates the high-risk fresh foreign counterparties from the clean
domestic ones at AUC 1.00 across five seeds, against the modest separation of the
untrained projection round.

The cap detector generalizes to the other region-defined typologies with no new
machinery: `corridor_shift` reuses it on `has_geo_risk_band = high`, and
`multi_tier_layering` on a high-risk terminal at the end of a 3–5 hop chain.

### The shell-cluster ER-consistency detector

A shell cluster is a set of entities that are entity-resolution equivalent — one
party under many names, linked by the symmetric `shares_*` relations. Its
geometric signature is **co-location**: co-referent entities occupy a tight round.
The detector (`amlkg/gms/cluster.py`) trains the `shares_*` rotors with a link
objective (transport a member onto its co-referent) and a symmetry objective (the
relations are involutions, `R² ≈ I`), so a genuine cluster's members embed close
together while an accidental group spreads out. Membership of a connected
component is its co-location tightness, calibrated against the spread of observed
co-referent pairs.

Trained, the designed shell cluster `c002–c005` co-locates at mean pairwise
distance 0.46 against 5.4 for random same-size groups — tightest in every seed.
Detection alone flags the whole component, so the alert **anchors at the
flow-origination head** — the member whose account is a source but not a
destination in the intra-cluster flow (`c002`, the chain head) — which recovers
exactly the ground-truth anchor. The same detector serves `vendor_ring` (anchored
at the customer *paying into* an address-sharing vendor cluster) and
`hidden_related_party` (a payment to a terminal ER-co-located with the originator
that should be arm's-length).

### Numeric constraints: phase encoding and cumulative scoring

The affine operator does not count, so the aggregate typologies' signals —
transaction count, fan-out degree, amounts parked just under a reporting line — are
not operator quantities. They are handled by **phase encoding**
(`amlkg/binding/phase.py`): a numeric value is placed on an S¹ great circle,
`θ(v)=π\,\mathrm{clamp}((v-v_{\min})/(v_{\max}-v_{\min}))`, and a threshold decision
is a soft *angular* comparison with a margin, the scale set to bracket the
threshold. Phase encoding preserves the continuous value (no quantization) and is
deterministic (no learned region over one exemplar); on `ach_microstructuring` it
ranks the true account first deterministically, where a quantized band literal
scored by a cap ranked it 2.4th and varied by seed.

The aggregate typologies carry several such numeric categories — near-threshold
amount, fan-out and fan-in degree — and combine them by **cumulative (additive)
scoring**, the practitioner style in which each indicator contributes to a tally,
rather than a soft-AND product. This is the one place the score is a sum rather
than a conjunction, chosen because it is how investigators read a multi-indicator
alert.

## Calibration and near-miss evaluation

Supervision is the analyst ground truth `SUSPICIOUS_GROUND_TRUTH`: the label of a
`(customer, typology)` pair is whether an analyst would call it alert-worthy. The
feature is the customer's binding score, computed from the graph and the trained
operators, so the calibrated score does not re-predict a detector's own output. A
per-typology Platt calibrator maps the score to a probability, and the decision
threshold is the cost-based `bayes_threshold` (`0.40` for the `raise_alert` action).

The primary target is the near-miss: recovery of the `C300` pass-through, whose
outbound leg falls six days after the inbound and so evades the symbolic matcher's
three-day gate, *without* new false positives on the controls. `C300` is held out
of the calibrator so its recovery is judged by a calibrator that never saw its
label.

Across five seeds on the benchmark corpus:

```
detector                    C300 recovered   control FPs   pass-through PR-AUC
A  symbolic matcher              no (gate)         0              —
C  geometric binding             yes               0            0.88
```

- **Near-miss recovery.** `C300`'s pass-through score ranks above the adversarial
  escrow control `C200` on all five seeds and above every control on all five; it
  clears the cost threshold on three of five. The symbolic matcher reports `C300`
  on neither typology. Both keep the controls clean.
- **Calibration.** Pass-through PR-AUC is 0.88 (range 0.68–0.95), ECE 0.07;
  circular-flow PR-AUC is 0.48 (range 0.07–1.00), ECE 0.03. Pass-through, whose cap
  detector separates sharply, calibrates well; circular flow, whose signal is the
  harder holonomy residual, is partial and seed-variable — reported as it stands.

The contribution is now concrete rather than a prototype caveat: `C300`, invisible
to the Boolean gate, is recovered as a graded, decomposed, auditable alert that
ranks above the adversarial control, because the pass-through operators were trained
with the objective that sharpens the destination region.

Reproduction:

```python
from amlkg.binding.engine import build_benchmark_dataset, build_substrate, GeometricBindingEngine
from amlkg.binding.calibrate import near_miss_recovery
from amlkg.graph.transaction import build_transaction_kg

kg = build_transaction_kg(build_benchmark_dataset())
scores = GeometricBindingEngine(build_substrate(kg, seed=0, dim=32, epochs=50)).score_all()
r = near_miss_recovery(scores, kg)
print(r.c300_probability, r.c300_recovered, r.control_false_positives)
```

The checkpoint tests are in `tests/test_gms_holonomy.py`, `tests/test_gms_cap.py`
and `tests/test_binding_calibrate.py`.

## Benchmark across the typology set

Ten of the twelve typologies are translated to query-graph form and scored by four
geometric mechanisms, each trained with the objective that rewards its geometry:
the **cap** (pass-through, corridor shift, multi-tier layering), the **holonomy**
residual (circular flow), **ER-consistency** co-location (shell cluster, vendor
ring, hidden related party), and **phase encoding with cumulative scoring** (ACH
micro-structuring, professional intermediary, treasury concentration). The
symbolic engine (A) is compared to the geometric binding engine (C) on the
enlarged corpus over three seeds (`amlkg/binding/benchmark.py`).

```
typology                   C PR-AUC   A recall   C300 recovery
ach_microstructuring          1.00      1.00        A: missed (3-day gate)
shell_cluster                 1.00      1.00        C: recovered 2/3 seeds
vendor_ring                   1.00      1.00
pass_through                  0.93      0.75      customer level (any typology):
hidden_related_party          0.81      1.00        A recall 1.00, control FP 2
multi_tier_layering           0.67      1.00        C recall 0.79, control FP 2
corridor_shift                0.63      1.00
circular_flow                 0.61      1.00
prof_intermediary             0.33      1.00
treasury_concentration        0.14      1.00
```

Three readings, stated plainly.

**The near-miss is the result.** `C300` is invisible to the symbolic matcher by
construction — its outbound leg falls outside the three-day gate — and the
geometric binding recovers it on two of three seeds, at the same control
false-positive count as the symbolic engine. One methodology-derived score
recovers a case twelve hand-built matchers cannot, and matches or exceeds the
symbolic ranking on seven of the ten typologies.

**Ranking is the honest metric, not recall at a fixed threshold.** `shell_cluster`,
`vendor_ring` and `ach_microstructuring` reach PR-AUC 1.00 — the positive is ranked
first — yet their recall at the `raise_alert` cost threshold is zero, because a
per-typology Platt calibrator fit on a *single* positive cannot push even the
top-ranked score past 0.40. The ranking is correct; the fixed-threshold recall is
an artifact of one-positive calibration, which a triage threshold or per-typology
thresholding removes.

**Two typologies are genuinely weak, and for a stated reason.**
`professional_intermediary` (0.33) and `treasury_concentration` (0.14) are scored
by counts alone, and counts are not discriminative here — many customers clear a
fan-out of three, and the concentration account has no fan-in in this corpus. They
need the destination-risk cap category beside the count, which the framework
supports but these patterns do not yet carry.

The whole is a prototype on a small synthetic corpus, reported as such: the
contribution is the methodology-true derivation — one operator substrate, trained
per typology with the objective its geometry demands, scoring a decomposed
auditable binding — and the near-miss recovery it delivers, not a headline metric
on this corpus. The benchmark is reproduced by `amlkg.binding.benchmark.run_benchmark`
and checked in `tests/test_binding_benchmark.py`.
