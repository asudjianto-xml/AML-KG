# amlkg — Two-Graph Knowledge-Graph AML Detection

[![CI](https://github.com/asudjianto-xml/AML-KG/actions/workflows/ci.yml/badge.svg)](https://github.com/asudjianto-xml/AML-KG/actions/workflows/ci.yml)

A reference implementation of the two-graph AML detection architecture for
commercial banking. The library models suspicious-activity typologies as
small knowledge-graph patterns and scores customer activity against them
using a five-component decomposition: structure, constraints, path, context,
and evidence.

## Install

From GitHub:

```bash
pip install git+https://github.com/asudjianto-xml/AML-KG.git
```

For development:

```bash
git clone https://github.com/asudjianto-xml/AML-KG.git
cd AML-KG
pip install -e ".[dev]"
pytest
```

Dependencies: `numpy`, `pandas`, `networkx`, `matplotlib`, `scikit-learn`.

## Quick start

```python
import amlkg

ds = amlkg.build_synthetic_dataset()
kg = amlkg.build_transaction_kg(ds)
matches = amlkg.run_all_matchers(kg)
alerts = amlkg.alerts_dataframe(matches)
print(alerts.head())
```

Geometry-enabled pipeline:

```python
from amlkg import build_geometry_enabled_pipeline, build_synthetic_dataset, build_transaction_kg

kg = build_transaction_kg(build_synthetic_dataset())
pipeline = build_geometry_enabled_pipeline(kg)
matches = pipeline.run_matchers(kg)
leads = pipeline.discover_leads(kg)
benchmark = pipeline.benchmark(kg)
```

This geometry stack now includes:

- a broad heterogeneous `MixtureKGE` memory for plausibility and discovery
- a rotor flow store for circular-path composition
- a rotor ownership store for inverse contradiction on `owns_account` / `owned_by`

## Documentation

- **[`docs/user_guide.md`](docs/user_guide.md)** — install, three-minute
  tour, calibration workflow, customizing scoring, end-to-end script.
- **[`docs/technical.md`](docs/technical.md)** — architecture: two graphs,
  five-component scoring, imperative vs KG-native matcher paths,
  scoring extensions (NAICS / documents / source reliability / PSI /
  calibration), extension points.
- **[`docs/api.md`](docs/api.md)** — module-by-module reference: every
  public function and class with signatures and brief descriptions.
- **[`docs/capstone_geometric_aml.md`](docs/capstone_geometric_aml.md)** —
  capstone chapter framing for the truthful hybrid geometric AML system.

## Tutorials

- **`notebooks/aml_two_graph_tutorial.ipynb`** — introductory tour: build the
  two graphs, run all 12 matchers, inspect a single alert, aggregate to
  customer level, validate via synthetic injection.
- **`notebooks/advanced_scoring_tutorial.ipynb`** — deep dive on the
  evidence and context sub-scores: NAICS-based industry mismatch, real
  document support, per-source reliability ratings, history-change PSI,
  and Platt / isotonic calibration of final scores.
- **`notebooks/aml_geometric_capstone.ipynb`** — capstone case study:
  train the geometry-enabled AML pipeline, inspect path geometry and
  contradiction signals, surface discovery leads, and compare baseline
  versus geometry-enabled alerts.

## What's in `amlkg/`

```
amlkg/
├── data/synthetic.py        # deterministic tutorial dataset (customers, txns, docs)
├── graph/transaction.py     # Transaction KG builder + cached lookup maps
├── typologies/              # 12 imperative matchers
├── typologies_kg/           # KG-native typology definitions
├── kg/engine.py             # KG-native DetectionEngine
├── scoring/                 # 5 component-score helpers
│   ├── components.py        #   structure / path
│   ├── context.py           #   context + customer-history PSI
│   └── evidence.py          #   ER + completeness + source + document + temporal
├── naics.py                 # NAICS hierarchical compatibility
├── source_reliability.py    # per-source reliability ratings
├── history_psi.py           # Population Stability Index primitives
├── calibration.py           # Platt + isotonic calibrators
├── validation/              # ground-truth labels + metrics + injection
└── reporting/               # narrative builders + matplotlib viz
```

## Versioning

| Version | Highlights |
|---|---|
| **0.2.0** (current) | NAICS-based industry mismatch with declared supply chains; real document support replacing narrative keyword search; per-source reliability ratings; history-change PSI; Platt / isotonic calibration with per-typology coverage. |
| 0.1.0 | Initial release: 12 imperative matchers + KG-native engine, five-component scoring, validation harness. |

## License

MIT — see [`LICENSE`](LICENSE).
