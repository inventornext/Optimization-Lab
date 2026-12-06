# Project structure

| Path | Responsibility |
|---|---|
| `src/optlab/core/` | Problem, bounds, constraints, results, stopping rules, callbacks |
| `src/optlab/classical/` | Gradient-based and derivative-free classical methods |
| `src/optlab/evolutionary/` | GA, DE and selected DE/CMA-ES variants |
| `src/optlab/swarm/` | PSO and other swarm methods |
| `src/optlab/multiobjective/` | Multiobjective algorithms and result handling |
| `src/optlab/advanced/` | Advanced solver integrations and specialized methods |
| `src/optlab/utilities/` | Initialization, selection, repair and RNG utilities |
| `benchmarks/classical/` | Standard analytical test functions |
| `benchmarks/cec/` | Versioned CEC suites; verify official specifications before implementation |
| `benchmarks/engineering/` | Engineering and power-system test problems |
| `experiments/` | Configurations, runners, statistics, visualization and results |
| `docs/` | Theory, algorithm notes, benchmark protocols and bibliography |
| `tests/` | Unit, integration and benchmark-validation tests |

The package source lives under `src/optlab`. The `benchmarks/` directory is for benchmark definitions, reference material and experiment assets; reusable Python benchmark APIs may later be moved into the package if appropriate.
