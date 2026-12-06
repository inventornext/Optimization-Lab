# Development roadmap

## Phase 0 — Project foundation
- [ ] Create virtual environment and install the package in editable mode.
- [ ] Configure formatting, linting and tests.
- [ ] Agree on API contracts before implementing many algorithms.

## Phase 1 — Core abstractions
- [ ] Problem and objective evaluation counter
- [ ] Bounds and constraint representation
- [ ] OptimizationResult and stopping criteria
- [ ] Reproducible random-number generator policy
- [ ] Callback and history policy

## Phase 2 — First validated algorithms
- [ ] Nelder–Mead
- [ ] Gradient Descent
- [ ] BFGS or L-BFGS
- [ ] Differential Evolution
- [ ] Particle Swarm Optimization

## Phase 3 — Classical benchmarks
- [ ] Sphere
- [ ] Rosenbrock
- [ ] Rastrigin
- [ ] Ackley
- [ ] Griewank
- [ ] Schwefel

## Phase 4 — Research experiment infrastructure
- [ ] YAML/JSON experiment configurations
- [ ] Multiple independent runs and seed recording
- [ ] Evaluation-budget control
- [ ] CSV/JSON result export
- [ ] Convergence plots and summary statistics
- [ ] Statistical comparison methods

## Phase 5 — Advanced algorithms and CEC
- [ ] Add selected methods only after reading their original papers.
- [ ] Verify official CEC definitions, bounds, dimensions, budgets and evaluation rules.
- [ ] Audit licenses for reference implementations and data.
- [ ] Validate against trusted reference implementations.

## Phase 6 — Release and publication preparation
- [ ] API documentation and examples
- [ ] Reproducibility guide
- [ ] Citation metadata and software release
- [ ] Independent user testing
- [ ] Select an appropriate software-paper venue

Do not treat checked boxes as completed until tests and documentation support the claim.
