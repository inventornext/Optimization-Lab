# Testing strategy

- Unit tests: mathematical operators, bounds, constraints and individual algorithm steps.
- Integration tests: optimizer + problem + result + stopping criteria.
- Benchmark validation: known optima and comparison with trusted references.
- Reproducibility tests: same seed and environment should reproduce deterministic runs where expected.

Avoid brittle tests that assert exact floating-point trajectories across different numerical libraries or hardware.
