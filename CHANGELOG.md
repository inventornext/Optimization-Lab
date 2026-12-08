# Changelog

## 0.2.0 (2026-12-08)
- Rewrote the project from an empty scaffold into a working library.
- 12 optimizers with one shared interface: random search, PSO, GWO, GA, DE, JADE, L-SHADE,
  CMA-ES, (1+1)-ES, Solis-Wets, Nelder-Mead, SQP.
- 12 classical benchmark functions with optional shifted optima.
- `compare()` with equal budgets and shared seeds, summary tables, average ranks,
  Friedman test, Wilcoxon rank-sum with Holm correction, convergence and box plots, CSV export.
- Strict evaluation budget enforced by the library, not by each optimizer.
- Tests and GitHub Actions CI.
