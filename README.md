# Optimization-Lab

**A Reproducible Python Library for Classical and Modern Optimization Algorithms**

Optimization-Lab is a research-oriented project for studying, implementing, validating, and comparing optimization methods.

## Project goals
- Document the mathematical foundations of selected optimization methods.
- Implement algorithms with clear, testable interfaces.
- Provide classical test functions and carefully versioned benchmark suites.
- Support reproducible experiments and statistical comparisons.
- Provide engineering examples, initially including power-system applications.

## Current status
This repository is a scaffold. Placeholder modules are intentionally incomplete and must not be treated as working implementations.

## Development setup
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

## Design principles
1. Separate problem formulations, algorithms, benchmark definitions, and experiment runners.
2. Count objective-function evaluations consistently.
3. Use explicit random seeds and record experiment configurations.
4. Cite original algorithm papers and official benchmark specifications.
5. Record implementation deviations from published methods.
6. Do not claim CEC compliance until the official protocol and reference behavior have been verified.

## Planned initial scope
- Core problem/result abstractions and reproducible random-number handling.
- A small validated set of classical methods and population-based methods.
- Classical benchmark functions.
- Experiment runner, CSV output, plots, and statistical summaries.
- CEC suites added only after their official specifications, source licenses, and evaluation protocols are checked.

## Repository map
See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the directory guide and [ROADMAP.md](ROADMAP.md) for staged development.

## License
To be decided. Do not redistribute third-party benchmark code or data until their licenses and terms have been checked.
