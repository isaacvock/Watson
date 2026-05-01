# Watson
Trying to make installation on Sherlock "elementary"

## General workflow for Sherlock Python environments

For complex scientific Python environments on Sherlock that cannot be easily one-shot installed with conda/mamba:

1. Start from a clean `venv`. Gives pip full control/ownership over package installation/metadata.
2. Load explicit modules.
3. Upgrade `pip`, `setuptools`, and `wheel`.
4. Install fragile compiled dependencies first.
5. Use `--only-binary=:all:` aggressively.
6. Avoid accidental source builds.
7. Manually stage known problematic dependencies.
8. Use `--no-deps` for root packages when dependency resolution is known to be dangerous.
9. Run `pip check`.
10. Save `pip freeze` and module state.
11. Add smoke tests for the actual workload.
