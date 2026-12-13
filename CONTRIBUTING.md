# Contributing to alplab-connectome-laws

Thank you for contributing to `alplab-connectome-laws`.

## Local Verification
Run the core verifier and CLI checks before opening a pull request:

```bash
PYTHONPATH=src python3 -W error::DeprecationWarning -m unittest tests/test_alplab_connectome_laws.py tests/test_provenance_audit.py tests/test_community_health_profile.py -v
PYTHONPATH=src python3 -m alplab_connectome_laws.cli --verify-all
```

## Pull Requests
- Branch from `main` and scope each PR to a single verified change.
- Include deterministic unit tests (avoid bare `assert` statements stripped under `python3 -O`).
- All contributions are licensed under the MIT License in `LICENSE`.
