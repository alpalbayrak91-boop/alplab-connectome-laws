## Summary
Describe the change and scientific/engineering motivation.

## Verification
- [ ] `PYTHONPATH=src python3 -W error::DeprecationWarning -m unittest discover -s tests -v`
- [ ] `PYTHONPATH=src python3 -m alplab_connectome_laws.cli --verify-all`
