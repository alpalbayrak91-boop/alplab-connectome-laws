## Summary
Briefly describe what this pull request changes and why.

## Related Issue
Closes # (if applicable)

## Verification
- [ ] `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python3 -W error::DeprecationWarning -m unittest discover -s tests -v` passes locally
- [ ] `PYTHONPATH=src python3 -m alplab_connectome_laws.cli --verify-all` passes locally
- [ ] Lean 4 files (if modified) pass `lean --trust=0 -DwarningAsError=true`
- [ ] Changes follow `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`

## Local Test Output
Paste the summary line of your local test run.
