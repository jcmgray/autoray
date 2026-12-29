# Run tests for a particular backend

Developer entry. Use the `pytest` task for focused tests. It selects
`testpymid`. A bare `pixi run python` uses the default environment, which
doesn't include NumPy. Use an explicit environment for scripts.

```bash
pixi run pytest -- 'tests/test_autoray.py::test_basic[numpy-sum]' -v
pixi run -e testpymid python -c "import numpy, autoray"
```

Missing backends skip automatically. Select a backend environment to
exercise those cases and use `-rs` for skip reasons. On Linux, try the
PyTorch tests.

```bash
pixi run -e testtorch pytest -- tests/test_random.py -k torch -rs
```

Check the feature platforms in `pyproject.toml` before selecting `testcupy`,
`testjax`, `testmlx`, `testtensorflow` or `testtorch`. See
`.github/workflows/tests.yml` for the subset run in CI and the
[development guide](../../develop.md#running-the-tests) for full runs.
