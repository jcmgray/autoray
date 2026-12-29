# Development


## Contributing

Contributions to `autoray` are very welcome, whether they are bug reports,
documentation fixes, examples, tests, or new features. If you are planning a
larger change, opening an issue first is often the easiest way to check the
approach before spending too much time on implementation.

Please also read the
[`autoray` Code of Conduct](https://github.com/jcmgray/autoray/blob/main/CODE_OF_CONDUCT.md).

Things to check if new functionality is added:

1. Ensure functions are unit tested. Use `gen_params()` from
   `tests/conftest.py` to parametrize over backends, dtypes, and function
   variants. If a backend cannot support the new behaviour, register the
   limitation in the `XFAILS` dict in `tests/conftest.py` rather than
   scattering `pytest.xfail()` calls across test files.
2. Ensure functions have
   [NumPy-style docstrings](http://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_numpy.html).
3. Ensure code is formatted and linted with `pixi run lint`.
4. Add to `autoray/__init__.py` and `"__all__"` if appropriate.
5. Do **not** import backend libraries (`numpy`, `torch`, `jax`, ...) at
   module level — `autoray` has no runtime dependencies by design. Import
   them lazily inside functions and cache the result with
   `@functools.cache` where appropriate.
6. Add to changelog and elsewhere in docs.


### AI Policy

Please treat the [numpy AI policy](https://numpy.org/devdocs/dev/ai_policy.html) as a rough guide.


## Quickref entries

Keep the [quickref](quickref/index.md) in sync with changes to the code.
Follow the [quickref spec](quickref-spec.md). Keep the local copy identical
to the [upstream README](https://github.com/jcmgray/quickref).

- Give each question one Markdown file under `docs/quickref/`. Add its link,
  one-line summary and hidden toctree entry to the parent `index.md`. For a
  new top-level topic, copy its summary into `docs/llms.txt` and prefix its
  link with `_sources/quickref/`.
- Use NumPy for runnable examples when possible. Each page's `python` blocks
  run in order in a fresh namespace and temporary directory. If a block needs
  an optional backend or deliberately raises, explain why and mark it
  `python quickref-skip`.
- Run `pixi run pytest -- tests/test_quickref.py` to check snippets, headings,
  indexes, toctrees, relative links and `llms.txt`. Run `pixi run docs` to
  check [API cross-references](#referencing-functions-and-methods).

```{toctree}
:hidden:

Quickref spec <quickref-spec>
```


## Development Setup

`autoray` uses [pixi](https://pixi.sh) to manage development environments
and reproducible tasks. The environments and tasks are defined in
`pyproject.toml`, which is the source of truth for the commands below.

After cloning the repository, install the pixi environments from the project
root:

```bash
git clone https://github.com/jcmgray/autoray.git
cd autoray
pixi install
```

You can then run project tasks with `pixi run ...`. For example, to run a
short Python command inside the default test environment:

```bash
pixi run -e testpymid python -c "import autoray as ar; print(ar.__version__)"
```


## Running the Tests

Testing `autoray` is handled by pixi tasks. The most common commands are:

```bash
pixi run -e testpynew test    # full suite with coverage, matches CI
```

The `test` task expands to:

```bash
pytest tests/ --cov=autoray --cov-report=xml --verbose --durations=10
```

For a narrower check, use the `pytest` task (which runs in the
`testpymid` environment) and forward arguments after `--`:

```bash
pixi run pytest -- tests/test_autoray.py
pixi run pytest -- tests/test_autoray.py::test_basic -v
pixi run pytest -- tests/test_autoray.py::test_basic[numpy-sum] -v
pixi run pytest -- -k "test_mgs" -v
```

To run the full suite in a specific environment, use `-e`:

```bash
pixi run -e testpyold test
pixi run -e testpymid test
pixi run -e testpynew test
pixi run -e testjax test
pixi run -e testtorch test
pixi run -e testtensorflow test
pixi run -e testmlx test
```

Backends that are not installed in the active environment are
automatically skipped, and functions that are not supported by a given
backend are recorded in the `XFAILS` registry in `tests/conftest.py`
(applied both at parametrize time and at test time).


## Formatting the Code

`autoray` uses [`ruff`](https://docs.astral.sh/ruff/) to format imports
and code style. Use the predefined pixi tasks rather than running the
tools directly:

```bash
pixi run lint
pixi run format
```

The `format-all` task also runs notebook cleanup with `squeaky`:

```bash
pixi run format-all
```


## Building the docs locally

The documentation dependencies are managed by pixi. To build, clean, and
serve the docs locally, use:

```bash
pixi run docs
pixi run docs-clean
pixi run docs-serve
```

The local server hosts the built docs at
`http://localhost:8000/`. The generated HTML is in `docs/_build/html/`.

On ReadTheDocs, the build is driven by `.readthedocs.yml` and uses the
dedicated `readthedocs` pixi task.


### Referencing functions and methods

The API docs are generated with
[`sphinx-autoapi`](https://sphinx-autoapi.readthedocs.io/en/latest/), which
documents each object only where it is *defined*, not where it is re-exported.
References should either use the full path or a short suffix-matching form:

- In MyST markdown, use a link with a leading `#`: `` [`do`](#do) ``,
  `` [`LazyArray.ascend`](#LazyArray.ascend) ``. This is the preferred form,
  since it also renders cleanly as plain markdown.
- In a docutils role, use a leading `.`: `` {func}`.do` ``,
  `` {meth}`.LazyArray.ascend` ``. Roles are typed, so prefer them in
  docstrings and to disambiguate a name that matches more than one object.

Keep enough trailing components to be unambiguous. If a bare name still
matches several objects, qualify it further or give an explicit title.


## Minting a release

`autoray` uses
[`hatch-vcs`](https://github.com/ofek/hatch-vcs) to derive the version
from git tags, and [GitHub Actions](https://github.com/jcmgray/autoray/actions)
to publish to [PyPI](https://pypi.org/project/autoray/). To mint a new
release:

1. Make sure all the
   [tests are passing on CI](https://github.com/jcmgray/autoray/actions/workflows/tests.yml).
2. `git tag` the release with the next `vX.Y.Z`.
3. Push the tag to GitHub: `git push --tags`. The `pypi-release.yml`
   workflow will build the sdist and wheel and upload them to the
   [PyPI **test** server](https://test.pypi.org/project/autoray/).
4. If the test-pypi build looks good, create a GitHub release from the
   tag. Publishing the release triggers the same workflow to upload to
   the [PyPI **production** server](https://pypi.org/project/autoray/).
5. The [`conda-forge/autoray-feedstock`](https://github.com/conda-forge/autoray-feedstock)
   repo should automatically pick up the new PyPI release and build a
   new [conda package](https://anaconda.org/conda-forge/autoray); the
   recipe should only need to be manually updated if there are, for
   example, new dependencies.

Alternate manual release steps (after tagging):

1. Remove any old builds: `rm -rf dist/*`
2. Build the sdist and wheel: `python -m build`
3. Upload using twine: `twine upload dist/*`
