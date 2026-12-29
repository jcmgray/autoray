# Autoray

Autoray is a lightweight library for writing backend agnostic array code, with
automatic dispatch, lazy tracing and compilation.

`ar.do("sum", x)`, the NumPy-style namespace and lazy tracing share the
same dispatch machinery. In examples and new array code, prefer
[`xp = ar.get_namespace(x)`](docs/quickref/dispatch/namespace.md), bound
inside the function or class that uses it. Use `do` for one-off calls.

Keep Autoray usable without any array library installed. Import optional
backends only when needed.

Start with the [quickref](docs/quickref/index.md) for tasks, concepts,
troubleshooting and design decisions. Update affected entries in the same
change, following the [quickref spec](docs/quickref-spec.md) and
[project instructions](docs/develop.md#quickref-entries). See also the
[AI policy](docs/develop.md#ai-policy).

## Where to look

- [Public API](autoray/__init__.py) and [lazy exports](autoray/lazy/__init__.py)
  define the two public namespaces. Keep imports and `__all__` in sync.
- [Dispatch and registration](autoray/autoray.py) handle backend selection,
  function lookup, namespaces, conversions, trees and random numbers. See
  [dispatch](docs/quickref/dispatch/index.md), [arrays and trees](docs/quickref/arrays/index.md),
  [registration](docs/quickref/registration/index.md) and
  [random numbers](docs/quickref/random/index.md).
- [Lazy graphs](autoray/lazy/core.py) and [compilation](autoray/compiler.py)
  share tracing logic. See [lazy computation](docs/quickref/lazy/index.md).
- Lazy versions of [linear algebra](autoray/lazy/linalg.py) and
  [random](autoray/lazy/random.py) functions, and [graph drawing](autoray/lazy/draw.py),
  have their own modules. [Complexity tracing](autoray/experimental/complexity_tracing.py)
  estimates cost from lazy graphs. See [compute cost](docs/quickref/lazy/compute-cost.md).
- [Gradient support](autoray/grad.py) defines `stop_gradient` for each backend.
- [Project configuration](pyproject.toml) defines Python support, Pixi tasks,
  environments and Ruff settings. Check the [CI matrix](.github/workflows/tests.yml)
  for platform coverage and [test helpers](tests/conftest.py) for backend support.

## Making changes

Check `git status` and read the relevant code before editing. Preserve
unrelated changes. If guidance has drifted, follow the implementation and
project configuration and update the affected docs.

- [Measure dispatch overhead](docs/quickref/development/benchmark.md) before
  adding work to common lookups.
- Preserve thread locking and restoration of backend contexts on exceptions.
  [Clear affected caches](docs/quickref/registration/invalidate-caches.md) when
  adding a cache or registration hook.
- Add [focused backend tests](docs/quickref/development/gen-params.md)
  and record [known limitations](docs/quickref/development/xfails.md) centrally.
- Match neighboring code. Use NumPy-style public docstrings and concise
  lowercase comments without a final full stop. Update the [guides](docs/index.md)
  and [unreleased changelog](docs/changelog.md) for user-visible changes. Give
  each changelog bullet one unwrapped line, naming the public API and what
  users can now do.
- Leave generated versions, coverage reports, built docs and distributions
  to the build tools. If dependencies or environments change, regenerate the
  tracked `pixi.lock` with Pixi.

## Verification

Run Pixi tasks from the repository root. Start with focused tests and the
[relevant backend environment](docs/quickref/development/test-environments.md).
Run the full suite for changes to shared code or public APIs.

```bash
pixi run pytest -- tests/test_autoray.py
pixi run -e testpynew test
pixi run lint
```

Tests for missing backends skip, so check with `-rs` that yours ran. For
scripts use `pixi run -e testpymid python`, since the default environment
doesn't include NumPy.

Skip the main tests and lint for Markdown or docstring edits. Run
`pixi run pytest -- tests/test_quickref.py` for quickref changes,
`pixi run docs` for documentation or docstring changes and
`pixi run build-test` for packaging changes. See the
[development guide](docs/develop.md) for setup, formatting and releases.
