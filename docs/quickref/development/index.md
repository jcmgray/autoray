# Development

- [Run tests for a particular backend](test-environments.md): Find the Pixi environment when an import fails or tests skip.
- [Parametrize a backend test with `gen_params`](gen-params.md): Cover dtypes, operation variants and prerequisites at collection time.
- [Record an expected backend failure in `XFAILS`](xfails.md): Distinguish missing dependencies from unsupported signatures.
- [Benchmark dispatch overhead](benchmark.md): Compare warm lookups against the base commit in the same environment.

```{toctree}
:hidden:

test-environments
gen-params
xfails
benchmark
```
