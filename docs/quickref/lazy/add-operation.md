# Add a lazy operation

Developer entry. Build a [`LazyArray`](#LazyArray) that records the
operation and infers its result shape without evaluating the inputs.

1. In `autoray/lazy/core.py` or the relevant submodule, record the backend,
   callable, arguments, keyword arguments and output shape. Include lazy
   dependencies from keyword arguments such as `where`. Test axes,
   broadcasting and `keepdims` where applicable.
2. Export public names in `autoray/lazy/__init__.py` as appropriate.
   [Composed names](../registration/compose.md) need an explicit
   `"autoray.lazy"` override.
3. Use `@lazy_cache("name")` for deterministic operations that can
   [share nodes](shared-intermediates.md). For random operations omit
   the decorator and set `_autoray_nonfoldable = True` on the callable
   stored in the node. This keeps `compute_constants` from freezing the
   result. See `autoray/lazy/random.py`.
4. Check the callable's `__name__` against `COSTS` in
   `autoray/experimental/complexity_tracing.py`. For work
   proportional to the output size, add the name to `_LINEAR_COSTS`. For
   anything else, add a function to both `COSTS` and `COST_SCALINGS`. The
   tests check that these have the same names.

Compare traced shapes and computed values with eager results in
`tests/test_lazy.py`. Check [cost](compute-cost.md) and repeated compiled
calls separately.
