# Why is `LazyArray.dtype` another lazy array?

A lazy array knows its shape. Reading `x.dtype` builds a node that will
look up the dtype when the graph runs. A `LazyArray` has no `device`
attribute. Pass a known dtype explicitly when creating a lazy constant.

```python
import autoray as ar

x = ar.lazy.Variable((2, 3), backend="numpy")
assert isinstance(x.dtype, ar.lazy.LazyArray)
zeros = ar.lazy.zeros(x.shape, backend=x.backend, dtype="float32")
assert ar.get_dtype_name(zeros.compute()) == "float32"
```

Lazy creation functions such as `zeros` default to NumPy. For
[`random.array` and `random.default_rng`](../random/lazy-generator.md),
a lazy `like=x` supplies the concrete defaults at execution.

[`get_namespace(x)`](#get_namespace) skips dtype and device inference for
lazy arrays. Keep graph nodes out of global cache keys. A cache would
retain their graphs, and distinct nodes can have identical string
representations.
