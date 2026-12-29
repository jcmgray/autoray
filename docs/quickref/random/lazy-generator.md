# A compiled lazy function repeats its random draws

Lazy random draws are new in v0.11.1. To advance the stream
between calls, pass a concrete generator as `rng=` or use the shared state.
An integer seed or a seeded generator created inside the lazy graph
restarts the stream on each invocation.

```python
import autoray as ar
import numpy as np

x = ar.lazy.Variable((4,), backend="numpy")
rng = ar.do("random.default_rng", 7, like=x)
pair = ar.lazy.Function(x, (rng.normal(size=4), rng.normal(size=4)))
data = np.ones(4, dtype="float32")
a, b = pair(data)
assert a.dtype == data.dtype
assert not np.array_equal(a, b)
np.testing.assert_array_equal((a, b), pair(data))
```

To get new samples on each call, make a concrete generator first and pass it
with `like=x`.

```python
rng = np.random.default_rng(7)
sample = ar.lazy.Function(x, ar.do("random.array", (4,), rng=rng, like=x))
a, b = sample(data), sample(data)
assert a.dtype == data.dtype
assert not np.array_equal(a, b)
```

Without `like=x`, a concrete `rng` sets the backend. The draw then happens
once during tracing and stays constant. `ar.get_namespace(x).random.array`
also keeps the draw lazy, but doesn't take the dtype or device from `x`.

[`LazyGenerator`](#LazyGenerator) holds a single shape-`()` generator
node. Its draws depend on that node, so they share one stream within a
call. `random.array` and `random.default_rng` carry the lazy `like` into
the graph as `_like` and dispatch again with the concrete input at run time.

The rules differ for [`jax.jit` and `torch.compile`](compiled.md). See also
[how to keep draws out of constant folding](../lazy/add-operation.md).
