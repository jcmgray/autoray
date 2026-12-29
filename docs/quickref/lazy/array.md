# Defer a computation with `lazy.array`

Wrap existing data with [`ar.lazy.array`](#autoray.lazy.core.array).
Operations on the result build a graph. Inspect shapes or the history
before calling [`compute`](#autoray.lazy.core.compute).

```python
import autoray as ar
import numpy as np

x = ar.lazy.array(np.arange(6).reshape(2, 3))
y = ar.do("sum", x, axis=1, keepdims=True)
assert y.shape == (2, 1)
assert y.history_num_nodes() == 2
np.testing.assert_array_equal(y.compute(), [[3], [12]])
```

Computing stores the results on the nodes and clears their operations
and dependencies. Pass multiple outputs together to `ar.lazy.compute`
to evaluate a whole tree.

For a shape without data or repeated calls with new inputs, use
[`Variable` and `Function`](function.md).
