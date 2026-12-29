# Compile a graph from input shapes

Create a [`Variable`](#autoray.lazy.core.Variable) for each input shape.
Set `backend=` to the library that will supply the data. Build the graph
and pass its inputs and outputs to [`Function`](#autoray.lazy.core.Function).

```python
import autoray as ar
import numpy as np

x = ar.lazy.Variable((3, 2), backend="numpy")
gram = x.T @ x
assert gram.shape == (2, 2)

f = ar.lazy.Function(x, {"gram": gram, "total": ar.do("sum", x)})
a = np.arange(6.0).reshape(3, 2)
np.testing.assert_array_equal(f(a)["gram"], a.T @ a)
assert f(2 * a)["total"] == 30
```

A placeholder has no data to compute directly. Supply concrete arrays
in the traced order with matching shapes and backend. `Function` doesn't
check shapes, so a mismatch can raise or silently give a wrong result.

`Variable` has no backend by default. Operations that look up a library
function, such as `ar.do("sum", x)`, then raise
`TypeError: sequence item 0: expected str instance, NoneType found`.

By default, compilation evaluates constant subgraphs once. Set `fold_constants=False`
to leave that work in the function. Use `f.print_source()` to inspect
the generated Python.

For an existing Python function, try [`autojit`](autojit.md).
