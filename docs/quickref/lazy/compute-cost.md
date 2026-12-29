# Estimate the cost of a lazy graph

Use the experimental [`compute_cost`](#compute_cost) before materializing
the graph. Pass `allow_missed=False` to raise if an operation has no
cost model.

```python
import autoray as ar
from autoray.experimental.complexity_tracing import compute_cost

a = ar.lazy.Variable((10, 3), backend="numpy")
b = ar.lazy.Variable((3, 5), backend="numpy")
c = a @ b
assert compute_cost((c, c), allow_missed=False) == 10 * 3 * 5
```

The matrix product estimate counts one unit per multiply-add. Use it
to compare arithmetic work across graphs. Pass all outputs together
so shared nodes count once. By default, unknown operations contribute
zero and trigger a warning.

To see how the cost scales with each dimension, trace with a different prime
number for each size and use `compute_cost_scalings`. It factors the cost of
each operation into powers of those sizes.

```python
from autoray.experimental.complexity_tracing import compute_cost_scalings

x = ar.lazy.Variable((7, 3), backend="numpy")
(op,) = compute_cost_scalings(x @ x.T, {"D": 7, "d": 3})[:1]
assert (op["name"], op["D"], op["d"]) == ("matmul", 2, 1)
```

`plot_scalings` takes the same arguments and plots the powers. It needs
matplotlib.

See [adding a lazy operation](add-operation.md) for registering a cost.
