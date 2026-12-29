# Inspect or plot a lazy graph

Call `show()` on an output to print its graph. Use the `history_*` methods for
operation counts and memory estimates. Do this before `compute()`, which
clears the graph.

```python
import autoray as ar

x = ar.lazy.Variable((3, 4), backend="numpy")
y = ar.do("tanh", x @ x.T)
y.show()
assert y.history_fn_frequencies()["matmul"] == 1
assert y.history_max_size() == 12
assert y.history_peak_size() == 33
```

Sizes count array elements, not bytes. `history_max_size` is the largest single
array. `history_peak_size` is the most held at once, assuming each array is
freed after its last use. It includes inputs unless you pass
`include_inputs=False`.

`y.plot()` draws the graph and needs matplotlib. `y.plot_graph()` also needs
networkx. `y.plot_history_size_footprint()` shows memory over time.

To visit the nodes yourself, loop over [`ar.lazy.ascend(y)`](#autoray.lazy.core.ascend) for
inputs first or [`ar.lazy.descend(y)`](#autoray.lazy.core.descend) for outputs first. Both accept
several outputs. For arithmetic work, [estimate the cost](compute-cost.md).
