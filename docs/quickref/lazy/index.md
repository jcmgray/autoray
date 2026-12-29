# Lazy computation and compilation

- [Defer a computation with `lazy.array`](array.md): Wrap concrete inputs, inspect the graph and compute once.
- [Compile a graph from input shapes](function.md): Use `Variable` placeholders and `Function` to evaluate new inputs.
- [Share repeated lazy operations](shared-intermediates.md): Reuse identical nodes while tracing one or more outputs.
- [Inspect or plot a lazy graph](inspect-graph.md): Print the nodes, count operations and estimate peak memory.
- [Compile an existing function with `autojit`](autojit.md): Choose a compiler and understand when the Python trace is reused.
- [Pass options to an `autojit` compiler](compiler-options.md): Use `compiler_opts` and choose between `torch:trace` and `torch:compile`.
- [Estimate the cost of a lazy graph](compute-cost.md): Check for missing operations and count shared dependencies once.
- [Why is `LazyArray.dtype` another lazy array?](dtype.md): Distinguish static shapes from dtype and device information.
- [Add a lazy operation](add-operation.md): Developer entry on shape inference, dependencies, caching and cost models.

```{toctree}
:hidden:

array
function
shared-intermediates
inspect-graph
autojit
compiler-options
compute-cost
dtype
add-operation
```
