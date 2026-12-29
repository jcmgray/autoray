# Dispatch

- [Call an array function with `do`](do.md): Use a NumPy name, including dotted names such as `linalg.svd`.
- [Choose between `do`, `autoray.numpy` and `get_namespace`](namespace.md): Prefer a local `xp = ar.get_namespace(x)` for most code.
- [Look up a function once for repeated calls](get-lib-fn.md): Skip dispatch in a loop with `get_lib_fn`.
- [Which backend wins with mixed inputs?](infer-backend.md): Check the first argument, sequence dispatch and multi-array priorities.
- [Set a temporary default backend](backend-like.md): Scope a backend choice to a block or a thread.
- [`ImportError: autoray couldn't find function`](missing-function.md): Distinguish an unexpected backend from a missing operation.

```{toctree}
:hidden:

do
namespace
get-lib-fn
infer-backend
backend-like
missing-function
```
