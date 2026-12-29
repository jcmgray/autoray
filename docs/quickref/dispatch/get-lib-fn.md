# Look up a function once for repeated calls

Infer the backend, then get the function with
[`ar.get_lib_fn`](#get_lib_fn). Calling the result skips dispatch, which
helps in loops over small arrays.

```python
import autoray as ar
import numpy as np


def chain(*arrays):
    backend = ar.infer_backend_multi(*arrays)
    matmul = ar.get_lib_fn(backend, "matmul")
    out = arrays[0]
    for x in arrays[1:]:
        out = matmul(out, x)
    return out


x = np.array([[1, 1], [0, 1]])
np.testing.assert_array_equal(chain(x, x, x), [[1, 3], [0, 1]])
```

Use [`infer_backend(x)`](infer-backend.md) if all inputs share a backend.
Neither function uses the [default backend](backend-like.md).

A saved function doesn't take `like=`, inherit dtype or device, or pick up a
later registration. In most code, prefer a [namespace](namespace.md) bound in
the function or class. It also reuses lookups and doesn't have these limits,
apart from `like=`.
