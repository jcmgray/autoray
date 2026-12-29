# Choose between `do`, `autoray.numpy` and `get_namespace`

Prefer `xp = ar.get_namespace(x)` for most code. Bind it inside the function
or class that uses it. [`get_namespace`](#get_namespace) picks the backend
once, reuses function lookups and takes the default dtype and device for new
arrays from `x`.

```python
import autoray as ar
import numpy as np


def normalize(x):
    xp = ar.get_namespace(x)
    return x / xp.linalg.norm(x) + xp.zeros(x.shape)


class Shift:
    def __init__(self, x):
        self.xp = ar.get_namespace(x)
        self.offset = self.xp.ones(x.shape)

    def __call__(self, x):
        return self.xp.add(x, self.offset)


x = np.array([3, 4], dtype="float32")
assert normalize(x).dtype == Shift(x)(x).dtype == x.dtype
```

Namespaces are cached by backend, dtype and device, so calling `get_namespace`
in each function is cheap. Avoid binding one for a whole module, which would
fix the backend for every caller. [Some creation functions](../arrays/like.md)
don't inherit dtype, and lazy arrays supply only the backend.

Use the other forms when they fit better:

- `ar.do("sum", x)` for a single call or an operation chosen by name.
- `ar.numpy.sum(x)` for NumPy syntax that picks the backend on every call.
  `ar.get_namespace()` gives the same dynamic namespace.
- `ar.get_namespace("numpy")` for a known backend, with optional `dtype=` and
  `device=`. For mixed inputs, pass the name from
  [`ar.infer_backend_multi`](infer-backend.md).
- [`ar.DoFunc("sum")`](#DoFunc) for a single callable that picks the backend
  on every call.
- [`ar.get_lib_fn("numpy", "sum")`](get-lib-fn.md) for one function from a known
  backend.
