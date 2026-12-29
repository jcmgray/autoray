# Which backend wins with mixed inputs?

Check for an explicit `like=` first, then a [default backend](backend-like.md).
Otherwise most operations dispatch on the class of the first positional
argument. [`ar.infer_backend`](#infer_backend) reports that class's backend.

- `stack` and `concatenate` look at the first array in the sequence only.
- `einsum` considers all positional arguments. `matmul`, `add` and several
  other binary operations consider the first two.
- [`ar.infer_backend_multi`](#infer_backend_multi) prefers lazy arrays,
  then other array libraries, then NumPy, then Python builtins. Ties go
  to the first matching argument.

```python
import autoray as ar
import numpy as np

x = np.ones(3)
y = ar.lazy.array(x)
assert ar.infer_backend(x) == "numpy"
assert ar.infer_backend_multi(x, y) == "autoray.lazy"
assert isinstance(ar.do("add", x, y), ar.lazy.LazyArray)
```

If a sequence mixes backends, pass `like=` explicitly. Otherwise stacking a
NumPy array followed by a lazy array gives a NumPy object array without an
error.

```python
backend = ar.infer_backend_multi(x, y)
z = ar.do("stack", (x, y), like=backend)
assert isinstance(z, ar.lazy.LazyArray)
```

To change the rule for a function, [register a dispatcher](../registration/register-dispatch.md).

Dispatch chooses the function. To make inputs compatible before the call,
[convert them explicitly](../arrays/convert.md).
