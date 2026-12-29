# Call an array function with `do`

Pass the operation name to [`ar.do`](#autoray.autoray.do), followed by
the arguments you would give NumPy. Install the library that provides your
arrays. Autoray itself has no required runtime dependencies.

```python
import autoray as ar
import numpy as np

x = np.arange(6.0).reshape(3, 2)
u, s, vh = ar.do("linalg.svd", x)
assert u.shape == (3, 2)
np.testing.assert_allclose((u * s) @ vh, x, atol=1e-12)
```

Autoray defaults to the reduced SVD (`full_matrices=False`). For a tall
matrix this saves the extra columns of `u`. Request `full_matrices=True`
explicitly if the backend supports it.

SciPy names work too where the backend has them, such as
`ar.do("scipy.linalg.expm", x)` for NumPy, CuPy and JAX. NumPy arrays need
SciPy installed.

For more than a call or two, prefer
[`xp = ar.get_namespace(x)`](namespace.md) inside your function or class. It
reuses function lookups and supplies dtype and device defaults.
