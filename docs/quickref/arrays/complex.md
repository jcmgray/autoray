# Build a complex array from real and imaginary parts

Use `xp.complex(re, im)` with a [namespace](../dispatch/namespace.md), or
`ar.do("complex", re, im)` for a single call. Give both parts as arrays with
the same shape and dtype, since some backends require this. `re * 0.0` makes a
matching zero.

To build a small matrix from a parameter, get the parameter's namespace and
stack the entries. This works for concrete and traced arrays.

```python
import autoray as ar
import numpy as np


def rx(phi):
    xp = ar.get_namespace(phi)
    zero = phi * 0.0
    c = xp.complex(xp.cos(phi / 2), zero)
    s = xp.complex(zero, -xp.sin(phi / 2))
    return xp.stack([xp.stack([c, s]), xp.stack([s, c])])


u = rx(np.array(0.3))
np.testing.assert_allclose(u @ ar.dag(u), np.eye(2), atol=1e-12)
```

Avoid `array` on a list of traced values, since that can give an object array
or lose gradients. `ar.do("complex", re, im)` picks the backend from the real
part only. If that is a Python number, pass `like=`.

Use `ar.real(x)` and `ar.imag(x)` to split an array again.
