# Get the shape, size or number of dimensions of an array

Use [`ar.shape`](#autoray.autoray.shape), [`ar.ndim`](#autoray.autoray.ndim)
and [`ar.size`](#autoray.autoray.size) instead of attributes. They work where
a backend lacks the attribute or gives it another type. They also accept
nested lists and Python scalars.

```python
import autoray as ar
import numpy as np

x = np.ones((2, 3))
assert (ar.shape(x), ar.ndim(x), ar.size(x)) == ((2, 3), 2, 6)
assert ar.shape([[1, 2], [3, 4]]) == (2, 2)

assert ar.is_array(x) and not ar.is_array([1, 2])
assert ar.is_scalar(2.0) and ar.is_scalar(np.array(2.0))
```

`shape` reads only the first item at each level of a list, so it doesn't
detect ragged input. [`is_array`](#is_array) checks for a `shape` attribute.
[`is_scalar`](#is_scalar) accepts anything with zero dimensions, so a
zero-dimensional array is both.

`ar.conj`, `ar.transpose`, `ar.reshape`, `ar.real` and `ar.imag` are shortcuts
for the matching `do` calls. [`ar.dag(x)`](#autoray.autoray.dag) gives the
conjugate transpose (adjoint). It reverses all axes, so for a batch of
matrices swap the last two axes yourself.
