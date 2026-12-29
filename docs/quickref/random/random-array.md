# Generate a random array like an existing array

Pass the shape first to [`random.array`](#random_array) (since v0.10.0)
and use `like=x` to match a floating-point or complex array. The default is a
standard normal sample. For a uniform interval, `loc` is the lower bound and
`scale` is the width.

```python
import autoray as ar
import numpy as np

x = np.zeros((2, 3), dtype="float32")
y = ar.do(
    "random.array", x.shape, like=x, rng=42, dist="uniform", loc=2, scale=3
)
assert y.dtype == x.dtype
assert np.all((2 <= y) & (y < 5))
```

For random signs use `dist="rademacher"`. With a complex dtype this
chooses among `1`, `-1`, `1j` and `-1j`. A complex normal sample has
unit total variance, half in each component. Raw `random.normal` may
only cast real draws to complex on some backends.

See [seed and generator choices](seed.md) and the
[random numbers guide](../../random.md).
