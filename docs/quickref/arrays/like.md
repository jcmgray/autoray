# Create an array with the same dtype and device

Pass `like=x` to a creation routine such as `zeros`. Supply the desired
shape separately. A backend name like `"numpy"` selects the library alone.

```python
import autoray as ar
import numpy as np

x = np.ones((3, 4), dtype="float32")
y = ar.do("zeros", ar.shape(x), like=x)
assert y.shape == x.shape and y.dtype == x.dtype

xp = ar.get_namespace(x)
assert xp.ones(5).dtype == x.dtype
assert xp.ones(5, dtype="float64").dtype == np.float64
```

An explicit keyword wins over an inherited default. Which keywords are
inherited depends on the [routine and backend](../registration/creation.md).
`arange`, `linspace`, `random.normal` and `random.uniform` take only the
backend from `like`, so pass `dtype=` yourself. `array` and `asarray` may keep
the input data's dtype. For random samples that match `x`, use
[`random.array`](../random/random-array.md).

Use [`ar.to`](convert.md) to change an existing array. Lazy inputs have
[no static dtype](../lazy/dtype.md).
