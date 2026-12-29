# Convert an array to or from NumPy

Use [`ar.to_numpy(x)`](#autoray.autoray.to_numpy) to get a NumPy array from
any backend. For PyTorch this detaches the tensor and copies it to the CPU
if needed. Use [`ar.from_numpy`](#autoray.autoray.from_numpy) with `like=` to
go back.

```python
import autoray as ar
import numpy as np

x = np.ones(3, dtype="float32")
data = ar.to_numpy(x)
y = ar.from_numpy(2.0 * data, like=x)
assert y.dtype == x.dtype
```

An example array supplies the backend, dtype and device. With an array of
integers this casts them to the example's dtype, unlike
[`ar.to`](convert.md). Pass a backend name to keep the data's own dtype, or set
`dtype=` and `device=` explicitly.

The result may share memory with the input, so copy it before changing it in
place. A lazy array raises `TypeError: LazyArray objects cannot be converted
to numpy eagerly`. Call [`compute`](../lazy/array.md) first.
