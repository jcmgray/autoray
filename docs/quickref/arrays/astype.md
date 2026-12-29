# Cast an array or get its dtype name

Use [`ar.astype`](#autoray.autoray.astype) for an explicit cast and
[`ar.get_dtype_name`](#get_dtype_name) for a portable dtype string.

```python
import autoray as ar
import numpy as np

indices = np.arange(4)
values = ar.astype(indices, "float32")
assert ar.get_dtype_name(values) == "float32"
assert ar.get_dtype_name(ar.astype(values, "int32")) == "int32"
assert ar.get_common_dtype(values, 1j * values) == "complex64"
```

[`ar.to`](convert.md) leaves integer and boolean arrays unchanged, so moving
a batch to a new precision keeps indices and masks usable. Use `astype` to
cast those.

[`ar.get_common_dtype`](#get_common_dtype) returns the smallest of `float32`,
`float64`, `complex64` and `complex128` that suits all the arrays.
[`ar.to_backend_dtype("float32", like=indices)`](#to_backend_dtype)
looks up the native dtype and falls back to the string if lookup fails.
