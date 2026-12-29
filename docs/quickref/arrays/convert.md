# Convert arrays to a backend, dtype or device

Use [`ar.to`](#autoray.autoray.to) with an example array, a target string
or explicit `backend=`, `dtype=` and `device=` keywords. Explicit keywords
override the corresponding parts of the target.

```python
import autoray as ar
import numpy as np

x = np.ones(3)
batch = {"data": [x, x], "index": np.arange(3), "name": "train"}
out = ar.to(batch, "numpy-float32")
assert out["data"][0].dtype == np.float32
assert out["data"][0] is out["data"][1]
assert out["index"].dtype == batch["index"].dtype
assert out["name"] == "train"
```

For example, `ar.to(batch, "torch-float32-cuda:0")` needs PyTorch and an
available CUDA device. Transfers between libraries
[go through NumPy](to-numpy.md).
For a move within a backend, use [`ar.to_device`](#to_device).

`to` casts between floating and complex types only.
[Cast an integer array explicitly](astype.md) if needed.
