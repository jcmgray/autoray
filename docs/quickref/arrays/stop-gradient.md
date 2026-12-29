# Stop gradients through part of a calculation

Use [`ar.stop_gradient`](#autoray.grad.stop_gradient) on the intermediate
that should be treated as constant. For example, scaling by a detached
norm keeps the gradient through the numerator only.

```python
import autoray as ar
import numpy as np


def rescale(x):
    norm = ar.do("linalg.norm", x)
    return x / ar.stop_gradient(norm)


x = np.array([3.0, 4.0])
np.testing.assert_allclose(rescale(x), [0.6, 0.8])
```

Use a nonzero vector here. With PyTorch the gradient of
`rescale(x).sum()` at this input is `[0.2, 0.2]`. The implementation
uses `detach()` for PyTorch and the native stop-gradient operation for
JAX and TensorFlow. NumPy simply returns the input unchanged.

Lazy arrays don't support this operation. Tracing it, including with
`autojit(backend="python")`, raises `ImportError: autoray couldn't find
function 'stop_gradient' for backend 'autoray.lazy'.` Use the array library's
own [compiler](../lazy/autojit.md) instead.
