# Compile an existing function with `autojit`

Decorate a function that uses Autoray operations with
[`@ar.autojit`](#autoray.compiler.autojit). Use `backend="python"` to trace on
the first call and reuse a compiled lazy graph on subsequent calls.

```python
import autoray as ar
import numpy as np


@ar.autojit(backend="python")
def row_sums(x):
    return ar.do("sum", x, axis=1)


x = np.arange(6).reshape(2, 3)
np.testing.assert_array_equal(row_sums(x), [3, 12])
np.testing.assert_array_equal(row_sums(x + 1), [6, 15])
```

The Python compiler caches one trace per array backend and doesn't check
later shapes. A new shape can raise or silently give a wrong result, for
example if the function divides by `x.shape[0]`. Compile the function again
for each input shape or structure.

It also traces every argument, including plain Python values. Passing an
axis, flag or string can raise `IndexError: tuple index out of range`, and so
can an `if` on a computed value. Bind fixed options before compiling.

```python
from functools import partial


def reduce_sum(x, axis):
    return ar.do("sum", x, axis=axis)


col_sums = ar.autojit(partial(reduce_sum, axis=0), backend="python")
np.testing.assert_array_equal(col_sums(x), [3, 5, 7])
```

Without an explicit choice, the first array selects a compiler such as
JAX, TensorFlow or PyTorch, with Python as the fallback. A call-time
`backend=` overrides the decorator. See
[compiler options](compiler-options.md) and the
[compilation guide](../../compilation.ipynb).
