# Choose which argument sets the backend

Use [`register_dispatch`](#register_dispatch) when the first argument of a
function is a string, shape or option instead of an array. Give it a function
that takes the call's arguments and returns a backend name.

```python
import autoray as ar
import numpy as np
from autoray.autoray import choose_backend, register_dispatch


@ar.compose
def apply_named(name, x):
    return ar.do(name, x)


x = np.ones(3)
assert choose_backend("apply_named", "sum", x) == "builtins"

register_dispatch("apply_named", lambda name, x: ar.infer_backend(x))
assert choose_backend("apply_named", "sum", x) == "numpy"
assert ar.do("apply_named", "sum", x) == 3
```

Use [`infer_backend_multi`](../dispatch/infer-backend.md) in the dispatcher if
several arguments matter. The dispatcher must accept every keyword that callers
use. An explicit `like=` or a default backend skips it.

The rule applies to that function name for the whole process. For a single
call, pass `like=` instead.
