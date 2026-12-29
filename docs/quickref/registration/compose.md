# Compose a function and override one backend

Decorate a function built from Autoray operations with
[`@ar.compose`](#autoray.autoray.compose).
Since v0.11.0, a `namespace` parameter lets the default use the caller's
namespace.

```python
import autoray as ar
import numpy as np


@ar.compose
def squared_norm(x, namespace):
    return namespace.sum(namespace.abs(x) ** 2)


x = np.array([3j, 4])
assert ar.do("squared_norm", x) == 25


@squared_norm.register("numpy")
def squared_norm_numpy(x):
    return np.vdot(x, x).real


assert ar.get_namespace(x).squared_norm(x) == 25
```

`xp.squared_norm(x)` binds the default to the fixed namespace `xp`.
Ordinary dispatch derives defaults from the first positional argument
when its backend matches. A `backend` parameter receives the chosen name.
Overrides receive only the regular call arguments.

Use `@fn.register("autoray.lazy")` for a lazy override. On a cache miss,
`import_lib_fn` checks composed names before importing a module, so a
same-named function in `autoray/lazy/` alone has no effect.
