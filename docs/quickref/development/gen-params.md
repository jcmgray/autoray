# Parametrize a backend test with `gen_params`

Developer entry. Import `gen_params` and `gen_rand` from `tests/conftest.py`
in a test module. Use `backends=...` for all backends or supply a list.
Provide the arguments in `fns` if support depends on the call signature.

```python
import pytest

import autoray as ar
from tests.conftest import gen_params, gen_rand


@pytest.mark.parametrize(
    "backend,dtype,fn,args,kwargs",
    gen_params(
        backends=...,
        dtypes=["float32", "float64"],
        fns=[("sum", (1,), {"keepdims": True})],
    ),
)
def test_reduce_rows(backend, dtype, fn, args, kwargs):
    x = gen_rand((2, 3), backend, dtype)
    y = ar.do(fn, x, *args, **kwargs)
    assert ar.shape(y) == (2, 1)
```

To run a few cases, filter on the generated ids.

```bash
pixi run pytest -- tests/ -k "test_reduce_rows and numpy and float32"
```

The test is still a plain function, so a script can call it directly.

```python
test_reduce_rows("numpy", "float32", "sum", (1,), {"keepdims": True})
```

Use `requires="sum"` for an operation the test needs but doesn't
parametrize. Omit `args` and `kwargs` from the signature if `fns` contains
only names. See [expected backend limitations](xfails.md).
