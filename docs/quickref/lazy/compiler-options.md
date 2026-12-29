# Pass options to an `autojit` compiler

Give [`autojit`](#autoray.compiler.autojit) a `compiler_opts` dictionary with
one set of options per backend. Only the options for the compiler in use are
read.

```python
import autoray as ar
import numpy as np


@ar.autojit(
    backend="python",
    compiler_opts={
        "python": {"fold_constants": False},
        "tensorflow": {"jit_compile": True},
    },
)
def total(x):
    return ar.do("sum", x)


assert total(np.ones(3)) == 3
```

- `python` takes `fold_constants` and `share_intermediates`.
- `jax` takes `enable_x64`, `platform_name` and any `jax.jit` option.
- `tensorflow` takes `tf.function` options.
- `torch` or `torch:trace` uses `torch.jit.trace` and takes its options.
- `torch:compile` uses `torch.compile` and takes its options.
- `pytensor` takes `pytensor.function` options.

PyTorch arrays use `torch.jit.trace` by default. Set `backend="torch:compile"`
to use `torch.compile`. The key in `compiler_opts` must match the backend name
exactly, so options under `torch` don't apply to `torch:compile`.

If the compiler and input arrays use different libraries, most compilers
convert the output back to the input's library.
