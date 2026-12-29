# Set a temporary default backend

Wrap calls in [`ar.backend_like`](#backend_like). It restores the previous
setting even when the block raises. A per-call `like=` still takes priority.

```python
import autoray as ar

previous = ar.get_backend()
with ar.backend_like("numpy"):
    x = ar.numpy.ones(3)
    assert ar.infer_backend(x) == "numpy"
assert ar.get_backend() == previous
```

Passing an array sets only its backend. Use
[`get_namespace(x)`](namespace.md) for dtype and device defaults.

The default applies to `do`, `ar.numpy` and `ar.get_namespace()`.
`infer_backend(x)` and `get_namespace(x)` still use the array they are given.

To set a default without a block, call [`ar.set_backend("numpy")`](#set_backend).
Call `ar.set_backend(None)` to remove it.

With `set_globally="auto"`, the importing thread changes the global
default and other threads change their own. Use `set_globally=False`
to limit a change to the calling thread.
Only one thread should change the global default.
