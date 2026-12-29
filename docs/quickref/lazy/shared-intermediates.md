# Share repeated lazy operations

Build the expressions inside
[`ar.lazy.shared_intermediates()`](#shared_intermediates).
Use the same input nodes for repeated calls.

```python
import autoray as ar

x = ar.lazy.Variable((8, 4), backend="numpy")
xp = ar.get_namespace(x)
with ar.lazy.shared_intermediates():
    a = xp.sum(x, axis=0)
    b = xp.sum(x, axis=0)
    c = xp.sum(x, axis=1)
assert a is b
assert a is not c
```

Sharing identifies repeated operations during tracing. It can save work
even when the input changes on every call. [Constant folding](function.md)
precomputes parts independent of changing inputs. Random draws must
[avoid both optimizations](add-operation.md).
