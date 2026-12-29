# Register a custom array class

Use [`ar.register_backend`](#register_backend) when the top-level module
of a class doesn't identify the library that should handle it. Register the
class itself, then supply any operations the library cannot provide by name.

```python
import autoray as ar


class Vector:
    def __init__(self, values):
        self.values = values


ar.register_backend(Vector, "vectors")


@ar.register_function("vectors", "sum")
def vector_sum(x):
    return sum(x.values)


v = Vector([2, 3, 5])
assert ar.infer_backend(v) == "vectors"
assert ar.do("sum", v) == 10
```

The registration matches that exact class. NumPy `ndarray` subclasses
are recognized as NumPy before custom registrations are checked.
Use [`like=`](../dispatch/infer-backend.md) to force a backend for one
call. Registrations affect the whole process.
