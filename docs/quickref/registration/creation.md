# Register dtype and device inheritance

Developer entry. In `autoray/autoray.py`, add a new creation name to
`_CREATION_ROUTINES` with its default `(inject_dtype, inject_device)`
flags. A backend registration for an unknown name alone warns and has no
effect on injection.

Set backend exceptions with [`register_function`](#register_function).
For example, pass the device alone if the backend infers dtype from the
data.

```python
import autoray as ar

ar.register_function(
    "vectors", "array", inject_dtype=False, inject_device=True
)
```

This sets metadata only. Supply `fn=` as well if the operation needs a
direct implementation. Setting only `inject_device` defaults `inject_dtype`
to `True`.

Test both `ar.do(name, ..., like=x)` and `ar.get_namespace(x)`. Check
explicit overrides, missing attributes and a bare backend string. See
`test_creation_passes_dtype_device` in `tests/test_autoray.py` and
[the lazy dtype exception](../lazy/dtype.md).
