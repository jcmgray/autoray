# `ImportError: autoray couldn't find function`

Read the function and backend in the error. If the backend is `builtins`,
check whether the first argument was a shape, list or scalar. Supply
`like=` to select the library explicitly. This also fixes
`TypeError: No args to infer backend from.` for calls without positional
arguments.

```python
import autoray as ar

x = ar.do("array", [1.0, 2.0], like="numpy")
backend = ar.infer_backend(x)
norm = ar.get_lib_fn(backend, "linalg.norm")
assert norm(x) > 2
```

If the backend is `autoray.lazy`, that operation has no lazy version yet.
[Add a lazy operation](../lazy/add-operation.md) or keep the call outside the
traced code.

For any other expected backend, import the library in the same environment
and try [`get_lib_fn`](#get_lib_fn) with the failing name. Check the
submodule and spelling. [Register a mapping](../registration/register-function.md)
if the backend exposes the operation under another name.

If lookup succeeds but the call raises `TypeError`, check the backend's
argument names and supported keywords.
