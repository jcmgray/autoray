# Register a missing or renamed function

Use [`ar.register_function`](#register_function) with the backend and the
name callers will pass to `do`. For an existing implementation, `module=`
gives its full import path and `alias=` gives the attribute to look up.

```python
import autoray as ar

ar.register_function("vectors", "length", module="math", alias="hypot")
xp = ar.get_namespace("vectors")
assert xp.length(3, 4) == 5
```

Pass `wrapper=` to adapt arguments or results. It wraps the library's own
function at the next lookup, so registering doesn't import the backend. It also
applies if the function was used before. To wrap the current implementation
immediately, pass a wrapper as `fn` with `wrap=True`. To replace it entirely,
pass a callable directly.

```python
ar.register_function("vectors", "length", lambda x, y: abs(x) + abs(y))
assert xp.length(3, 4) == 7
```

Since v0.11.0, existing namespaces refresh their lookups after registration.
A callable saved separately still refers to the old implementation. A direct
replacement bypasses import, so omit `module`, `alias` and `wrapper`.

Use [`register_module_alias`](#register_module_alias) only for backend-wide
import mappings. Import it with
`from autoray.autoray import register_module_alias`. For a portable default,
[compose a function](compose.md).

When updating older code, replace `register_submodule_alias`,
`register_func_alias`, `register_custom_wrapper` and `register_creation_routine`
from `autoray.autoray` with the corresponding [`register_function` options](#register_function).
