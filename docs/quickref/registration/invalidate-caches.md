# Invalidate caches after registration

Developer entry. If you add a cache to `autoray/autoray.py`, clear it in every
registration function that can change its contents. Otherwise a registration
made after first use may have no effect.

- **Backend of a class.** `register_backend` and `register_backend_alias` call
  `_invalidate_backend_inference_caches`. It clears the inferred backends,
  `_backend_device_dtype_dispatchers` and `_namespace_dispatchers`.
- **Function for a backend.** `register_function` updates `_FUNCS` and calls
  `_reset_namespaces`. It also clears `_to_backend_dtype_from_str_cached` and
  `_get_rademacher_table`, which keep results of function lookups.
- **Container type.** `tree_register_container` clears `IS_CONTAINER_CACHE`,
  `TREE_MAPPER_CACHE`, `TREE_ITER_CACHE` and `TREE_APPLIER_CACHE`. A parent
  class can change the result, so it removes every entry.

`_reset_namespaces` removes the stored lookups but keeps the namespace
objects, because callers may hold them. `register_module_alias` clears
nothing, so call it before the first lookup it affects.

Test a new cache by filling it, registering again and repeating the lookup.

```python
import autoray as ar

ar.register_function("vectors", "scale", lambda x: 2 * x)
xp = ar.get_namespace("vectors")
assert xp.scale(3) == 6

ar.register_function("vectors", "scale", lambda x: 5 * x)
assert xp.scale(3) == ar.do("scale", 3, like="vectors") == 15
```

Keep `LazyArray` nodes out of global cache keys and values. A stored node
keeps its whole graph and input data in memory. Use the class or backend name
as the key. Reading `LazyArray.dtype` also creates a node, so
`_make_namespace_dispatch` skips it. Check that the input data is freed.

```python
import gc
import weakref

import numpy as np

data = np.ones(3)
ref = weakref.ref(data)
x = ar.lazy.array(data)
ar.get_namespace(x)
del data, x
gc.collect()
assert ref() is None
```

See [benchmark dispatch overhead](../development/benchmark.md) before adding
work to a common lookup.
