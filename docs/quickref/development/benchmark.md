# Benchmark dispatch overhead

Developer entry. Time the affected call with a small input so backend work
doesn't hide the dispatch cost. From the repository root, extract the base
package outside the checkout and run the same benchmark against both.

```bash
base=$(mktemp -d)
git archive HEAD autoray | tar -x -C "$base"
cp autoray/_version.py "$base/autoray/"
cat > "$base/bench.py" <<'PY'
import timeit
import autoray as ar
import numpy as np

x = np.ones(1)
ar.get_namespace(x)
n = 100_000
times = timeit.repeat("ar.get_namespace(x)", globals=globals(), number=n)
print(ar.__file__, min(times) * 1e9 / n, "ns/call")
PY
pixi run -e testpymid python "$base/bench.py"
pixi run -e testpymid python - < "$base/bench.py"
```

Use the commit before your changes if they are already committed. Check
the two printed import paths and alternate the runs several times.

`do` and `DoFunc.__call__` inline the `_FUNCS` lookup after
`_choose_backend`. Composed defaults taking `namespace` can call
`get_namespace` on every invocation. Cache decisions about available
attributes per class, as `_namespace_dispatchers` and
`_backend_device_dtype_dispatchers` do. Read actual values per array.
See which [registrations must clear a new cache](../registration/invalidate-caches.md).
