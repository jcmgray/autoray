# Choose a seed, a generator or shared random state

Pass an integer as `rng=` to restart the stream on each call. To draw a
reproducible sequence, create one generator with `random.default_rng`
and reuse it. Recreating it with the same seed replays the sequence
on the same backend.

```python
import autoray as ar
import numpy as np


def draw_pair(seed):
    xp = ar.get_namespace("numpy")
    rng = xp.random.default_rng(seed)
    return [xp.random.array((4,), rng=rng) for _ in range(2)]


a, b = draw_pair(7)
assert not np.array_equal(a, b)
np.testing.assert_array_equal([a, b], draw_pair(7))
```

With `ar.do("random.array", shape, rng=rng)`, the generator supplies the
backend itself. Omit `rng` to use the
backend's shared state where available. `ar.do("random.seed", 7, like="numpy")`
seeds that shared stream. It leaves independent generators alone.

See [random draws in a lazy function](lazy-generator.md) for the effect of
creating a generator inside a trace.
