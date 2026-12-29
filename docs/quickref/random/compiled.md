# Draw random numbers inside `jax.jit` or `torch.compile`

The two compilers need opposite approaches. These examples need JAX or PyTorch.

For `jax.jit`, pass a seed or key into the function and create the generator
inside it.

```python quickref-skip
import autoray as ar
import jax


@jax.jit
def sample(seed):
    rng = ar.do("random.default_rng", seed, like="jax")
    return ar.do("random.array", (2, 3), rng=rng, like="jax")
```

Don't use `rng=None` or a generator made outside the function. Each call then
returns the same values without an error. Later use of that generator, or a
retrace, raises `UnexpectedTracerError`. If this happened with `rng=None`,
reset the state with `ar.do("random.seed", seed, like="jax")`.

For `torch.compile`, use `rng=None`. An explicit `torch.Generator` causes a
graph break, which `fullgraph=True` doesn't allow.

```python quickref-skip
import autoray as ar
import torch


@torch.compile(fullgraph=True)
def sample():
    return ar.do("random.array", (2, 3), like="torch")


ar.do("random.array", (2, 3), like="torch")
sample()
```

Call each Autoray function once outside the compiled code first, as above.
Otherwise the compiler tries to trace Autoray's import code and raises
`torch._dynamo.exc.Unsupported`.

See the [random numbers guide](../../random.md#compiled-functions) for details
and [lazy functions](lazy-generator.md) for `autoray.lazy`.
