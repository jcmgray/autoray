# Random numbers

- [Generate a random array like an existing array](random-array.md): Choose a distribution, shape, dtype and device with `random.array`.
- [Choose a seed, a generator or shared random state](seed.md): Repeat one draw or replay a sequence of different draws.
- [A compiled lazy function repeats its random draws](lazy-generator.md): Control when a generator is created and when its state advances.
- [Draw random numbers inside `jax.jit` or `torch.compile`](compiled.md): Avoid repeated samples, tracer errors and graph breaks.

```{toctree}
:hidden:

random-array
seed
lazy-generator
compiled
```
