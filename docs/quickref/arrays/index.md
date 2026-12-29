# Arrays and trees

- [Create an array with the same dtype and device](like.md): Pass an example array as `like=` or bind its namespace.
- [Get the shape, size or number of dimensions of an array](inspect.md): Use portable helpers that also accept lists, and check for arrays or scalars.
- [Build a complex array from real and imaginary parts](complex.md): Use `complex` and stack scalar parameters into a small matrix.
- [Convert arrays to a backend, dtype or device](convert.md): Move a whole pytree while preserving indices and shared references.
- [Convert an array to or from NumPy](to-numpy.md): Use `to_numpy` and `from_numpy`, and check dtype and shared memory.
- [Cast an array or get its dtype name](astype.md): Use `astype` for integers too, and find a common dtype.
- [Map over arrays in a pytree](trees.md): Transform selected leaves or flatten and rebuild a nested structure.
- [Stop gradients through part of a calculation](stop-gradient.md): Detach an intermediate while keeping its value.

```{toctree}
:hidden:

like
inspect
complex
convert
to-numpy
astype
trees
stop-gradient
```
