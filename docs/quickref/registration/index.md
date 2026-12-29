# Registration

- [Register a custom array class](register-backend.md): Associate a Python type with a backend and supply an implementation.
- [Register a missing or renamed function](register-function.md): Choose a module, alias, lazy wrapper or direct implementation.
- [Compose a function and override one backend](compose.md): Supply a portable default and register a specialized implementation.
- [Choose which argument sets the backend](register-dispatch.md): Use `register_dispatch` when the first argument isn't an array.
- [Register dtype and device inheritance](creation.md): Developer entry on how `like=` reaches creation routines.
- [Invalidate caches after registration](invalidate-caches.md): Developer entry on which caches each registration clears and how to test a new one.

```{toctree}
:hidden:

register-backend
register-function
compose
register-dispatch
creation
invalidate-caches
```
