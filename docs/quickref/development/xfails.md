# Record an expected backend failure in `XFAILS`

Developer entry. Add a reason under the narrowest applicable key in
`XFAILS` in `tests/conftest.py`. Use `(backend, fn, dtype)` for a single
combination, `(backend, fn)` for an operation or `(backend, dtype)` for
a general dtype limitation.

For a signature-specific failure, use a callable taking `(args, kwargs)`
and returning a reason or `None`. Supply the relevant arguments through
[`gen_params`](gen-params.md). The checker runs only when arguments or
keywords are present.

- A matching operation gets a strict xfail. An unexpected pass fails the
  test so the limitation can be reviewed.
- A missing backend or a known unsupported prerequisite in `requires`
  skips the case.
- Use `xfail_if` inside a test only for values unavailable at collection.
  Reserve inline pytest marks for local issues such as platform flakiness.

Check the collected cases and reasons with
`pixi run pytest -- tests/test_autoray.py -rxXs`.
