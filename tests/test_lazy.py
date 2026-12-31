import functools
import re
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_raises

import autoray as ar
from autoray import lazy

from .conftest import BACKENDS, gen_params, gen_rand


def assert_unary_fn_with_kwargs(fn, shapes, seed, kwargs, backend="numpy"):
    xp = ar.get_namespace(backend)
    rng = xp.random.default_rng(seed)
    args = [rng.uniform(size=shape) for shape in shapes]
    y = ar.do(fn, *args, **kwargs)
    largs = [lazy.array(arg) for arg in args]
    ly = ar.do(fn, *largs, **kwargs)
    assert xp.shape(ly) == xp.shape(y)
    cy = ly.compute()
    ar.do("testing.assert_allclose", xp.to_numpy(y), xp.to_numpy(cy))


def test_manual_construct():
    def foo(a, b, c):
        a1, a2 = a
        b1 = b["1"]
        c1, c2 = c["sub"]
        return ar.do("sum", ar.do("stack", (a1, a2, b1, c1, c2)), axis=0)

    x = ar.do("random.uniform", size=(5, 7), like="numpy")
    x0 = lazy.array(x[0, :])
    x1 = lazy.array(x[1, :])
    x2 = lazy.array(x[2, :])
    x3 = lazy.array(x[3, :])
    x4 = lazy.array(x[4, :])

    y = lazy.LazyArray(
        backend=ar.infer_backend(x),
        fn=foo,
        args=((x0, x1), {"1": x2}),
        kwargs={"c": {"sub": (x3, x4)}},
        shape=(7,),
    )

    assert y.deps == (x0, x1, x2, x3, x4)
    assert re.match(
        r"x\d+ = foo\d+\(\(x\d+, x\d+,\), "
        r"{1: x\d+}, c={sub: \(x\d+, x\d+,\)}\)",
        y.get_source(),
    )
    assert_allclose(y.compute(), x.sum(0))


def test_to_device_unsupported():
    x = lazy.array(gen_rand((2, 3), "numpy"))
    with pytest.raises(TypeError, match="cannot be moved to a device"):
        ar.to_device(x, "cpu")
    with pytest.raises(TypeError, match="cannot be moved to a device"):
        ar.to(x, device="cpu")


def modified_gram_schmidt(X):
    Q = []
    for j in range(ar.shape(X)[0]):
        q = X[j, :]
        for i in range(j):
            rij = ar.do("tensordot", ar.do("conj", Q[i]), q, axes=1)
            q = q - rij * Q[i]
        rjj = ar.do("linalg.norm", q, 2)
        Q.append(q / rjj)
    return ar.do("stack", tuple(Q), axis=0)


def wrap_strict_check(larray):
    fn_orig = larray._fn

    @functools.wraps(fn_orig)
    def checked(*args, **kwargs):
        data = fn_orig(*args, **kwargs)
        assert ar.shape(data) == ar.shape(larray)
        assert ar.infer_backend(data) == larray.backend
        return data

    return checked


def make_strict(larray):
    for node in larray.descend():
        larray._fn = wrap_strict_check(larray)


@pytest.mark.parametrize(
    "backend", gen_params(backends=..., requires="linalg.norm")
)
def test_lazy_mgs(backend):
    x = gen_rand((5, 5), backend)
    lx = lazy.array(x)
    ly = modified_gram_schmidt(lx)
    ly.show()
    make_strict(ly)
    assert str(ly) == (
        f"<LazyArray(fn=stack, shape=(5, 5), backend='{backend}')>"
    )
    assert isinstance(ly, lazy.LazyArray)
    hmax = ly.history_max_size()
    hpeak = ly.history_peak_size()
    htot = ly.history_total_size()
    assert hmax == 25
    assert 25 < hpeak < htot
    assert ly.history_num_nodes() == 57
    assert len(ly.history_fn_frequencies()) == 9
    assert_allclose(
        ar.to_numpy(ly.compute()), ar.to_numpy(modified_gram_schmidt(x))
    )
    with lazy.shared_intermediates():
        ly = modified_gram_schmidt(lx)
        make_strict(ly)
    assert ly.history_num_nodes() == 51
    assert len(ly.history_fn_frequencies()) == 9
    assert_allclose(
        ar.to_numpy(ly.compute()), ar.to_numpy(modified_gram_schmidt(x))
    )


def test_partial_evaluation():
    la = lazy.array(gen_rand((10, 10), "numpy"))
    lb = lazy.array(gen_rand((10, 10), "numpy"))
    lc = lazy.array(gen_rand((10, 10), "numpy"))
    ld = lazy.array(gen_rand((10, 10), "numpy"))
    lab = ar.do("tanh", la @ lb)
    lcd = lc @ ld
    ls = lab + lcd
    ld = ar.do("abs", lab / lcd)
    le = ar.do("einsum", "ab,ba->a", ls, ld)
    lf = ar.do("sum", le)
    make_strict(lf)
    assert lf.history_num_nodes() == 12
    lf.compute_constants(variables=[lc, ld])  # constants = [la, lb]
    assert lf.history_num_nodes() == 9
    assert "tanh" not in {node.fn_name for node in lf.descend()}
    lf.compute()


def test_history_fn_frequencies():
    la = lazy.array(gen_rand((10, 10), "numpy"))
    lb = lazy.array(gen_rand((10, 10), "numpy"))
    lc = lazy.array(gen_rand((10, 10), "numpy"))
    ld = lazy.array(gen_rand((10, 10), "numpy"))
    lab = ar.do("tanh", la @ lb)
    lcd = lc @ ld
    ls = lab + lcd
    ld = ar.do("abs", lab / lcd)
    le = ar.do("einsum", "ab,ba->a", ls, ld)
    lf = ar.do("sum", le)
    assert lf.history_fn_frequencies() == {
        "None": 4,  # the inputs
        "tanh": 1,
        "matmul": 2,
        "add": 1,
        "absolute": 1,
        "truediv": 1,
        "einsum": 1,
        "sum": 1,
    }


@pytest.mark.xfail(
    sys.platform == "darwin",
    reason="flaky on macOS",
    strict=False,
)
def test_plot():
    pytest.importorskip("networkx")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Template")
    la = lazy.array(gen_rand((10, 10), "numpy"))
    lb = lazy.array(gen_rand((10, 10), "numpy"))
    lc = lazy.array(gen_rand((10, 10), "numpy"))
    ld = lazy.array(gen_rand((10, 10), "numpy"))
    lab = ar.do("tanh", la @ lb)
    lcd = lc @ ld
    ls = lab + lcd
    ld = ar.do("abs", lab / lcd)
    le = ar.do("einsum", "ab,ba->a", ls, ld)
    lf = ar.do("sum", le)
    lf.plot_graph()
    lf.plot_graph(initial_layout="layers")
    lf.plot_graph(variables=[lc, ld], color_by="variables")
    lf.plot_circuit()
    lf.plot_circuit(color_by="id")
    lf.plot_history_size_footprint()
    lf.plot_history_functions_scatter()
    lf.plot_history_functions_lines(log=2)
    lf.plot_history_functions_image(rasterize=True)
    lf.plot_history_stats()


def test_share_intermediates():
    la = lazy.array(gen_rand((10, 10), "numpy"))
    lb = lazy.array(gen_rand((10, 10), "numpy"))
    l1 = ar.do("tanh", la @ lb)
    l2 = ar.do("tanh", la @ lb)
    ly = l1 + l2
    assert ly.history_num_nodes() == 7
    y1 = ly.compute()
    with lazy.shared_intermediates():
        l1 = ar.do("tanh", la @ lb)
        l2 = ar.do("tanh", la @ lb)
        ly = l1 + l2
    assert ly.history_num_nodes() == 5
    y2 = ly.compute()
    assert_allclose(y1, y2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_transpose_chain(backend):
    lx = lazy.array(gen_rand((2, 3, 4, 5, 6), backend))
    l1 = ar.do("transpose", lx, (1, 0, 3, 2, 4))
    l2 = ar.do("transpose", l1, (1, 0, 3, 2, 4))
    assert l2.args[0] is lx
    assert l2.deps == (lx,)
    assert l1.history_num_nodes() == 2
    assert l2.history_num_nodes() == 2
    assert_allclose(
        ar.to_numpy(lx.compute()),
        ar.to_numpy(l2.compute()),
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_moveaxis(backend):
    x = gen_rand((2, 3, 4, 5), backend)
    lx = lazy.array(x)
    # single axis
    ly = ar.do("moveaxis", lx, 0, -1)
    y = ar.do("moveaxis", x, 0, -1)
    assert ly.shape == ar.shape(y)
    assert_allclose(ar.to_numpy(ly.compute()), ar.to_numpy(y))


@pytest.mark.parametrize("backend", BACKENDS)
def test_moveaxis_multiple(backend):
    if backend == "mlx":
        # this isn't the main test for moveaxis
        pytest.xfail("mlx doesn't support multi axis move")

    x = gen_rand((2, 3, 4, 5), backend)
    lx = lazy.array(x)
    # move multiple axes
    ly = ar.do("moveaxis", lx, [0, 1], [-1, -2])
    y = ar.do("moveaxis", x, [0, 1], [-1, -2])
    assert ly.shape == ar.shape(y)
    assert_allclose(ar.to_numpy(ly.compute()), ar.to_numpy(y))


@pytest.mark.parametrize(
    "backend", gen_params(backends=..., requires="swapaxes")
)
def test_swapaxes(backend):
    x = gen_rand((2, 3, 4, 5), backend)
    lx = lazy.array(x)
    ly = ar.do("swapaxes", lx, 0, 2)
    y = ar.do("swapaxes", x, 0, 2)
    assert ly.shape == ar.shape(y)
    assert_allclose(ar.to_numpy(ly.compute()), ar.to_numpy(y))


@pytest.mark.parametrize("backend", BACKENDS)
def test_swapaxes_noop(backend):
    lx = lazy.array(gen_rand((2, 3, 4), backend))
    ly = ar.do("swapaxes", lx, 1, 1)
    assert ly is lx


@pytest.mark.parametrize("backend", BACKENDS)
def test_reshape_chain(backend):
    lx = lazy.array(gen_rand((2, 3, 4, 5, 6), backend))
    l1 = ar.do("reshape", lx, (6, 4, 30))
    l2 = ar.do("reshape", l1, (-1,))
    assert l1.history_num_nodes() == 2
    assert l2.history_num_nodes() == 2
    assert l2.args[0] is lx
    assert l2.deps == (lx,)
    assert_allclose(
        ar.to_numpy(lx.compute()).flatten(),
        ar.to_numpy(l2.compute()),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "backend,dtype",
    gen_params(
        backends=...,
        dtypes=["float64", "complex128"],
        requires="linalg.svd",
    ),
)
def test_svd(backend, dtype):
    x = lazy.array(gen_rand((4, 5), backend, dtype))
    U, s, VH = ar.do("linalg.svd", x)
    assert ar.shape(U) == (4, 4)
    assert ar.shape(s) == (4,)
    assert ar.shape(VH) == (4, 5)
    s = ar.astype(s, dtype)
    ly = U @ (ar.do("reshape", s, (-1, 1)) * VH)
    make_strict(ly)
    assert_allclose(
        ar.to_numpy(x.compute()),
        ar.to_numpy(ly.compute()),
    )


@pytest.mark.parametrize(
    "backend,dtype",
    gen_params(backends=..., dtypes=..., requires="linalg.qr"),
)
def test_qr(backend, dtype):
    x = lazy.array(gen_rand((4, 5), backend, dtype))
    Q, R = ar.do("linalg.qr", x)
    assert ar.shape(Q) == (4, 4)
    assert ar.shape(R) == (4, 5)
    ly = Q @ R
    make_strict(ly)
    assert_allclose(
        ar.to_numpy(x.compute()),
        ar.to_numpy(ly.compute()),
        rtol=1e-4,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "backend,dtype",
    gen_params(backends=..., dtypes=..., requires="linalg.eig"),
)
def test_eig_inv(backend, dtype):
    if backend == "mlx":
        pytest.xfail("mlx doesn't support complex inv.")

    # N.B. the prob that a real gaussian matrix has all real eigenvalues is
    # ``2**(-d * (d - 1) / 4)`` - see Edelman 1997 - so need ``d >> 5``
    d = 20
    x = lazy.array(gen_rand((d, d), backend, dtype))
    el, ev = ar.do("linalg.eig", x)
    assert ar.shape(el) == (d,)
    assert ar.shape(ev) == (d, d)
    ly = ev @ (ar.do("reshape", el, (-1, 1)) * ar.do("linalg.inv", ev))
    make_strict(ly)
    assert_allclose(
        ar.to_numpy(x.compute()),
        ar.to_numpy(ly.compute()),
        rtol=1e-2,
        atol=1e-3,
    )


@pytest.mark.parametrize(
    "backend,dtype",
    gen_params(backends=..., dtypes=..., requires="linalg.eigh"),
)
def test_eigh(backend, dtype):
    x = lazy.array(gen_rand((5, 5), backend, dtype))
    x = x + x.H
    el, ev = ar.do("linalg.eigh", x)
    assert ar.shape(el) == (5,)
    assert ar.shape(ev) == (5, 5)
    ly = ev @ (ar.do("reshape", el, (-1, 1)) * ev.H)
    make_strict(ly)
    assert_allclose(
        ar.to_numpy(x.compute()),
        ar.to_numpy(ly.compute()),
        rtol=1e-4,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "backend,dtype",
    gen_params(
        backends=...,
        dtypes=...,
        requires="linalg.cholesky",
    ),
)
def test_cholesky(backend, dtype):
    x = lazy.array(gen_rand((5, 5), backend, dtype))
    x = x @ x.H
    C = ar.do("linalg.cholesky", x)
    assert ar.shape(C) == (5, 5)
    ly = C @ C.H
    make_strict(ly)
    assert_allclose(
        ar.to_numpy(x.compute()),
        ar.to_numpy(ly.compute()),
        rtol=1e-4,
    )


@pytest.mark.parametrize(
    "backend,dtype",
    gen_params(
        backends=...,
        dtypes=["float64", "complex128"],
        requires="linalg.solve",
    ),
)
def test_solve(backend, dtype):
    A = lazy.array(gen_rand((5, 5), backend, dtype))
    y = lazy.array(gen_rand((5,), backend, dtype))

    x = ar.do("linalg.solve", A, y)
    assert ar.shape(x) == (5,)
    # tensorflow e.g. doesn't allow ``A @ x`` for vector x ...
    ly = ar.do("tensordot", A, x, axes=1)
    make_strict(ly)
    assert_allclose(
        ar.to_numpy(y.compute()),
        ar.to_numpy(ly.compute()),
    )


def test_dunder_magic():
    a = ar.do("random.uniform", size=(), like="numpy")
    b = lazy.array(a)
    x, y, z = ar.do("random.uniform", size=(3), like="numpy")
    a = x * a
    b = x * b
    a = a * y
    b = b * y
    a *= z
    b *= z
    assert_allclose(a, b.compute())

    a = ar.do("random.uniform", size=(), like="numpy")
    b = lazy.array(a)
    x, y, z = ar.do("random.uniform", size=(3), like="numpy")
    a = x + a
    b = x + b
    a = a + y
    b = b + y
    a += z
    b += z
    assert_allclose(a, b.compute())

    a = ar.do("random.uniform", size=(), like="numpy")
    b = lazy.array(a)
    x, y, z = ar.do("random.uniform", size=(3), like="numpy")
    a = x - a
    b = x - b
    a = a - y
    b = b - y
    a -= z
    b -= z
    assert_allclose(a, b.compute())

    a = ar.do("random.uniform", size=(), like="numpy")
    b = lazy.array(a)
    x, y, z = ar.do("random.uniform", size=(3), like="numpy")
    a = x / a
    b = x / b
    a = a / y
    b = b / y
    a /= z
    b /= z
    assert_allclose(a, b.compute())

    a = ar.do("random.uniform", size=(), like="numpy")
    b = lazy.array(a)
    x, y, z = ar.do("random.uniform", size=(3), like="numpy")
    a = x // a
    b = x // b
    a = a // y
    b = b // y
    a //= z
    b //= z
    assert_allclose(a, b.compute())

    a = ar.do("random.uniform", size=(), like="numpy")
    b = lazy.array(a)
    x, y, z = ar.do("random.uniform", size=(3), like="numpy")
    a = x**a
    b = x**b
    a = a**y
    b = b**y
    a **= z
    b **= z
    assert_allclose(a, b.compute())

    a = ar.do("random.uniform", size=(3, 3), like="numpy")
    b = lazy.array(a)
    x, y, z = ar.do("random.uniform", size=(3, 3, 3), like="numpy")
    a = x @ a
    b = x @ b
    a = a @ y
    b = b @ y
    a = a @ z
    b @= z
    assert_allclose(a, b.compute())


def test_indexing():
    a = ar.do("random.uniform", size=(2, 3, 4, 5), like="numpy")
    b = lazy.array(a)

    for key in [0, (1, ..., -1), (0, 1, slice(None), -2)]:
        assert_allclose(a[key], b[key].compute())


@pytest.mark.parametrize("k", [-3, -1, 0, 2, 4])
@pytest.mark.parametrize(
    "shape",
    [
        (3,),
        (2, 2),
        (3, 4),
        (4, 3),
    ],
)
def test_diag(shape, k):
    a = ar.do("random.uniform", size=shape, like="numpy")
    b = lazy.array(a)
    ad = ar.do("diag", a, k)
    bd = ar.do("diag", b, k)
    assert_allclose(ad, bd.compute())


def test_einsum():
    a = ar.do("random.uniform", size=(2, 3, 4, 5), like="numpy")
    b = ar.do("random.uniform", size=(4, 5), like="numpy")
    c = ar.do("random.uniform", size=(6, 2, 3), like="numpy")
    eq = "abcd,cd,fab->fd"
    x1 = ar.do("einsum", eq, a, b, c)
    la, lb, lc = map(lazy.array, (a, b, c))
    x2 = ar.do("einsum", eq, la, lb, lc)
    assert_allclose(x1, x2.compute())


def test_tensordot():
    a = ar.do("random.uniform", size=(7, 3, 4, 5), like="numpy")
    b = ar.do("random.uniform", size=(5, 6, 3, 2), like="numpy")
    x1 = ar.do("tensordot", a, b, axes=[(1, 3), (2, 0)])
    la, lb = map(lazy.array, (a, b))
    x2 = ar.do("tensordot", la, lb, axes=[(1, 3), (2, 0)])
    assert_allclose(x1, x2.compute())


def test_use_variable_to_trace_function():
    a = lazy.Variable(shape=(2, 3), backend="numpy")
    b = lazy.Variable(shape=(3, 4), backend="numpy")
    c = ar.do("tanh", a @ b)
    f = c.get_function([a, b])
    x = ar.do("random.uniform", size=(2, 3), like="numpy")
    y = ar.do("random.uniform", size=(3, 4), like="numpy")
    z = f([x, y])
    assert ar.shape(z) == (2, 4)


def test_can_pickle_traced_function():
    import pickle

    a = lazy.Variable(shape=(2, 3), backend="numpy")
    b = lazy.Variable(shape=(3, 4), backend="numpy")
    c = ar.do("tanh", a @ b)
    f = c.get_function([a, b])
    x = ar.do("random.uniform", size=(2, 3), like="numpy")
    y = ar.do("random.uniform", size=(3, 4), like="numpy")
    z = f([x, y])
    assert ar.shape(z) == (2, 4)

    s = pickle.dumps(f)
    g = pickle.loads(s)
    z = g([x, y])
    assert ar.shape(z) == (2, 4)


def test_traced_function_reentrancy():
    import threading

    # thread A is paused mid-execution -> thread B makes a full call
    b_paused = threading.Barrier(2, timeout=10)
    # thread B has finished its call -> thread A resumes
    b_done = threading.Barrier(2, timeout=10)
    tls = threading.local()

    def hook(x):
        # only pauses in thread A, after its inputs have been injected but
        # before the second read of ``a`` below
        if getattr(tls, "pause", False):
            b_paused.wait()
            b_done.wait()
        return x

    a = lazy.Variable(shape=(4, 4), backend="numpy")
    h = lazy.LazyArray("numpy", hook, (a,), None, shape=(4, 4))
    f = ar.do("tanh", h + a).get_function([a])

    xa = ar.do("random.uniform", size=(4, 4), like="numpy")
    xb = ar.do("random.uniform", size=(4, 4), like="numpy")

    def thread_a():
        tls.pause = True
        return f([xa])

    def thread_b():
        b_paused.wait()
        try:
            return f([xb])
        finally:
            b_done.wait()

    results = [None, None]
    errors = []

    def worker(i, target):
        try:
            results[i] = target()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [
        threading.Thread(target=worker, args=(i, target))
        for i, target in enumerate((thread_a, thread_b))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads), "threads deadlocked"

    assert not errors
    assert_allclose(results[0], ar.do("tanh", 2 * xa))
    assert_allclose(results[1], ar.do("tanh", 2 * xb))


def test_where():
    a = lazy.Variable(shape=(4,), backend="numpy")
    b = lazy.Variable(shape=(4,), backend="numpy")
    c = ar.do("where", *(a > 0, b, 1))
    f = c.get_function([a, b])
    x = ar.do("asarray", [-0.5, -0.5, 1, 2], like="numpy")
    y = ar.do("asarray", [1, 2, 3, 4], like="numpy")
    z = f(x, y)
    assert_allclose(z, [1, 1, 3, 4])


def test_where_broadcasts_all_operands():
    condition = lazy.Variable(shape=(2, 1), backend="numpy")
    x = lazy.Variable(shape=(1, 1), backend="numpy")
    y = lazy.Variable(shape=(1, 3), backend="numpy")

    out = ar.do("where", condition, x, y)

    assert out.shape == (2, 3)
    assert any(dep is y for dep in out.deps)

    with pytest.raises(ValueError, match="could not be broadcast"):
        ar.do(
            "where",
            lazy.Variable(shape=(2, 1), backend="numpy"),
            lazy.Variable(shape=(1, 2), backend="numpy"),
            lazy.Variable(shape=(3,), backend="numpy"),
        )

    zero = ar.do(
        "where",
        lazy.Variable(shape=(0,), backend="numpy"),
        lazy.Variable(shape=(1,), backend="numpy"),
        lazy.Variable(shape=(0,), backend="numpy"),
    )
    assert zero.shape == (0,)


def test_where_uses_common_backend_for_scalar_x():
    torch = pytest.importorskip("torch")
    condition = lazy.array(torch.tensor([True, False]))
    y = lazy.array(torch.tensor([2, 3]))

    out = ar.do("where", condition, 1, y)

    assert out.backend == "torch"
    torch.testing.assert_close(out.compute(), torch.tensor([1, 3]))


@pytest.mark.parametrize("op", [lazy.add, lazy.complex])
def test_broadcast_empty_axis(op):
    x = lazy.array(np.empty(0))
    y = lazy.array(np.ones(1))
    out = op(x, y)
    assert out.shape == out.compute().shape == (0,)


def test_lazy_function_pytree_input_and_output():
    inputs = {
        "a": lazy.Variable(shape=(2, 3), backend="numpy"),
        "b": lazy.Variable(shape=(3, 4), backend="numpy"),
    }
    outputs = {
        "outa": ar.do("tanh", inputs["a"] @ inputs["b"]),
        "outb": [inputs["a"] - 1, inputs["b"] - 1],
    }
    f = lazy.Function(inputs, outputs)

    a = ar.do("random.uniform", size=(2, 3), like="numpy")
    b = ar.do("random.uniform", size=(3, 4), like="numpy")

    outs = f({"a": a, "b": b})

    assert_allclose(outs["outa"], ar.do("tanh", a @ b))
    assert_allclose(outs["outb"][0], a - 1)
    assert_allclose(outs["outb"][1], b - 1)


@pytest.mark.parametrize(
    "indices",
    [
        [0, 1],
        [[0, 1], [1, 2]],
        [[[0, 1], [1, 2]], [[1, 1], [2, 2]]],
        [[[[0, 1, 2, 3]]]],
        [[[[0], [1]]], [[[2], [3]]]],
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        (4,),
        (4, 5),
        (4, 5, 6),
        (4, 5, 6, 7),
    ],
)
def test_take(indices, shape):
    a = ar.do("random.uniform", size=shape, like="numpy")
    b = lazy.Variable(shape=shape, backend="numpy")
    np_shape = ar.do("take", a, indices).shape
    lazy_shape = ar.do("take", b, indices).shape

    fn = ar.do("take", b, indices).get_function([b])
    lazy_func_shape = fn([a]).shape
    assert_allclose(np_shape, lazy_shape)
    assert_allclose(np_shape, lazy_func_shape)


@pytest.mark.parametrize(
    "indices",
    [
        [0, 1],
        [[0, 1], [1, 2]],
        [[[0, 1], [1, 2]], [[1, 1], [2, 2]]],
        [[[[0, 1, 2, 3]]]],
        [[[[0], [1]]], [[[2], [3]]]],
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        (4,),
        (4, 5),
        (4, 5, 6),
        (4, 5, 6, 7),
    ],
)
def test_getitem(indices, shape):
    a = ar.do("random.uniform", size=shape, like="numpy")
    b = lazy.Variable(shape=shape, backend="numpy")
    np_shape = a[indices].shape
    lazy_shape = b[indices].shape

    fn = b[indices].get_function([b])
    lazy_func_shape = fn([a]).shape
    assert_allclose(np_shape, lazy_shape)
    assert_allclose(np_shape, lazy_func_shape)


def test_getitem_boolean_mask_and_integer_array():
    a = np.arange(20).reshape(5, 4)
    mask = np.array([True, False, True, False, True])
    cols = np.array([0, 1, 2])
    out = lazy.array(a)[mask, cols]
    np.testing.assert_array_equal(out.compute(), a[mask, cols])


def random_indexer(ndim_min=0, ndim_max=10, d_min=1, d_max=5, seed=None):
    """Generate a random shape and valid indexing object into that shape."""
    import numpy as np

    rng = np.random.default_rng(seed=seed)

    ndim = rng.integers(ndim_min, ndim_max + 1)

    # if we have a advanced indexing arrays, the shape of the array
    adv_ix_ndim = rng.integers(1, 4)
    adv_ix_shape = tuple(rng.integers(d_min, d_max + 1, size=adv_ix_ndim))

    def rand_adv_ix_broadcastable_shape():
        # get a random shape that broadcast matches adv_ix_shape
        ndim = rng.integers(1, adv_ix_ndim + 1)
        matching_shape = adv_ix_shape[-ndim:]
        return tuple(rng.choice([d, 1]) for d in matching_shape)

    shape = []
    indexer = []
    choices = ["index", "slice", "ellipsis", "array", "list", "newaxis"]

    i = 0
    while i < ndim:
        kind = rng.choice(choices)

        if kind == "newaxis":
            indexer.append(None)
            continue

        d = rng.integers(d_min, d_max + 1)
        shape.append(d)

        if kind == "index":
            ix = rng.integers(-d, d)
            if rng.random() > 0.5:
                # randomly supply integers and numpy ints
                ix = int(ix)

        elif kind == "ellipsis":
            # only one ellipsis allowed
            ix = ...
            choices.remove("ellipsis")
            # how many dims ellipsis should expand to
            i += rng.integers(0, 4)

        elif kind == "slice":
            start = rng.integers(-d - 2, d + 2)
            stop = rng.integers(-d - 2, d - 2)
            step = rng.choice([-3, -2, -1, 1, 2, 3])
            ix = slice(start, stop, step)

        elif kind == "array":
            ai_shape = rand_adv_ix_broadcastable_shape()
            ix = rng.integers(-d, d, size=ai_shape)

        elif kind == "list":
            ai_shape = rand_adv_ix_broadcastable_shape()
            ix = rng.integers(-d, d, size=ai_shape).tolist()

        indexer.append(ix)
        i += 1

    if (len(indexer) == 1) and (rng.random() > 0.5):
        # return the raw object
        (indexer,) = indexer
    else:
        indexer = tuple(indexer)

    return tuple(shape), indexer


@pytest.mark.parametrize("seed", range(1000))
def test_lazy_getitem_random(seed):
    shape, indexer = random_indexer()
    a = ar.do("random.uniform", size=shape, like="numpy")
    ai = a[indexer]
    b = lazy.array(a)
    bi = b[indexer]
    assert bi.shape == ai.shape
    assert_allclose(bi.compute(), ai)


@pytest.mark.parametrize(
    "shape1, shape2",
    [
        ((3,), (3,)),
        ((3,), (3, 2)),
        ((6, 5, 4, 3), (3,)),
        ((7, 6, 5, 4), (7, 6, 4, 3)),
    ],
)
def test_matmul_shape(shape1, shape2):
    a = lazy.Variable(shape=shape1)
    b = lazy.Variable(shape=shape2)
    np_a = ar.do("random.uniform", size=shape1, like="numpy")
    np_b = ar.do("random.uniform", size=shape2, like="numpy")

    lazy_shape = (a @ b).shape
    np_shape = (np_a @ np_b).shape
    assert_allclose(lazy_shape, np_shape)


@pytest.mark.parametrize(
    "shape1, shape2",
    [
        ((3,), (1,)),
        ((3,), (4, 3)),
        ((3,), (3, 2, 1)),
        (
            (2, 2, 3, 4),
            (
                1,
                2,
                4,
                5,
            ),
        ),
        ((6, 5, 4), (6, 3, 3)),
    ],
)
def test_matmul_shape_error(shape1, shape2):
    a = lazy.Variable(shape=shape1)
    b = lazy.Variable(shape=shape2)

    def f(x, y):
        return x @ y

    assert_raises(ValueError, f, a, b)


def test_pytree_compute():
    x = ar.do("random.uniform", size=(5, 6), like="numpy")
    lx = lazy.array(x)
    lu, ls, lv = ar.do("linalg.svd", lx)
    lresults = {"u": lu, "s": ls, "v": lv}
    results = lazy.compute(lresults)
    assert isinstance(results, dict)
    assert ar.infer_backend(results["s"]) == ar.infer_backend(x)


def test_kron():
    x = ar.do("random.uniform", size=(2, 3), like="numpy")
    y = ar.do("random.uniform", size=(2, 3), like="numpy")
    xy = ar.do("kron", x, y)

    lx = lazy.array(x)
    ly = lazy.array(y)
    lxy = ar.do("kron", lx, ly)
    assert lxy.shape == xy.shape
    assert_allclose(lxy.compute(), xy)

    x = ar.do("random.uniform", size=(3,), like="numpy")
    y = ar.do("random.uniform", size=(3, 4, 5), like="numpy")
    xy = ar.do("kron", x, y)

    lx = lazy.array(x)
    ly = lazy.array(y)
    lxy = ar.do("kron", lx, ly)
    assert lxy.shape == xy.shape
    assert_allclose(lxy.compute(), xy)

    x = ar.do("random.uniform", size=(3, 4, 5), like="numpy")
    y = ar.do("random.uniform", size=(3,), like="numpy")
    xy = ar.do("kron", x, y)

    lx = lazy.array(x)
    ly = lazy.array(y)
    lxy = ar.do("kron", lx, ly)
    assert lxy.shape == xy.shape
    assert_allclose(lxy.compute(), xy)


def test_concatenate():
    x = ar.do("random.uniform", size=(3, 4, 5), like="numpy")
    y = ar.do("random.uniform", size=(3, 1, 5), like="numpy")
    z = ar.do("random.uniform", size=(3, 7, 5), like="numpy")
    xyz = ar.do("concatenate", (x, y, z), axis=1)

    lx = lazy.array(x)
    ly = lazy.array(y)
    lz = lazy.array(z)
    lxyz = ar.do("concatenate", (lx, ly, lz), axis=1)

    assert lxyz.shape == xyz.shape
    assert_allclose(lxyz.compute(), xyz)


@pytest.mark.parametrize(
    "backend,fn,args,kwargs",
    gen_params(
        backends=...,
        fns=[
            (fn, (), {**axis_kwargs, "keepdims": keepdims})
            for fn in (
                "sum",
                "prod",
                "min",
                "max",
                "mean",
                "std",
                "var",
                "all",
                "any",
                "count_nonzero",
            )
            for axis_kwargs in (
                {},
                {"axis": 1},
                {"axis": -1},
                {"axis": (0, 2)},
            )
            for keepdims in (False, True)
        ]
        # argmin and argmax only accept a scalar axis
        + [
            (fn, (), {**axis_kwargs, "keepdims": keepdims})
            for fn in ("argmin", "argmax")
            for axis_kwargs in ({}, {"axis": 1}, {"axis": -1})
            for keepdims in (False, True)
        ],
        requires="random.default_rng",
    ),
)
def test_reductions(backend, fn, args, kwargs):
    assert_unary_fn_with_kwargs(
        fn, [(2, 3, 4)], seed=1234, kwargs=kwargs, backend=backend
    )


@pytest.mark.parametrize(
    "backend,fn,args,kwargs",
    gen_params(
        backends=...,
        fns=[("cumsum", (), {"axis": axis}) for axis in (None, 1, -1)],
        requires="random.default_rng",
    ),
)
def test_cumsum(backend, fn, args, kwargs):
    assert_unary_fn_with_kwargs(
        fn, [(2, 3, 4)], seed=1234, kwargs=kwargs, backend=backend
    )


class TestReductionPassthroughKwargs:
    def test_ddof(self):
        x = gen_rand((2, 3, 4), "numpy")
        ly = ar.do("std", lazy.array(x), axis=1, ddof=1, keepdims=True)
        assert ly.shape == (2, 1, 4)
        assert_allclose(
            ly.compute(), ar.do("std", x, 1, ddof=1, keepdims=True)
        )

    def test_dtype(self):
        x = gen_rand((2, 3, 4), "numpy")
        lx = lazy.array(x)
        for fn in ("sum", "cumsum"):
            ly = ar.do(fn, lx, axis=0, dtype="float32")
            assert ar.get_dtype_name(ly.compute()) == "float32"

    def test_lazy_kwarg_is_a_dependency(self):
        x = gen_rand((2, 3, 4), "numpy")
        lx = lazy.array(x)
        lw = lazy.array(x > 0.5)
        ly = ar.do("sum", lx, axis=0, where=lw)
        assert any(dep is lw for dep in ly.deps)
        assert ly.history_num_nodes() == 3
        assert_allclose(ly.compute(), ar.do("sum", x, 0, where=x > 0.5))


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize(
    "backend,fn,args,kwargs",
    gen_params(
        backends=...,
        fns=[
            ("linalg.norm", (3,), {"axis": 0}),
            ("linalg.norm", (3,), {"axis": 2}),
            ("linalg.norm", (3,), {"ord": None, "axis": (0, 2)}),
            ("linalg.norm", (3,), {"ord": 1, "axis": (0, 2)}),
            ("linalg.norm", (3,), {"ord": 2, "axis": (2, 1)}),
            ("linalg.norm", (2,), {"ord": 2, "axis": (0, 1)}),
        ],
    ),
)
def test_norm(keepdims, backend, fn, args, kwargs):
    (ndim,) = args
    if ndim == 3:
        shape_in = (2, 3, 4)
    else:
        shape_in = (3, 4)
    kwargs["keepdims"] = keepdims
    assert_unary_fn_with_kwargs(
        fn, [shape_in], seed=1234, kwargs=kwargs, backend=backend
    )


def test_allclose():
    a = ar.do("random.uniform", size=(2, 3), like="numpy")
    b = lazy.array(a)
    # identical arrays
    assert ar.do("allclose", b, b).compute()
    # small difference
    c = b + 1e-9
    assert ar.do("allclose", b, c).compute()
    # large difference
    d = b + 1.0
    assert not ar.do("allclose", b, d).compute()
    # custom tolerance
    e = b + 1e-4
    assert not ar.do("allclose", b, e).compute()
    assert ar.do("allclose", b, e, atol=1e-3).compute()


def test_lazy_to_numpy_to_device_from_numpy():
    import numpy as np

    x = lazy.Variable((2, 3), backend="numpy")

    # eager conversions are explicitly unsupported
    with pytest.raises(TypeError, match="compute"):
        ar.to_numpy(x)
    with pytest.raises(TypeError, match="device"):
        ar.to_device(x, "cuda:0")

    # but no device requested is a no-op
    assert ar.to_device(x, None) is x

    # from_numpy creates a lazy leaf node
    xn = np.random.uniform(size=(2, 3))
    lx = ar.do("from_numpy", xn, like="autoray.lazy")
    assert isinstance(lx, lazy.LazyArray)
    assert_allclose(lx.compute(), xn)

    # with a dtype the cast is lazy too
    ly = ar.do("from_numpy", xn, dtype="float32", like="autoray.lazy")
    assert isinstance(ly, lazy.LazyArray)
    assert ar.get_dtype_name(ly.compute()) == "float32"

    with pytest.raises(TypeError, match="device"):
        ar.do("from_numpy", xn, device="cuda:0", like="autoray.lazy")


class TestLazyNamespace:
    def test_dtype_not_inferred(self):
        import numpy as np

        a = lazy.array(np.ones(3, dtype="complex128"))
        b = lazy.array(np.ones(3, dtype="float32"))
        xa = ar.get_namespace(a)
        assert xa is ar.get_namespace(b)
        assert xa is ar.get_namespace("autoray.lazy")
        assert xa._dtype is None
        assert ar.get_dtype_name(xa.zeros((2,)).compute()) == "float64"

    def test_explicit_dtype(self):
        import numpy as np

        a = lazy.array(np.ones(3, dtype="complex128"))
        xp = ar.get_namespace(a, dtype="float32")
        assert ar.get_dtype_name(xp.zeros((2,)).compute()) == "float32"


class TestLazyRandom:
    _BACKENDS = (
        "cupy",
        "dask",
        "jax",
        "mlx",
        "numpy",
        "tensorflow",
        "torch",
    )

    @pytest.mark.parametrize("dist", ["normal", "uniform", "rademacher"])
    @pytest.mark.parametrize(
        "backend,dtype,fn",
        gen_params(
            backends=_BACKENDS,
            dtypes=...,
            fns=["random.array"],
        ),
    )
    def test_compute_backend_dtype_device(self, backend, dtype, fn, dist):
        like = gen_rand((), backend, dtype)
        lazy_like = lazy.array(like)
        x = ar.do(fn, (2, 3), dist=dist, like=lazy_like)

        assert isinstance(x, lazy.LazyArray)
        assert x.backend == backend
        assert x.shape == (2, 3)
        assert x.fn_name == "random_array"

        y = x.compute()
        assert ar.infer_backend(y) == backend
        assert ar.get_dtype_name(y) == dtype

        _, like_device, _ = ar.infer_backend_device_dtype(like)
        _, actual_device, _ = ar.infer_backend_device_dtype(y)
        assert str(actual_device) == str(like_device)

    def test_direct_lazy_backend(self):
        x = ar.do(
            "random.array",
            (2, 3),
            dtype="float32",
            like="autoray.lazy",
        )
        assert isinstance(x, lazy.LazyArray)
        assert x.backend == "numpy"
        assert x.shape == (2, 3)
        assert ar.get_dtype_name(x.compute()) == "float32"

    def test_explicit_dtype_and_device_keep_backend(self):
        torch = pytest.importorskip("torch")
        like = lazy.array(torch.ones((), dtype=torch.float64))
        x = ar.do(
            "random.array",
            (2, 3),
            dtype="float32",
            device="cpu",
            like=like,
        ).compute()
        assert isinstance(x, torch.Tensor)
        assert x.dtype == torch.float32
        assert x.device.type == "cpu"

    def test_seed_passed_through(self):
        import numpy as np

        like = lazy.array(np.ones(3))
        x = ar.do("random.array", (3,), rng=7, like=like).compute()
        y = ar.do("random.array", (3,), rng=7, like=like).compute()
        assert ar.do("allclose", x, y)

    def test_concrete_generator_passed_through(self):
        import numpy as np

        like = lazy.array(np.ones(3))
        x = ar.do(
            "random.array", (3,), rng=np.random.default_rng(7), like=like
        ).compute()
        assert ar.do("allclose", x, np.random.default_rng(7).normal(size=3))

    def test_compute_caches_sample(self):
        x = ar.do("random.array", (2, 3), like="autoray.lazy")
        y = x.compute()
        assert x.compute() is y

    @pytest.mark.parametrize(
        "backend,fn",
        gen_params(backends=_BACKENDS, fns=["random.array"]),
    )
    def test_compiled_draws_are_independent_and_fresh(self, backend, fn):
        like_data = gen_rand((), backend, "float32")
        like = lazy.array(like_data)
        x = ar.do(fn, (20,), like=like)
        y = ar.do(fn, (20,), like=like)
        compiled = lazy.Function(like, (x, y))

        x1, y1 = compiled(like_data)
        x2, y2 = compiled(like_data)
        assert not ar.do("allclose", x1, y1)
        assert not ar.do("allclose", x2, y2)
        assert not ar.do("allclose", x1, x2)
        assert not ar.do("allclose", y1, y2)

    def test_compiled_draw_is_pickleable(self):
        import pickle

        x = ar.do("random.array", (2, 3), like="autoray.lazy")
        fn = pickle.loads(pickle.dumps(lazy.Function((), x)))
        x1 = fn()
        x2 = fn()
        assert not ar.do("allclose", x1, x2)

    def test_shared_intermediates_do_not_merge_draws(self):
        with lazy.shared_intermediates():
            x = ar.do("random.array", (2, 3), like="autoray.lazy")
            y = ar.do("random.array", (2, 3), like="autoray.lazy")
        assert x is not y

    def test_complexity_cost(self):
        from autoray.experimental.complexity_tracing import compute_cost

        x = ar.do("random.array", (2, 3), like="autoray.lazy")
        assert compute_cost(x, print_missed=False) == 6


class TestLazyGenerator:
    _BACKENDS = TestLazyRandom._BACKENDS

    @pytest.mark.parametrize(
        "backend,dtype,fn",
        gen_params(
            backends=_BACKENDS,
            dtypes=...,
            fns=["random.default_rng"],
            requires="random.array",
        ),
    )
    def test_draw_backend_dtype(self, backend, dtype, fn):
        like = lazy.array(gen_rand((), backend, dtype))
        rng = ar.do(fn, 42, like=like)
        assert isinstance(rng, lazy.random.LazyGenerator)
        assert rng.backend == backend

        x = ar.do("random.array", (2, 3), rng=rng, like=like)
        assert x.backend == backend
        assert x.shape == (2, 3)
        y = x.compute()
        assert ar.infer_backend(y) == backend
        assert ar.get_dtype_name(y) == dtype

    def test_generator_supplies_backend(self):
        import numpy as np

        rng = ar.do("random.default_rng", 42, like="autoray.lazy")
        x = ar.do("random.array", (2, 3), rng=rng)
        assert isinstance(x, lazy.LazyArray)
        assert x.backend == "numpy"
        assert isinstance(x.compute(), np.ndarray)

    def test_default_rng_returns_lazy_generator(self):
        rng = ar.do("random.default_rng", 42, like="autoray.lazy")
        assert ar.do("random.default_rng", rng) is rng

    @pytest.mark.parametrize(
        "method,kwargs",
        [
            ("normal", {"loc": 1.0, "scale": 2.0}),
            ("standard_normal", {}),
            ("uniform", {"low": -1.0, "high": 1.0}),
            ("random", {}),
        ],
    )
    def test_methods(self, method, kwargs):
        rng = ar.do("random.default_rng", 42, like="autoray.lazy")
        x = getattr(rng, method)(size=(2, 3), **kwargs)
        assert x.fn_name == "random_array"
        assert x.shape == (2, 3)
        assert x.compute().shape == (2, 3)
        assert getattr(rng, method)(**kwargs).shape == ()

    def test_draws_share_generator(self):
        rng = ar.do("random.default_rng", 42, like="autoray.lazy")
        x = rng.normal(size=(3,))
        y = rng.normal(size=(3,))
        (gx,) = x.deps
        (gy,) = y.deps
        assert gx is gy
        assert gx.fn_name == "default_rng"
        assert not ar.do("allclose", *lazy.compute((x, y)))

    def test_compiled_seeded_draws_repeat(self):
        import pickle

        import numpy as np

        like = lazy.Variable((3,), backend="numpy")
        rng = ar.do("random.default_rng", 42, like=like)
        z = like + rng.normal(size=(3,))
        fn = lazy.Function(like, z)
        x = np.ones(3)
        assert ar.do("allclose", fn(x), fn(x))
        fn2 = pickle.loads(pickle.dumps(fn))
        assert ar.do("allclose", fn(x), fn2(x))

    def test_compiled_unseeded_draws_fresh(self):
        import numpy as np

        like = lazy.Variable((3,), backend="numpy")
        rng = ar.do("random.default_rng", like=like)
        fn = lazy.Function(like, like + rng.normal(size=(3,)))
        x = np.ones(3)
        assert not ar.do("allclose", fn(x), fn(x))

    def test_complexity_cost(self):
        from autoray.experimental.complexity_tracing import (
            compute_cost,
            compute_cost_scalings,
        )

        rng = ar.do("random.default_rng", 42, like="autoray.lazy")
        a = rng.normal(size=(2, 3))
        b = ar.do("random.array", (3, 5), rng=rng)
        z = a @ b
        assert compute_cost(z, allow_missed=False) == 6 + 15 + 30
        scalings = compute_cost_scalings(
            z, {"n": 2, "m": 3, "k": 5}, allow_missed=False
        )
        assert {op["name"] for op in scalings} == {
            "default_rng",
            "matmul",
            "random_array",
        }
