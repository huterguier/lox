import jax
import jax.numpy as jnp
import pytest
from functions import (
    f_add,
    f_call,
    f_cond,
    f_grad,
    f_id,
    f_jit,
    f_remat,
    f_scan,
    f_while,
)

import lox

functions = [
    (f_id, {"x"}),
    (f_add, {"x", "z"}),
    (f_scan, {"carry", "x"}),
    (f_call, {"x"}),
    (f_jit, {"x"}),
    (f_cond, {"branch", "x"}),
    (f_grad, {"x"}),
    (f_remat, {"x"}),
]


def f_scan_carry(x):
    def step(carry, x):
        carry = carry + x
        lox.log({"c": carry})
        return carry, carry

    return jax.lax.scan(step, 0.0, x)[0]


def f_scan_pytree(x):
    def step(carry, x):
        carry = carry + x
        lox.log({"c": carry})
        return carry, {"a": carry, "b": (carry * 2, carry * 3)}

    return jax.lax.scan(step, 0.0, x)


def f_scan_cond(x):
    branch = jax.jit(f_scan_carry)
    return jax.lax.cond(x.sum() > 0, branch, branch, x)


def f_scan_nested(x):
    def outer(carry, row):
        inner = f_scan_carry(row)
        lox.log({"outer": inner})
        return carry + inner, inner

    return jax.lax.scan(outer, 0.0, x)


# scan bodies whose log outputs must survive an enclosing transformation
scan_functions = [
    (f_scan_pytree, (4,), {"c": (4,)}),
    (jax.grad(f_scan_carry), (4,), {"c": (4,)}),
    (jax.vmap(f_scan_carry), (3, 4), {"c": (12, 1)}),
    (f_scan_cond, (4,), {"c": (4,)}),
    (f_scan_nested, (3, 4), {"c": (12,), "outer": (3,)}),
]


@pytest.fixture(params=[0, 1, 2])
def key(request):
    return jax.random.key(request.param)


@pytest.fixture(params=[(4,), (2, 3), (5, 5)])
def x(request, key):
    return jax.random.normal(key, request.param)


@pytest.mark.parametrize("f, expected_keys", functions)
def test_spool_output_unchanged(f, expected_keys, x):
    y_spooled, _ = lox.spool(f)(x)
    y_ref = f(x)
    assert jax.tree.all(jax.tree.map(jnp.allclose, y_spooled, y_ref))


@pytest.mark.parametrize("f, expected_keys", functions)
def test_spool_keys(f, expected_keys, x):
    _, logs = lox.spool(f)(x)
    assert set(logs.keys()) == expected_keys


@pytest.mark.parametrize("f, expected_keys", functions)
def test_spool_argnames(f, expected_keys, x):
    _, logs = lox.spool(f, argnames=["x"])(x)
    assert set(logs.keys()) == {"x"}


def test_spool_while_warns(x):
    with pytest.warns(UserWarning, match="while loops"):
        _, logs = lox.spool(f_while)(x)
    assert len(logs) == 0


def test_spool_vmap():
    x_batch = jnp.ones((3, 4))
    _, logs = jax.vmap(lox.spool(f_id))(x_batch)
    assert logs["x"].shape == (3, 1, 4)


def test_spool_interval():
    x = jnp.ones(100)
    _, logs = lox.spool(f_scan, interval=10)(x)
    assert logs["x"].shape[0] == 10


def test_spool_reduce():
    x = jnp.ones(10)
    _, logs = lox.spool(f_scan, reduce="mean")(x)
    assert logs["x"].shape[0] == 1


def test_spool_prefix():
    x = jnp.ones(4)
    _, logs = lox.spool(f_id, prefix="train/")(x)
    assert "train/x" in logs
    assert "x" not in logs


def test_spool_tags():
    def f(x):
        lox.log({"a": x}, tags=("train",))
        lox.log({"b": x}, tags=("eval",))
        return x

    x = jnp.ones(4)
    _, logs = lox.spool(f, tags=["train"])(x)
    assert "a" in logs
    assert "b" not in logs


def test_spool_log_bare_string_tag():
    def f(x):
        lox.log({"a": x}, tags="train")
        return x

    _, logs = lox.spool(f, tags=["train"])(jnp.ones(4))
    assert set(logs.keys()) == {"a"}


def _f_ab_train_c_eval(x):
    lox.log({"a": x, "b": x}, tags=("train",))
    lox.log({"c": x}, tags=("eval",))
    return x + 1


def test_spool_empty_argnames_selects_nothing():
    x = jnp.ones(4)
    _, logs = lox.spool(_f_ab_train_c_eval, argnames=[])(x)
    assert len(logs) == 0


def test_spool_empty_tags_selects_nothing():
    x = jnp.ones(4)
    _, logs = lox.spool(_f_ab_train_c_eval, tags=[])(x)
    assert len(logs) == 0


def test_spool_bare_string_argnames_is_exact_match():
    x = jnp.ones(4)

    def f(x):
        lox.log({"carry": x, "c": x})
        return x

    _, logs = lox.spool(f, argnames="carry")(x)
    assert set(logs.keys()) == {"carry"}


def test_spool_bare_string_tags_is_exact_match():
    x = jnp.ones(4)

    def f(x):
        lox.log({"a": x}, tags=("train",))
        lox.log({"b": x}, tags=("t",))
        return x

    _, logs = lox.spool(f, tags="train")(x)
    assert set(logs.keys()) == {"a"}


def test_spool_argnames_and_tags_is_and():
    x = jnp.ones(4)
    _, logs = lox.spool(_f_ab_train_c_eval, argnames=["a"], tags=["train"])(x)
    assert set(logs.keys()) == {"a"}


@pytest.mark.parametrize("f, shape, expected_shapes", scan_functions)
def test_spool_scan_variants(f, shape, expected_shapes):
    x = jnp.ones(shape)
    y_spooled, logs = lox.spool(f)(x)
    assert jax.tree.all(jax.tree.map(jnp.allclose, y_spooled, f(x)))
    assert {k: tuple(v.shape) for k, v in logs.items()} == expected_shapes


def test_spool_jit_with_consts():
    c = jnp.arange(4.0)

    @jax.jit
    def f(x):
        lox.log({"a": x + c})
        return x

    _, logs = lox.spool(lambda x: f(x))(1.0)
    assert jnp.allclose(logs["a"], 1.0 + c)


def _act(x, key):
    lox.log({"step": x.sum()})
    return x + 1, None


def _peak(x):
    lox.log({"peak": x.max()})
    return x


def _positive(x):
    lox.log({"sign": x.min()})
    return x


def _negative(x):
    lox.log({"sign": -x.min()})
    return x


def _update(x, key):
    x, _ = jax.lax.scan(_act, x, jax.random.split(key, 2))
    x = jax.jit(_peak)(x)
    x = jax.lax.cond(x.sum() > 0, _positive, _negative, x)
    lox.log({"update": x.mean()})
    return x


def test_spool_logs_from_inside_auto_axes_under_an_explicit_mesh():
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    update = jax.sharding.auto_axes(_update, out_sharding=jax.P("data"))

    @jax.jit
    @lox.spool
    def train(x, key):
        def step(x, key):
            return update(x, key), None

        return jax.lax.scan(step, x, jax.random.split(key, 3))[0]

    with jax.set_mesh(mesh):
        x = jax.sharding.reshard(jnp.zeros(4), jax.P("data"))
        y, logs = train(x, jax.random.key(0))
        assert jax.typeof(y).sharding.spec == jax.P("data")

    assert jnp.allclose(logs["step"], jnp.array([0.0, 4.0, 8.0, 12.0, 16.0, 20.0]))
    assert jnp.allclose(logs["peak"], jnp.array([2.0, 4.0, 6.0]))
    assert jnp.allclose(logs["sign"], jnp.array([2.0, 4.0, 6.0]))
    assert jnp.allclose(logs["update"], jnp.array([2.0, 4.0, 6.0]))


def test_spool_keeps_the_sharding_of_a_log_under_an_explicit_mesh():
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))

    def f(xs):
        def step(carry, x):
            lox.log({"x": x})
            return carry + x.sum(), None

        return jax.lax.scan(step, 0.0, xs)[0]

    with jax.set_mesh(mesh):
        xs = jax.sharding.reshard(jnp.ones((3, 4)), jax.P(None, "data"))
        _, logs = jax.jit(lox.spool(f))(xs)
        assert jax.typeof(logs["x"]).sharding.spec == jax.P(None, "data")
    assert logs["x"].shape == (3, 4)


def test_spool_logs_from_auto_axes_in_one_cond_branch_under_an_explicit_mesh():
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))

    def inner(x):
        lox.log({"a": x.sum()})
        return x

    def positive(x):
        return jax.sharding.auto_axes(inner, out_sharding=jax.P())(x)

    def negative(x):
        lox.log({"a": -x.sum()})
        return x

    def f(x):
        return jax.lax.cond(x.sum() > 0, positive, negative, x)

    with jax.set_mesh(mesh):
        _, logs = jax.jit(lox.spool(f))(jnp.ones(4))
    assert jnp.allclose(logs["a"], 4.0)


def test_spool_keeps_the_sharding_of_an_explicit_axes_log_under_an_auto_mesh():
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))

    def inner(x):
        lox.log({"x": x})
        return x

    def f(x):
        return jax.sharding.explicit_axes(inner, in_sharding=jax.P("data"))(x)

    with jax.set_mesh(mesh):
        _, logs = jax.jit(lox.spool(f))(jnp.ones(4))
        assert jax.typeof(logs["x"]).sharding.spec == jax.P(None, "data")
