import pytest

from pear.envs.libero.env import LiberoEnv
from pear.sim.env import StatelessEnv


class FatalError(RuntimeError):
    pass


@pytest.mark.parametrize(
    "exc",
    [
        FatalError("Offscreen framebuffer is not complete, error 0x8cdd"),
        FatalError("unexpected MuJoCo error"),
        RuntimeError("Offscreen framebuffer is not complete, error 0x8cdd"),
        RuntimeError("EGL error 0x8cdd"),
        RuntimeError("Offscreen framebuffer allocation failed"),
    ],
)
def test_libero_env_treats_fatal_gl_errors_as_fatal(exc):
    assert not StatelessEnv.is_fatal_error(exc)
    assert LiberoEnv.is_fatal_error(exc)


@pytest.mark.parametrize("exc", [ValueError("invalid action"), RuntimeError("transient scene error")])
def test_libero_env_keeps_regular_exceptions_non_fatal(exc):
    assert not StatelessEnv.is_fatal_error(exc)
    assert not LiberoEnv.is_fatal_error(exc)
