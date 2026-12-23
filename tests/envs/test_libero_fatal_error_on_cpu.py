import pytest

from pear.envs.libero.env import LiberoEnv
from pear.envs.libero_plus.env import LiberoPlusEnv
from pear.envs.libero_pro.env import LiberoProEnv
from pear.sim.env import StatelessEnv

ENV_CLASSES = (LiberoEnv, LiberoPlusEnv, LiberoProEnv)


class FatalError(RuntimeError):
    pass


@pytest.mark.parametrize("env_class", ENV_CLASSES)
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
def test_libero_env_treats_fatal_gl_errors_as_fatal(env_class, exc):
    assert not StatelessEnv.is_fatal_error(exc)
    assert env_class.is_fatal_error(exc)


@pytest.mark.parametrize("env_class", ENV_CLASSES)
@pytest.mark.parametrize("exc", [ValueError("invalid action"), RuntimeError("transient scene error")])
def test_libero_env_keeps_regular_exceptions_non_fatal(env_class, exc):
    assert not StatelessEnv.is_fatal_error(exc)
    assert not env_class.is_fatal_error(exc)
