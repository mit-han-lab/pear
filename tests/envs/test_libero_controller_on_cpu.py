import pkgutil
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture(params=("libero", "libero_plus", "libero_pro"))
def controller(request):
    cls = pkgutil.resolve_name(f"pear.envs.{request.param}.controller.MotionController")
    motion = cls.__new__(cls)
    motion.observation = {}
    motion.scene = Mock()
    motion._arm_offsets = Mock(return_value=np.zeros(6))
    motion._grip_direction = Mock(return_value=0.0)
    return motion


@pytest.mark.parametrize("motion_outcome", ["reached", "stopped"])
def test_motion_ends_the_episode_only_when_it_spends_the_last_step(controller, motion_outcome):
    controller.scene.step.return_value = ({}, 0.0, False, {})
    controller._step_outcome = Mock(return_value=motion_outcome)

    for budget, expected in ((2, (False, motion_outcome)), (1, (True, "budget"))):
        _, actions, rewards, done, outcome = controller.move(budget)
        assert (done, outcome) == expected
        assert len(actions) == len(rewards) == 1


def test_task_success_on_the_last_step_preserves_the_reward(controller):
    controller.scene.step.return_value = ({}, 1.0, True, {})
    _, actions, rewards, done, outcome = controller.move(1)
    assert (done, outcome) == (True, "done")
    assert len(actions) == 1
    assert rewards == [1.0]


def test_action_timeout_leaves_the_episode_open(controller):
    controller.MAX_ACTION_STEP_N = 2
    controller.scene.step.return_value = ({}, 0.0, False, {})
    controller._step_outcome = Mock(return_value=None)
    _, actions, rewards, done, outcome = controller.move(3)
    assert (done, outcome) == (False, "timeout")
    assert len(actions) == len(rewards) == 2
