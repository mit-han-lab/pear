from __future__ import annotations

# NVIDIA GL shader cache path, set before libGL loads (before mujoco / OpenGL / robosuite / libero are imported): the
# default ~/.cache/nvidia/GLCache on the network file system makes the driver hang in the cache lookup inside
# mujoco.MjrContext; a local per-uid directory also avoids collisions between users.
import os

os.environ.setdefault("__GL_SHADER_DISK_CACHE_PATH", f"/tmp/nvidia-glcache-{os.getuid()}")

import copy
import functools
import logging
import pickle
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from pear.envs.libero.controller import MotionController
from pear.sim.env import StatelessEnv
from pear.sim.process import SimulatorProcess
from pear.sim.schemas import EnvResult, ServerContext

# LIBERO, robosuite and mujoco are imported inside the methods: they exist only in the simulator's Python (the verl side
# imports it for setup_env and CAMERAS), and mujoco and robosuite only after _bind_rendering chose the GL device

logger = logging.getLogger(__name__)


class SnapshotCodec:
    """Turns a tree of dicts, lists, plain values and numpy values into plain Python values, and back."""

    TAG = "__numpy__"  # marks an encoded numpy value: its kind, dtype, shape and C-order bytes
    ARRAY = "ndarray"
    SCALAR = "scalar"

    @classmethod
    def encode(cls, value: Any) -> Any:
        # plain values: pickle writes them the same way whatever process made them
        if isinstance(value, np.ndarray):
            return {cls.TAG: cls.ARRAY, "dtype": value.dtype.str, "shape": value.shape, "data": value.tobytes()}
        if isinstance(value, np.generic):
            return {cls.TAG: cls.SCALAR, "dtype": value.dtype.str, "shape": (), "data": value.tobytes()}
        if isinstance(value, dict):
            return {key: cls.encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(cls.encode(item) for item in value)

        return value

    @classmethod
    def decode(cls, value: Any) -> Any:
        if isinstance(value, dict) and cls.TAG in value:
            array = np.frombuffer(value["data"], dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
            return array if value[cls.TAG] == cls.ARRAY else array[()]
        if isinstance(value, dict):
            return {key: cls.decode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(cls.decode(item) for item in value)

        return value


class LiberoEnv(StatelessEnv):
    """The env class of the LIBERO environment family: a call replays the episode's native actions (LIBERO's 20 Hz OSC
    deltas) and has a MotionController carry out one action of the protocol."""

    ACTION_DIM = 7  # LIBERO's native action: end-effector deltas (xyz, axis-angle) + gripper
    FRAME_SIZE = 512  # square frames, pixels
    # the side an instruction names -> the side the rotated frames show it on
    MIRRORED_SIDE_BY_SIDE = {"left": "right", "right": "left"}
    # the native actions an episode of each suite may take
    MAX_STEP_N_BY_SUITE = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
    SEED = 7  # the LIBERO evaluation's seed
    TRIALS_PER_TASK = 50  # LIBERO's initial states per task
    STABILIZATION_STEP_N = 10  # no-op steps after the reset while the objects settle (the LIBERO evaluation's wait)
    STABILIZATION_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])  # no motion, the gripper open
    RENDER_THREAD_N = 4  # llvmpipe threads per simulator process
    # one BLAS/OpenMP thread per process: a rollout machine runs many servers, and more threads would oversubscribe its
    # cores
    SINGLE_THREAD_VARIABLES = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    # the protocol's cameras -> LIBERO's observation keys
    OBSERVATION_KEY_BY_CAMERA = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}
    # the Ray resource a rollout machine offers per CPU slot of a server (scripts/start_ray_node.sh)
    SLOT_RESOURCE = "libero"
    # a server: one simulator process on one of those slots
    SERVER_RESOURCES = {"num_cpus": 1, "resources": {SLOT_RESOURCE: 1}}
    START_TIMEOUT_S = 600.0  # importing LIBERO/mujoco in the simulator process from a cold file cache
    # the family's conversation (EnvironmentTool)
    SCHEMA = MotionController.SCHEMA
    CAMERAS = ("agentview", "wrist")  # the frames of an observation, in this order
    ENVIRONMENT_PROMPT = Path(__file__).with_name("environment_prompt.md").read_text().strip()
    # beyond this the simulator process is hung, even in a replay of the longest episode (520 steps)
    ROLLOUT_TIMEOUT_S = 180.0
    # a call takes the episode's snapshot (its scene's whole state after its last call) and restores it into the
    # process's warm scene instead of replaying; without one, or one that does not restore, it replays
    SNAPSHOTS = True
    SNAPSHOT_VERSION = 1  # of a snapshot's layout: a snapshot of another version replays instead
    # what a process's warm scene is of, and so what a server stays warm on: a task's scenes differ by trial only in
    # MuJoCo's state, which a snapshot sets whole
    WARM_FIELDS = ("suite", "task_id")
    IMAGE_MODALITY = "image"  # robosuite's camera observables: their frames are rendered, never in a snapshot
    # the Python-side state MuJoCo's state does not hold, by its holder: robosuite's env, each observable (its sampling
    # clock and last value), the robot (its torques and buffers), the robot's controller (its goals and its view of the
    # arm as of its last update) and its gripper (its command)
    ENV_STATE = ("timestep", "cur_time", "done")
    OBSERVABLE_STATE = ("_time_since_last_sample", "_current_delay", "_sampled", "_current_observed_value")
    ROBOT_STATE = ("torques",)
    ROBOT_BUFFERS = (
        "recent_qpos",
        "recent_actions",
        "recent_torques",
        "recent_ee_forcetorques",
        "recent_ee_pose",
        "recent_ee_vel",
        "recent_ee_vel_buffer",
        "recent_ee_acc",
    )
    CONTROLLER_STATE = (
        "goal_pos",
        "goal_ori",
        "relative_ori",
        "ori_ref",
        "ee_pos",
        "ee_ori_mat",
        "ee_pos_vel",
        "ee_ori_vel",
        "joint_pos",
        "joint_vel",
        "J_pos",
        "J_ori",
        "J_full",
        "mass_matrix",
        "torques",
        "new_update",
        "initial_joint",
        "initial_ee_pos",
        "initial_ee_ori_mat",
        "kp",
        "kd",
    )
    GRIPPER_STATE = ("current_action",)

    # LIBERO benchmark object per suite (instruction, bddl file, init states), process-wide
    _benchmark_by_suite: dict[str, Any] = {}
    _render_cache: dict[tuple, Any] = {}  # the skipped renders' stand-in frames by size, process-wide
    # the process's one live scene, kept between calls (the episodes' envs share it): its warm key (WARM_FIELDS' values)
    # and, for the snapshots, MuJoCo's integration state before its last physics step
    _warm_scene: Any = None
    _warm_key: tuple | None = None
    _pre_step_state: np.ndarray | None = None

    def __init__(self, suite: str, task_id: int, trial_id: int) -> None:
        if suite not in self.MAX_STEP_N_BY_SUITE:
            raise ValueError(f"unknown suite {suite!r}; known: {sorted(self.MAX_STEP_N_BY_SUITE)}")
        assert 0 <= int(trial_id) < self.TRIALS_PER_TASK, (
            f"trial {trial_id} out of range (0..{self.TRIALS_PER_TASK - 1})"
        )

        self.suite = suite
        self.task_id = int(task_id)
        self.trial_id = int(trial_id)

        self.scene: Any = None  # the OffScreenRenderEnv of the current call, the process's warm one: None between calls

        self._scene_cls = self._bind_rendering()

    @classmethod
    def server_n(cls, config: dict[str, Any], cluster_resources: dict[str, float]) -> int:
        """Returns one server per slot the cluster's rollout machines offer."""
        slot_n = int(cluster_resources.get(cls.SLOT_RESOURCE, 0))
        if slot_n == 0:
            raise RuntimeError(
                f"no machine of the Ray cluster offers the resource {cls.SLOT_RESOURCE}: scripts/start_ray_node.sh "
                "gives a rollout machine LIBERO_SERVERS_PER_NODE of it, a server each"
            )

        return slot_n

    @classmethod
    def setup_env(cls, context: ServerContext) -> tuple[list[SimulatorProcess], int]:
        """Sets up the server's one simulator process: the LIBERO simulator environment's Python (LIBERO_PYTHON) runs it
        from this repository with the machine's variables, one BLAS thread and Mesa's software rendering
        (LIBERO_MESA_DIR)."""
        mesa_dir = os.environ["LIBERO_MESA_DIR"]
        variables = {
            **os.environ,
            **cls.SINGLE_THREAD_VARIABLES,
            # Mesa's EGL vendor and DRI drivers, its software device, llvmpipe with RENDER_THREAD_N threads, no CUDA
            "LD_LIBRARY_PATH": f"{mesa_dir}/lib"
            + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""),
            "__EGL_VENDOR_LIBRARY_FILENAMES": f"{mesa_dir}/share/glvnd/egl_vendor.d/50_mesa.json",
            "LIBGL_DRIVERS_PATH": f"{mesa_dir}/lib/dri",
            "GALLIUM_DRIVER": "llvmpipe",
            "LIBGL_ALWAYS_SOFTWARE": "1",  # without it Mesa refuses to initialize the display
            "LP_NUM_THREADS": str(cls.RENDER_THREAD_N),
            "XDG_RUNTIME_DIR": os.path.join(os.environ.get("TMPDIR", "/tmp"), f"xdg_{os.environ['USER']}"),
            "CUDA_VISIBLE_DEVICES": "",
        }

        process = SimulatorProcess(
            "sim", cls, os.environ["LIBERO_PYTHON"], [], variables, SimulatorProcess.PEAR_ROOT, context.log_dir
        )

        return [process], 1

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        return f"{env_args['suite']}/task_{env_args['task_id']}"

    @classmethod
    def affinity_key(cls, env_args: dict[str, Any]) -> tuple:
        return tuple(env_args[field] for field in cls.WARM_FIELDS)

    def rollout(
        self, history: list[list[float]], action: dict[str, Any] | None, snapshot: bytes | None = None
    ) -> EnvResult:
        """Carries out ``action`` in the episode, restored from ``snapshot`` or else replayed from ``history``."""
        # snapshot: the scene after the episode's last call, restored into the process's warm scene; without one, or one
        # that does not restore, the native actions of history are replayed unrendered from the initial state. action
        # None is the initial observation; the result's "snapshot" is the scene after it (None once the episode is done)
        max_step_n = self.MAX_STEP_N_BY_SUITE[self.suite]
        history = np.asarray(history, dtype=np.float64).reshape(-1, self.ACTION_DIM)
        if len(history) > max_step_n:
            raise ValueError(f"{len(history)} history actions exceed the {self.suite} budget of {max_step_n} steps")

        try:
            observation = None
            if snapshot is not None:
                try:
                    observation = self._restore(snapshot, len(history))
                except Exception:  # the replay below gives the episode as well: a snapshot is never required
                    logger.warning("LiberoEnv: a snapshot did not restore, the episode replayed", exc_info=True)
            is_restored = observation is not None
            if not is_restored:
                observation = self._open_scene()

                for native_action in history:  # as executed: no discretization of the gripper (0 holds it)
                    observation = self._step(native_action)

            actions: list[list[float]] = []
            rewards: list[float] = []
            outcome = None
            done = len(history) >= max_step_n  # nothing left to execute: the budget is already spent
            if action is not None and not done:
                with self._no_render():  # the controller steps the scene and reads only proprioception
                    observation, actions, rewards, done, outcome = MotionController(
                        self.scene, observation, action
                    ).move(max_step_n - len(history))

            result: EnvResult = {
                "images": None,  # the frames come below, while the episode goes on
                "state": MotionController.state(self.scene, observation),
                "actions": actions,
                "rewards": rewards,
                "done": done,
                "executed": len(actions),
                "outcome": outcome,  # reached | stopped | done | budget | timeout
                "instruction": re.sub(
                    r"\b(left|right)\b",
                    lambda match: self.MIRRORED_SIDE_BY_SIDE[match.group(1)],
                    str(self._benchmark().get_task(self.task_id).language),
                ),
            }
            # the scene as the episode goes on from it, before its frames are rendered: a render moves the camera
            # observables, which a replay never renders before its end
            result["snapshot"] = None if done else self._snapshot(len(history) + len(actions))
            if not done:
                # the reset rendered its last step; a replay, a restore and the action nothing
                if len(history) or actions or is_restored:
                    observation = self.scene.env._get_observations(force_update=True)

                # each camera's RGB frame, rotated 180 degrees
                result["images"] = [
                    Image.fromarray(
                        np.ascontiguousarray(
                            observation[self.OBSERVATION_KEY_BY_CAMERA[camera]][::-1, ::-1], dtype=np.uint8
                        )
                    )
                    for camera in self.CAMERAS
                ]
        except BaseException:
            self._close_scene()  # a call that failed leaves no scene to go on from
            raise
        finally:
            # the scene stays, warm for the task's next call, held by the class alone: an episode's env (the process
            # keeps one per episode's env args) holds none between calls
            self.scene = None

        return result

    def _bind_rendering(self):
        """Binds this process's GL backend (Mesa's EGL software device), then imports the simulator packages."""
        # EGL is only the headless way to get a GL context; the device behind it is Mesa's software device (llvmpipe,
        # CPU): setup_env points EGL at the Mesa prefix and hides every GPU. MuJoCo binds its EGL display and robosuite
        # its GL binding at import time, so the device is chosen first.
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["EGL_PLATFORM"] = "device"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        # setup_env names the directory: Mesa creates its anonymous memory files there
        os.makedirs(os.environ["XDG_RUNTIME_DIR"], exist_ok=True)
        # with Mesa's vendor file the EGL device list holds only its software device
        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

        import mujoco  # noqa: F401  (initializes the EGL display on the software device)
        import robosuite.utils.binding_utils  # noqa: F401  (binds robosuite's renderer to that display)
        from libero.libero.envs import OffScreenRenderEnv

        return OffScreenRenderEnv

    def _restore(self, snapshot: bytes, history_n: int) -> dict[str, np.ndarray]:
        """Puts the episode's scene in the state of ``snapshot`` and returns robosuite's observation of it."""
        # the snapshot is the state after history_n native actions, restored into the process's warm scene of the task
        # (built first if there is none); the observation's proprioception is current, its frames stale; a snapshot not
        # of this episode is a ValueError
        import mujoco

        state = SnapshotCodec.decode(pickle.loads(snapshot))
        env_args = self._env_args()
        if state["version"] != self.SNAPSHOT_VERSION or state["env_args"] != env_args or state["step_n"] != history_n:
            raise ValueError(
                f"a snapshot of {state['env_args']} after {state['step_n']} steps (version {state['version']}), not of "
                f"{env_args} after {history_n}"
            )
        cls = type(self)
        if cls._warm_scene is None or cls._warm_key != self.affinity_key(env_args):
            self._open_scene()  # the task's scene: the snapshot sets the whole state, whatever trial it was built for
        self.scene = cls._warm_scene

        # MuJoCo's state before the snapshot's last physics step, then that step again: the integration state and every
        # derived quantity come out as the snapshot's scene had them after it
        env = self.scene.env
        sim = env.sim
        spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_setState(sim.model._model, sim.data._data, state["pre_step_state"], spec)
        sim.step()

        # the Python-side state, the decoded objects themselves: nothing else refers to them
        robot = env.robots[0]
        for name, value in state["env"].items():
            setattr(env, name, value)
        env._obs_cache.clear()
        env._obs_cache.update(state["obs_cache"])
        for name, attrs in state["observables"].items():
            for attr, value in attrs.items():
                setattr(env._observables[name], attr, value)
        for name, value in state["robot"].items():
            setattr(robot, name, value)
        for name, attrs in state["robot_buffers"].items():
            vars(getattr(robot, name)).update(attrs)
        for name, value in state["controller"].items():
            setattr(robot.controller, name, value)
        for name, value in state["gripper"].items():
            setattr(robot.gripper, name, value)

        return env._get_observations()

    def _open_scene(self) -> dict[str, np.ndarray]:
        """A fresh ``OffScreenRenderEnv`` for the episode's task, reset to its trial's initial state and stabilized: the
        last stabilization step's observation, rendered."""
        self._close_scene()

        bddl_file = self._benchmark().get_task_bddl_file_path(self.task_id)
        with self._permissive_torch_load():  # LIBERO's init-state files predate torch.load's weights_only default
            init_state = self._benchmark().get_task_init_states(self.task_id)[self.trial_id]

        # LIBERO renders every camera at one resolution (OffScreenRenderEnv takes a single camera_heights/widths)
        self.scene = self._scene_cls(
            bddl_file_name=bddl_file, camera_heights=self.FRAME_SIZE, camera_widths=self.FRAME_SIZE, hard_reset=False
        )

        self.scene.seed(self.SEED)
        self.scene.reset()
        self.scene.set_init_state(init_state)
        self._hook_steps()
        cls = type(self)
        cls._warm_scene, cls._warm_key = self.scene, self.affinity_key(self._env_args())

        # the last stabilization step is rendered: its observation is the episode's first
        for _ in range(self.STABILIZATION_STEP_N - 1):
            self._step(self.STABILIZATION_ACTION)
        observation, _, _, _ = self.scene.step(self.STABILIZATION_ACTION)

        return observation

    @staticmethod
    @contextmanager
    def _permissive_torch_load():
        """Lets ``torch.load`` deserialize numpy arrays inside (LIBERO's init-state files predate ``weights_only``)."""
        torch_load = torch.load

        @functools.wraps(torch_load)
        def permissive_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return torch_load(*args, **kwargs)

        torch.load = permissive_load

        try:
            yield
        finally:
            torch.load = torch_load

    def _env_args(self) -> dict[str, Any]:
        """Returns the episode's env args."""
        return {"suite": self.suite, "task_id": self.task_id, "trial_id": self.trial_id}

    def _hook_steps(self) -> None:
        """Has the scene's sim keep MuJoCo's integration state from just before each physics step."""
        # a snapshot holds that state: restoring it then stepping once leaves every derived quantity as the saved scene
        # had it
        import mujoco

        cls = type(self)
        sim = self.scene.sim
        spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        cls._pre_step_state = np.empty(mujoco.mj_stateSize(sim.model._model, spec))
        pre_step_state, sim_step = cls._pre_step_state, sim.step

        def hooked_step(with_udd: bool = True) -> None:
            mujoco.mj_getState(sim.model._model, sim.data._data, pre_step_state, spec)
            sim_step(with_udd)

        sim.step = hooked_step

    def _step(self, native_action: np.ndarray) -> dict[str, np.ndarray]:
        """One native action without rendering; the observation's proprioception is current, its frames are not."""
        with self._no_render():
            observation, _, _, _ = self.scene.step(native_action)

        return observation

    def _snapshot(self, step_n: int) -> bytes:
        """The scene's whole state as bytes, after ``step_n`` native actions of the episode."""
        # MuJoCo's integration state before the last physics step and the Python-side state of robosuite's env: its
        # observables (the cameras' aside), its robot, the robot's controller and its gripper
        env = self.scene.env
        robot = env.robots[0]
        # the observables in their own order, so that equal states give equal bytes whatever process saves them
        observable_names = [
            name for name, observable in env._observables.items() if observable.modality != self.IMAGE_MODALITY
        ]
        state = {
            "version": self.SNAPSHOT_VERSION,
            "env_args": {"suite": self.suite, "task_id": self.task_id, "trial_id": self.trial_id},
            "step_n": step_n,
            "pre_step_state": type(self)._pre_step_state.copy(),
            "env": {name: copy.deepcopy(getattr(env, name)) for name in self.ENV_STATE},
            "obs_cache": {
                name: copy.deepcopy(env._obs_cache[name]) for name in observable_names if name in env._obs_cache
            },
            "observables": {
                name: {attr: copy.deepcopy(getattr(env._observables[name], attr)) for attr in self.OBSERVABLE_STATE}
                for name in observable_names
            },
            "robot": {name: copy.deepcopy(getattr(robot, name)) for name in self.ROBOT_STATE},
            "robot_buffers": {name: copy.deepcopy(vars(getattr(robot, name))) for name in self.ROBOT_BUFFERS},
            "controller": {name: copy.deepcopy(getattr(robot.controller, name)) for name in self.CONTROLLER_STATE},
            "gripper": {name: copy.deepcopy(getattr(robot.gripper, name)) for name in self.GRIPPER_STATE},
        }

        return pickle.dumps(SnapshotCodec.encode(state), protocol=pickle.HIGHEST_PROTOCOL)

    def _close_scene(self) -> None:
        """Drops the process's warm scene (its EGL renderer and MuJoCo scene), which this env may be using."""
        cls = type(self)
        if cls._warm_scene is not None:
            cls._warm_scene.close()
        cls._warm_scene = cls._warm_key = cls._pre_step_state = None
        self.scene = None

    @contextmanager
    def _no_render(self):
        """The scene's steps inside skip the camera renders: their observations carry stale frames."""
        sim = self.scene.sim
        render = sim.render
        sim.render = self._noop_render

        try:
            yield
        finally:
            sim.render = render

    def _benchmark(self):
        benchmark = self._benchmark_by_suite.get(self.suite)
        if benchmark is None:
            from libero.libero.benchmark import get_benchmark_dict

            benchmark = self._benchmark_by_suite[self.suite] = get_benchmark_dict()[self.suite]()
            logger.info("LiberoEnv: suite %s, %d tasks", self.suite, benchmark.n_tasks)

        return benchmark

    def _noop_render(
        self,
        width: int | None = None,
        height: int | None = None,
        *,
        camera_name: str | None = None,
        depth: bool = False,
        mode: str = "offscreen",
        device_id: int = -1,
        segmentation: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Cached render stub that skips actual rendering."""
        h, w = height or 1, width or 1
        key = (h, w, depth)

        result = self._render_cache.get(key)
        if result is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)  # RGB
            result = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = result

        return result
