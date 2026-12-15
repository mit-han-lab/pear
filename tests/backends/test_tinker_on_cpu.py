# ruff: noqa: E402 -- skip the optional backend before importing its modules
import pytest
from omegaconf import OmegaConf

tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")


@pytest.mark.parametrize(
    "override,message",
    [
        ("actor_rollout_ref.rollout.n=1", "at least two rollouts"),
        ("trainer.val_only=true", "does not support trainer.val_only"),
        ("trainer.val_before_train=true", "does not support trainer.val_before_train"),
        ("trainer.test_freq=1", "positive trainer.test_freq"),
        ("trainer.resume_mode=disable", "requires trainer.resume_mode=auto"),
        ("trainer.resume_mode=resume_path", "requires trainer.resume_mode=auto"),
        ("trainer.resume_from_path=/checkpoint", "does not support trainer.resume_from_path"),
        ("algorithm.adv_estimator=grpo_length_penalty", "requires algorithm.adv_estimator=grpo"),
        ("actor_rollout_ref.actor.entropy_coeff=0.2", "requires actor.entropy_coeff=0"),
        ("actor_rollout_ref.actor.use_kl_loss=true", "requires actor.use_kl_loss=false"),
        ("actor_rollout_ref.actor.ppo_mini_batch_size=2", "ppo_mini_batch_size to equal data.train_batch_size"),
    ],
)
def test_invalid_training_requests_fail_before_startup(tmp_path, monkeypatch, override, message):
    import sys
    from unittest.mock import Mock

    from pear.backends.tinker import main as backend

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tinker",
            f"run_dir={tmp_path / 'run'}",
            "tinker.model_revision=unused",
            "tinker.renderer=unused",
            "actor_rollout_ref.rollout.max_model_len=8192",
            "actor_rollout_ref.rollout.n=8",
            "data.max_prompt_length=4096",
            "data.max_response_length=4096",
            "data.train_batch_size=4",
            override,
        ],
    )
    runtime = Mock(side_effect=AssertionError("Simulator startup must not be reached"))
    monkeypatch.setattr(backend, "SimulatorRuntime", runtime)
    with pytest.raises(ValueError, match=message):
        backend.main()
    runtime.assert_not_called()
    assert not (tmp_path / "run").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.parametrize("learning_rate", [None, 2e-6])
async def test_training_stages_share_the_curriculum_without_model_gpu_settings(
    tmp_path, monkeypatch, stage, learning_rate
):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    from unittest.mock import AsyncMock, patch

    from pear.backends.tinker import main as backend
    from pear.backends.tinker.main import load_config
    from pear.backends.tinker.runtime import load_tasks

    root = Path(__file__).resolve().parents[2]
    model_dir = root / "examples/models/qwen3_8_27b_pear"
    python = tmp_path / "env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    python.chmod(0o755)
    env = {
        "PATH": os.environ["PATH"],
        "WORK_DIR": str(tmp_path),
        "RUN": str(tmp_path / "run"),
        "TINKER_ENV": str(python.parent.parent),
        "BACKEND": "tinker",
    }
    checkpoint = None if stage == 1 else f"tinker://stage{stage - 1}/weights/final"
    if checkpoint:
        env["MODEL"] = checkpoint
    if stage == 3:
        env.update(ROBODOJO_SERVER_N="2", ROBODOJO_APPS_PER_GPU="12")
    process = subprocess.run(
        [
            "bash",
            str(model_dir / f"train/run_stage{stage}.sh"),
            *([] if learning_rate is None else [f"actor_rollout_ref.actor.optim.lr={learning_rate}"]),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    module, name, *overrides = json.loads(process.stdout)
    assert (module, name) == ("-m", "pear.backends.tinker.main")
    with patch.dict(os.environ):
        config = load_config(overrides)
        assert os.environ["LIBERO_PYTHON"] == str(tmp_path / "envs/libero/bin/python")
        tools = OmegaConf.to_container(
            OmegaConf.load(config.actor_rollout_ref.rollout.multi_turn.tool_config_path), resolve=True
        )["tools"]
    tasks = load_tasks(config.data.train_files)
    assert len(tasks) == {1: 1500, 2: 2000, 3: 3968}[stage]
    assert {task.env_class for task in tasks} == {tool["config"]["env_class"] for tool in tools}
    if stage == 3:
        assert len(config.data.train_files) == 7 and len(set(config.data.train_files[1:])) == 1
        simulator = tools[1]["config"]
        assert int(simulator["server_n"]) == 2 and int(simulator["apps_per_gpu"]) == 12
        assert int(simulator["response_budget"]) == 160000
    main = AsyncMock()
    monkeypatch.setattr(backend.cookbook, "main", main)
    await backend.train(config, {})
    recipe = main.await_args.args[0]
    metadata = dict(
        line.split("=", 1)
        for line in (model_dir / "qwen3_8_27b.sh").read_text().splitlines()
        if line.startswith(("MODEL_REPO=", "MODEL_REVISION="))
    )
    assert recipe.model_name == metadata["MODEL_REPO"] + ":peft:262144"
    assert config.tinker.model_revision == metadata["MODEL_REVISION"]
    assert recipe.learning_rate == (1e-5 if learning_rate is None else learning_rate)
    assert recipe.load_checkpoint_path == checkpoint
    assert recipe.normalize_advantages and recipe.loss_reduction == "token_mean"
    assert recipe.adam_kwargs == {
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
    }
    assert recipe.max_tokens == (160000 if stage == 1 else 256000)
    assert recipe.async_config.groups_per_batch == 128 and config.actor_rollout_ref.rollout.n == 8
    assert recipe.async_config.require_full_batches
    assert config.actor_rollout_ref.rollout.max_model_len == 4096 + recipe.max_tokens
    assert "n_gpus_per_node" not in config.trainer and "nnodes" not in config.actor_rollout_ref.rollout
    assert "VERL_USE_EXTERNAL_MODULES" not in config.ray_kwargs.ray_init.runtime_env.env_vars
    assert all(Path(path).is_file() for path in config.data.train_files)
    assert Path(config.actor_rollout_ref.rollout.multi_turn.tool_config_path).is_file()


@pytest.fixture
def cookbook_rig(tmp_path, monkeypatch):
    import asyncio
    import io
    import json
    from collections import Counter
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock, Mock

    from PIL import Image
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.rl import train as cookbook

    from pear.backends.tinker import runtime
    from pear.sim.env import EpisodeLost

    trace = NS(active={}, peak=0, family_peak=Counter(), opened=Counter(), lost=False, constant_tasks={0})
    renderer = Mock()
    renderer.tokenizer.encode.return_value = [42]
    renderer.tokenizer.decode.return_value = '```json\n{"move": 1}\n```'
    image = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(image, format="PNG")

    def render_prompt(messages):
        # Put the task ID in the prompt so the optimizer's actual inputs identify its curriculum groups.
        task = int(messages[-1]["content"][0]["text"])
        return tinker.ModelInput(
            chunks=[
                tinker.EncodedTextChunk(tokens=[1, 2, task]),
                tinker.types.ImageChunk(data=image.getvalue(), format="png", expected_tokens=4),
            ]
        )

    renderer.build_generation_prompt.side_effect = render_prompt
    renderer.render_message.return_value = NS(
        header=tinker.EncodedTextChunk(tokens=[7]),
        output=[tinker.EncodedTextChunk(tokens=[8])],
        stop_overlap=None,
    )
    renderer._get_generation_suffix.return_value = [9]
    renderer.get_stop_sequences.return_value = [99]

    class Session:
        def __init__(self, config):
            self.config = config
            self.env_class = NS(session_cap=lambda config: config["cap"])
            self.members = {}

        async def open(self, episode):
            family, task = self.config["env_class"], episode.env_args["task"]
            self.members[episode.uid] = trace.opened[task]
            trace.opened[task] += 1
            trace.active[episode.uid] = family
            trace.peak = max(trace.peak, len(trace.active))
            trace.family_peak[family] = max(trace.family_peak[family], list(trace.active.values()).count(family))
            return [{"type": "text", "text": str(task)}], {"done": False}

        def system_prompt(self, result):
            return "Move the robot."

        async def step(self, episode, action):
            task = episode.env_args["task"]
            if task == 0 and not trace.lost:
                trace.lost = True
                raise EpisodeLost("restart this episode")
            await asyncio.sleep(0.003)
            done = episode.num_chunks == 1
            reward = int(done and task not in trace.constant_tasks and self.members[episode.uid] % 2)
            return [{"type": "text", "text": "observe again"}], {"done": done, "actions": [action], "rewards": [reward]}

        async def close(self, episode):
            trace.active.pop(episode.uid, None)
            self.members.pop(episode.uid, None)

    class Client:
        def __init__(self):
            self.tail = None
            self.updates = self.samples = self.overlap = 0
            self.training = False
            self.batches, self.optimizers, self.publishes, self.saves = [], [], [], []
            self.caps = set()
            self.block = None

        def submit(self, work):
            previous = self.tail

            async def ordered():
                if previous is not None:
                    await previous
                return await work()

            self.tail = asyncio.create_task(ordered())
            return self.tail

        def save_state(self, name, ttl_seconds=None):
            self.saves.append((name, ttl_seconds))

            async def save():
                return NS(path=f"tinker://test/weights/{name}")

            return self.submit(save)

        def save_weights_for_sampler(self, name, ttl_seconds=None):
            async def save():
                return NS(path=f"tinker://test/sampler_weights/{name}")

            return self.submit(save)

        def save_weights_and_get_sampling_client(self, **kwargs):
            self.publishes.append(kwargs)

            async def publish():
                return self

            return self.submit(publish)

        async def sample(self, *, prompt, num_samples, sampling_params):
            self.samples += 1
            self.caps.add(sampling_params.max_tokens)
            if self.block is not None:
                await self.block.wait()
            await asyncio.sleep(0.003)
            self.overlap += int(self.training)
            return NS(
                sequences=[
                    NS(tokens=[4, 5, 6], logprobs=[-1.0] * 3, stop_reason="stop", sequence_id=f"s{self.samples}")
                ],
                prompt_cache_hit_tokens=0,
            )

        def forward_backward(self, data, loss_fn, loss_fn_config=None):
            assert loss_fn == "stable_reinforce" and loss_fn_config == {"kl_coeff": 0.0}
            self.batches.append(data)

            async def update():
                self.training = True
                await asyncio.sleep(0.04)
                self.training = False
                return NS(loss_fn_outputs=[{"logprobs": d.loss_fn_inputs["logprobs"]} for d in data], metrics={})

            return self.submit(update)

        def optim_step(self, params):
            self.optimizers.append(params)

            async def update():
                self.updates += 1
                return NS(metrics={})

            return self.submit(update)

    client = Client()
    service = Mock()
    service.create_lora_training_client = AsyncMock(return_value=client)
    service.create_training_client_from_state_with_optimizer = AsyncMock(return_value=client)
    service.create_training_client_from_state = AsyncMock(return_value=client)
    monkeypatch.setattr(tinker, "ServiceClient", Mock(return_value=nullcontext(service)))
    monkeypatch.setattr(cookbook, "get_tokenizer", Mock(return_value=renderer.tokenizer))
    monkeypatch.setattr(cookbook, "fetch_model_pricing", Mock(return_value=None))
    monkeypatch.setattr(cookbook.model_info, "warn_if_renderer_not_recommended", Mock())
    monkeypatch.setattr(checkpoint_utils, "check_renderer_name_for_checkpoint_async", AsyncMock())
    monkeypatch.setattr(runtime, "make_renderer", Mock(return_value=renderer))
    monkeypatch.setattr(runtime, "EnvironmentSession", Session)
    paths, tool_configs = [], {}
    for family, tasks, cap in (("A", [0, 2], 2), ("B", [1, 3], 1)):
        path = tmp_path / f"{family}.json"
        path.write_text(json.dumps({"env_class": family, "env": {"task": tasks}, "data_source": "task"}))
        paths.append(str(path))
        tool_configs[family] = {"env_class": family, "cap": cap, "response_budget": 12}
    config = OmegaConf.create(
        {
            "run_dir": str(tmp_path),
            "data": {
                "train_files": paths,
                "train_batch_size": 2,
                "shuffle": False,
                "max_response_length": 12,
                "max_prompt_length": 100,
            },
            "algorithm": {"filter_groups": {"enable": True}},
            "actor_rollout_ref": {
                "actor": {"optim": {"lr": 1e-6}},
                "rollout": {"n": 4, "top_p": 1.0, "top_k": -1, "temperature": 1.0, "max_model_len": 112},
            },
            "trainer": {
                "default_local_dir": str(tmp_path / "ckpt"),
                "total_training_steps": 2,
                "total_epochs": 2,
                "save_freq": 1,
                "project_name": "test",
                "experiment_name": "test",
                "logger": [],
            },
            "tinker": {
                "base_model": "Qwen/Qwen3.8-27B",
                "renderer": "qwen3_8_xhigh_reasoning",
                "model_revision": "pinned",
                "rank": 32,
                "max_sessions": 3,
                "sampling_steps_ahead": 1,
                "think_end": "</think>",
            },
        }
    )
    return NS(config=config, tool_configs=tool_configs, renderer=renderer, client=client, service=service, trace=trace)


def trained_tasks(batch):
    return [datum.model_input.chunks[0].tokens[2] for datum in batch]


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_checkpoint", [None, "tinker://test/weights/previous"])
async def test_cookbook_training_preserves_pear_rollouts_and_resumes(cookbook_rig, initial_checkpoint):
    import asyncio
    from collections import Counter

    from tinker_cookbook.checkpoint_utils import get_last_checkpoint

    from pear.backends.tinker.main import train

    rig = cookbook_rig
    rig.config.tinker.load_checkpoint_path = initial_checkpoint
    await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
    if initial_checkpoint:
        rig.service.create_training_client_from_state.assert_awaited_once()
        assert rig.service.create_training_client_from_state.await_args.args[0] == initial_checkpoint
        rig.service.create_lora_training_client.assert_not_awaited()
    else:
        rig.service.create_lora_training_client.assert_awaited_once()
    assert rig.client.updates == 2 and rig.client.overlap > 0
    assert rig.trace.peak == 3 and rig.trace.family_peak == {"A": 2, "B": 1}
    assert not rig.trace.active and rig.trace.lost and rig.trace.opened[0] > 4
    assert rig.client.caps == {12, 6}
    assert all(p == {"kind": "inflight", "record_stability_info": True} for p in rig.client.publishes)
    for data in rig.client.batches:
        assert len(data) == 8  # Two usable groups of four, including the last optimizer update.
        for datum in data:
            assert any(isinstance(chunk, tinker.types.ImageChunk) for chunk in datum.model_input.chunks)
            spans = [s for s in datum.loss_fn_input_spans if isinstance(s, tinker.SampledProvenanceSpan)]
            assert len(spans) == 2 and sum(span.length for span in spans) == 6
            advantages = datum.loss_fn_inputs["advantages"].to_torch()
            assert advantages.count_nonzero() == 6
            # Each group has rewards [0, 1, 0, 1], hence sample variance 1/3.
            # The optimizer batch has 8 trajectories x 6 sampled tokens, excluding images/observations.
            assert advantages.abs().max().item() == pytest.approx(0.5 / ((1 / 3) ** 0.5 + 1e-6) / 48)
    assert all(p.beta2 == 0.999 and p.weight_decay == 0.01 and p.grad_clip_norm == 1 for p in rig.client.optimizers)
    assert ("000001", 604800) in rig.client.saves and ("final", None) in rig.client.saves
    last = get_last_checkpoint(rig.config.trainer.default_local_dir)
    assert last.batch == 2
    rig.config.trainer.total_training_steps = 3
    await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
    rig.service.create_training_client_from_state_with_optimizer.assert_awaited_once()
    assert rig.service.create_training_client_from_state_with_optimizer.await_args.args[0] == last.state_path
    assert rig.client.updates == 3 and not rig.trace.active
    assert [len(batch) for batch in rig.client.batches] == [8, 8, 8]
    # Two passes of the same finite curriculum. Task 0 is filtered both times.
    assert Counter(task for batch in rig.client.batches for task in trained_tasks(batch)) == {1: 8, 2: 8, 3: 8}


@pytest.mark.asyncio
@pytest.mark.parametrize("all_constant", [True, False], ids=["no-usable-groups", "one-group-left-over"])
async def test_filter_exhaustion_checkpoints_only_completed_updates(cookbook_rig, all_constant):
    import asyncio
    from collections import Counter

    from tinker_cookbook.checkpoint_utils import get_last_checkpoint

    from pear.backends.tinker.main import train

    rig = cookbook_rig
    rig.config.trainer.total_epochs = 1
    rig.config.trainer.total_training_steps = 3
    if all_constant:
        rig.trace.constant_tasks = {0, 1, 2, 3}
    with pytest.raises(RuntimeError, match="exhausted"):
        await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)

    # Four candidates offer either zero or three usable groups. Each update requires two groups.
    expected_updates = 0 if all_constant else 1
    assert rig.client.updates == expected_updates
    assert [len(batch) for batch in rig.client.batches] == [8] * expected_updates
    checkpoint = get_last_checkpoint(rig.config.trainer.default_local_dir)
    assert (checkpoint.name, checkpoint.batch) == ("exhausted", expected_updates)
    assert ("final", None) not in rig.client.saves
    opened = rig.trace.opened.copy()
    samples, saves = rig.client.samples, rig.client.saves.copy()
    with pytest.raises(RuntimeError, match="exhausted"):
        await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
    assert rig.service.create_training_client_from_state_with_optimizer.await_args.args[0] == checkpoint.state_path
    assert rig.client.updates == expected_updates
    assert rig.trace.opened == opened and rig.client.samples == samples and rig.client.saves == saves
    assert get_last_checkpoint(rig.config.trainer.default_local_dir) == checkpoint

    rig.config.trainer.total_epochs = 2
    fresh_epoch = Counter({task: 4 for task in (0, 1, 2, 3)})
    if all_constant:
        with pytest.raises(RuntimeError, match="exhausted"):
            await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
        assert rig.trace.opened - opened == fresh_epoch
        assert get_last_checkpoint(rig.config.trainer.default_local_dir).batch == rig.client.updates == 0
    else:
        # The first epoch left one usable group. The second adds three, enough for two full updates.
        remainder = {1, 2, 3} - set(trained_tasks(rig.client.batches[0]))
        assert len(remainder) == 1
        pending = Counter({remainder.pop(): 4})
        await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
        assert rig.trace.opened - opened == fresh_epoch + pending
        assert [len(batch) for batch in rig.client.batches] == [8, 8, 8]
        assert Counter(task for batch in rig.client.batches for task in trained_tasks(batch)) == {1: 8, 2: 8, 3: 8}
        recovered = get_last_checkpoint(rig.config.trainer.default_local_dir)
        assert recovered.name == "final" and recovered.batch == rig.client.updates == 3


@pytest.mark.asyncio
async def test_periodic_checkpoint_replays_an_earlier_inflight_candidate(cookbook_rig, monkeypatch):
    import asyncio

    from tinker_cookbook.checkpoint_utils import get_last_checkpoint

    from pear.backends.tinker import runtime
    from pear.backends.tinker.main import train

    rig = cookbook_rig
    rig.config.data.train_batch_size = 1
    rig.config.trainer.total_training_steps = 1
    rig.config.trainer.total_epochs = 1
    in_flight, release = asyncio.Event(), asyncio.Event()
    step = runtime.EnvironmentSession.step

    async def delayed_step(self, episode, action):
        task = episode.env_args["task"]
        if task == 2:
            in_flight.set()
            await release.wait()
        elif task == 1:
            await in_flight.wait()
        return await step(self, episode, action)

    monkeypatch.setattr(runtime.EnvironmentSession, "step", delayed_step)
    # Candidate order is 0 (filtered), 2 (still running), 1 (trains), 3 (untrained).
    save_state = rig.client.save_state

    def interrupt_final_save(name, ttl_seconds=None):
        if name == "final":
            raise RuntimeError("interrupted after periodic checkpoint")
        return save_state(name, ttl_seconds)

    with monkeypatch.context() as patch:
        patch.setattr(rig.client, "save_state", interrupt_final_save)
        with pytest.raises(RuntimeError, match="interrupted after periodic checkpoint"):
            await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
    assert [trained_tasks(batch) for batch in rig.client.batches] == [[1] * 4]
    assert rig.trace.opened[0] and rig.trace.opened[2] and not rig.trace.active
    checkpoint = get_last_checkpoint(rig.config.trainer.default_local_dir)
    assert (checkpoint.name, checkpoint.batch) == ("000001", 1)
    opened = rig.trace.opened.copy()
    release.set()
    rig.config.trainer.total_training_steps = 3
    await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
    assert rig.service.create_training_client_from_state_with_optimizer.await_args.args[0] == checkpoint.state_path
    assert rig.trace.opened - opened == {2: 4, 3: 4}
    assert sorted(trained_tasks(batch) for batch in rig.client.batches) == [[1] * 4, [2] * 4, [3] * 4]
    assert get_last_checkpoint(rig.config.trainer.default_local_dir).batch == rig.client.updates == 3


@pytest.mark.asyncio
async def test_cookbook_cancellation_releases_simulator_slots(cookbook_rig):
    import asyncio

    from tinker_cookbook.completers import TinkerTokenCompleter

    from pear.backends.tinker.rollout import PearRollout
    from pear.backends.tinker.runtime import PearDataset

    rig = cookbook_rig
    dataset = PearDataset(rig.config, rig.tool_configs, rig.renderer)
    rig.client.block = asyncio.Event()
    job = asyncio.create_task(
        PearRollout().execute(dataset.get_batch(0)[0], TinkerTokenCompleter(rig.client, max_tokens=12))
    )
    async with asyncio.timeout(5):
        while not rig.trace.active:
            await asyncio.sleep(0)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert not rig.trace.active
    assert dataset.slots._value == 3 and dataset.family_slots["A"]._value == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,tokens,reason",
    [
        ('```json\n{"move": 1}\n```</think>```json\n{"move": 2}\n```', 3, "env"),
        ('```json\n{"move": 1}\n```\n```json\n{"move": 2}\n```', 3, "env"),
        ('```json\n{"move": 2}\n```</think>no action', 3, "parse"),
        ('```json\n{"move": invalid}\n```', 3, "parse"),
        ("no action", 3, "parse"),
        ('```json\n{"move": 2}\n```', 12, "budget"),
    ],
)
async def test_only_the_final_answer_action_within_budget_reaches_the_simulator(cookbook_rig, answer, tokens, reason):
    from unittest.mock import AsyncMock

    from pear.backends.tinker.runtime import PearDataset

    rig = cookbook_rig
    dataset = PearDataset(rig.config, rig.tool_configs, rig.renderer)
    env = (await dataset.get_batch(0)[0].make_envs())[0]
    env.session.step = AsyncMock(return_value=(None, {"done": True, "actions": [{"move": 2}], "rewards": [1]}))
    rig.renderer.tokenizer.decode.return_value = answer
    try:
        await env.initial_observation()
        result = await env.step([4] * tokens)
        assert result.episode_done and env.end_reason.value == reason
        if reason == "env":
            env.session.step.assert_awaited_once_with(env.episode, {"move": 2})
        else:
            env.session.step.assert_not_awaited()
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_optimizer_and_advantage_overrides_reach_tinker(cookbook_rig):
    from pear.backends.tinker.main import train

    rig = cookbook_rig
    rig.config.actor_rollout_ref.actor.optim.update(
        {"lr": 2e-6, "betas": [0.8, 0.99], "eps": 1e-7, "weight_decay": 0.2, "clip_grad": 0.3}
    )
    rig.config.actor_rollout_ref.actor.loss_agg_mode = "token-sum"
    rig.config.algorithm.norm_adv_by_std_in_grpo = False
    await train(rig.config, rig.tool_configs)
    assert rig.client.optimizers
    for params in rig.client.optimizers:
        assert (params.learning_rate, params.beta1, params.beta2, params.eps) == (2e-6, 0.8, 0.99, 1e-7)
        assert (params.weight_decay, params.grad_clip_norm) == (0.2, 0.3)
    for batch in rig.client.batches:
        for datum in batch:
            assert datum.loss_fn_inputs["advantages"].to_torch().abs().max().item() == 0.5
