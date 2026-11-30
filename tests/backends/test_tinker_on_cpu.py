# ruff: noqa: E402 -- skip the optional backend before importing its modules
import pytest
import torch
from omegaconf import OmegaConf

tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")


@pytest.mark.parametrize("checkpoint_index", ["latest.json", "checkpoints.jsonl"])
def test_export_merges_qwen_projections_and_pins_portable_adapter_metadata(tmp_path, monkeypatch, checkpoint_index):
    import json
    from unittest.mock import Mock

    import huggingface_hub
    from safetensors.torch import load_file, save_file
    from tinker_cookbook import weights

    from pear.utils.model_merger import export_tinker

    base, adapter, run = (tmp_path / name for name in ("base", "adapter", "run"))
    for path in (base, adapter, run / "ckpt"):
        path.mkdir(parents=True)
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (base / "processor_config.json").write_text('{"image_processor_type": "Qwen2VLImageProcessor"}')
    target = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    norm = "model.language_model.layers.0.linear_attn.A_log"
    save_file({target: torch.zeros(8, 4, dtype=torch.bfloat16), norm: torch.ones(1)}, base / "model.safetensors")
    matrices = {}
    for name, rows, value in (("q", 2, 1), ("k", 2, 2), ("v", 4, 3)):
        prefix = f"base_model.model.model.layers.0.linear_attn.in_proj_{name}"
        matrices[f"{prefix}.lora_A.weight"] = torch.full((2, 4), float(value))
        matrices[f"{prefix}.lora_B.weight"] = torch.full((rows, 2), float(value))
    save_file(matrices, adapter / "adapter_model.safetensors")
    (adapter / "adapter_config.json").write_text('{"r": 2, "lora_alpha": 4}')
    metadata = (
        {"model_path": "tinker://run/weights/step_1"}
        if checkpoint_index == "latest.json"
        else {
            "name": "final",
            "batch": 1,
            "state_path": "tinker://run/weights/step_1",
        }
    )
    (run / "ckpt" / checkpoint_index).write_text(json.dumps(metadata) + "\n")
    config = run / "training.yaml"
    OmegaConf.save({"tinker": {"base_model": "Qwen/Qwen3.8-27B:peft:262144", "model_revision": "pinned"}}, config)
    rest = Mock()
    rest.get_weights_info_by_tinker_path.return_value.result.return_value = tinker.types.WeightsInfoResponse(
        base_model="Qwen/Qwen3.8-27B", is_lora=True, lora_rank=2
    )
    monkeypatch.setattr(tinker, "RestClient", Mock(return_value=rest))
    monkeypatch.setattr(weights, "download", Mock(return_value=str(adapter)))
    snapshot = Mock(return_value=str(base))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)

    export_tinker(str(run), tmp_path / "merged")
    merged = load_file(next((tmp_path / "merged").glob("*.safetensors")))
    expected = torch.tensor([4, 4, 16, 16, 36, 36, 36, 36], dtype=torch.bfloat16)[:, None].expand(8, 4)
    torch.testing.assert_close(merged[target], expected)
    torch.testing.assert_close(merged[norm], torch.ones(1))
    assert (tmp_path / "merged/processor_config.json").read_bytes() == (base / "processor_config.json").read_bytes()

    export_tinker("tinker://run/external_weights/step_1", tmp_path / "peft", config, "adapter")
    metadata = json.loads((tmp_path / "peft/adapter_config.json").read_text())
    assert metadata["base_model_name_or_path"] == "Qwen/Qwen3.8-27B" and metadata["revision"] == "pinned"
    converted = load_file(tmp_path / "peft/adapter_model.safetensors")
    deltas = []
    for name in ("q", "k", "v"):
        prefix = f"base_model.model.model.language_model.layers.0.linear_attn.in_proj_{name}"
        a, b = converted[f"{prefix}.lora_A.weight"], converted[f"{prefix}.lora_B.weight"]
        deltas.append(b @ a * (metadata["lora_alpha"] / metadata["r"]))
    torch.testing.assert_close(torch.cat(deltas).to(torch.bfloat16), expected)
    assert snapshot.call_args.kwargs == {"repo_id": "Qwen/Qwen3.8-27B", "revision": "pinned"}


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

    trace = NS(active={}, peak=0, family_peak=Counter(), opened=Counter(), lost=False)
    renderer = Mock()
    renderer.tokenizer.encode.return_value = [42]
    renderer.tokenizer.decode.return_value = '```json\n{"move": 1}\n```'
    image = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(image, format="PNG")
    renderer.build_generation_prompt.return_value = tinker.ModelInput(
        chunks=[
            tinker.EncodedTextChunk(tokens=[1, 2, 3]),
            tinker.types.ImageChunk(data=image.getvalue(), format="png", expected_tokens=4),
        ]
    )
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
            return [{"type": "text", "text": "observe"}], {"done": False}

        def system_prompt(self, result):
            return "Move the robot."

        async def step(self, episode, action):
            if episode.env_args["task"] == 0 and not trace.lost:
                trace.lost = True
                raise EpisodeLost("restart this episode")
            await asyncio.sleep(0.003)
            done = episode.num_chunks == 1
            reward = int(done and episode.env_args["task"] != 0 and self.members[episode.uid] % 2)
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
                "val_files": paths,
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
                "validation_data_dir": str(tmp_path / "eval"),
                "eval_step": 2,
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


@pytest.mark.asyncio
async def test_cookbook_training_preserves_pear_rollouts_and_resumes(cookbook_rig):
    import asyncio

    from tinker_cookbook.checkpoint_utils import get_last_checkpoint

    from pear.backends.tinker.config import checkpoint_reference
    from pear.backends.tinker.train import train

    rig = cookbook_rig
    await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
    assert rig.client.updates == 2 and rig.client.overlap > 0
    assert rig.trace.peak == 3 and rig.trace.family_peak == {"A": 2, "B": 1}
    assert not rig.trace.active and rig.trace.lost and rig.trace.opened[0] > 4
    assert rig.client.caps == {12, 6}
    assert all(p == {"kind": "inflight", "record_stability_info": True} for p in rig.client.publishes)
    for data in rig.client.batches:
        for datum in data:
            assert any(isinstance(chunk, tinker.types.ImageChunk) for chunk in datum.model_input.chunks)
            spans = [s for s in datum.loss_fn_input_spans if isinstance(s, tinker.SampledProvenanceSpan)]
            assert len(spans) == 2 and sum(span.length for span in spans) == 6
            advantages = datum.loss_fn_inputs["advantages"].to_torch()
            assert advantages.count_nonzero() == 6
            assert advantages.abs().max().item() == 0.5  # Cookbook's centered rewards.
    assert all(p.beta2 == 0.95 and p.weight_decay == 0 and p.grad_clip_norm == 0 for p in rig.client.optimizers)
    assert ("000001", 604800) in rig.client.saves and ("final", None) in rig.client.saves
    last = get_last_checkpoint(rig.config.trainer.default_local_dir)
    assert last.batch == 2
    for path in (
        rig.config.run_dir,
        rig.config.trainer.default_local_dir,
        rig.config.trainer.default_local_dir + "/checkpoints.jsonl",
    ):
        assert checkpoint_reference(path)[0] == last.state_path
    rig.config.trainer.total_training_steps = 3
    await asyncio.wait_for(train(rig.config, rig.tool_configs), timeout=15)
    rig.service.create_training_client_from_state_with_optimizer.assert_awaited_once()
    assert rig.service.create_training_client_from_state_with_optimizer.await_args.args[0] == last.state_path
    assert rig.client.updates == 3 and not rig.trace.active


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
async def test_evaluation_uses_snapshot_and_preserves_episode_records(cookbook_rig, tmp_path):
    import json

    from pear.backends.tinker.runtime import PearDataset
    from pear.backends.tinker.train import evaluate

    rig = cookbook_rig
    dataset = PearDataset(rig.config, rig.tool_configs, rig.renderer, evaluation=True)
    await evaluate(rig.config, dataset, rig.service, "tinker://test/weights/final")
    rig.service.create_training_client_from_state.assert_awaited_once()
    assert rig.client.publishes == [{"kind": "snapshot"}]
    records = [json.loads(line) for line in (tmp_path / "eval/eval_2.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "eval/eval_2_summary.json").read_text())
    assert len(records) == summary["episodes"] == 16
    assert summary["score"] == 6 / 16
    assert all(r["num_turns"] == 2 and r["extra_fields"]["end_reason"] == "env" for r in records)
    assert all(r["score"] == float(r["extra_fields"]["episode"]["success"]) for r in records)
    assert not rig.trace.active and rig.trace.peak <= 3
