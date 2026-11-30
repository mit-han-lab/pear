# ruff: noqa: E402 -- skip the optional backend before importing its modules
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

from pear.agent_loop.episode import EndReason, Episode
from pear.agent_loop.tasks import EpisodeTask
from pear.backends.tinker.loss import PearLoss, group_advantages, sparse_targets, training_batches
from pear.backends.tinker.rollout import Trajectory, Turn
from pear.backends.tinker.state import Checkpoints, Group, RunState


def test_group_advantages_use_sample_standard_deviation():
    expected = (torch.tensor([0.0, 1.0, 1.0]) - 2 / 3) / (torch.tensor([0.0, 1.0, 1.0]).std() + 1e-6)
    torch.testing.assert_close(torch.tensor(group_advantages([0, 1, 1])), expected)
    assert group_advantages([1, 1]) == [0.0, 0.0]


def test_score_centering_matches_the_patched_verl_reference():
    from collections.abc import Callable
    from pathlib import Path

    # Evaluate the actual function shipped in the patch, without importing the GPU training stack.
    patch = next((Path(__file__).resolve().parents[2] / "3rdparty/verl/patches").glob("0011-*.patch"))
    text = "\n".join(
        line[1:] for line in patch.read_text().splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    source = text[text.index("def score_centering_correction(") : text.index("def score_centering_logits_processor(")]
    namespace = {"torch": torch, "Callable": Callable}
    exec(source, namespace)
    torch.manual_seed(2)
    logits = torch.randn(4, 7, requires_grad=True)
    old = torch.randn(4, 7).log_softmax(-1)
    heads = old.topk(3, dim=-1)
    ids = torch.cat([torch.tensor([[0], [1], [2], [3]]), heads.indices], dim=-1)
    logp = logits.log_softmax(-1).gather(1, ids)
    mask, advantages = torch.tensor([1.0, 0.0, 1.0, 1.0]), torch.tensor([1.0, 0.0, -1.0, 0.5])
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1] * 4),
        loss_fn_inputs={
            "target_tokens": ids,
            "mask": mask,
            "head_logprobs": heads.values,
            "advantages": advantages,
        },
    )
    loss, _ = PearLoss(3)([datum], [logp])
    correction, _, _ = namespace["score_centering_correction"](logp[:, 1:], heads.values, torch.ones_like)
    reference = ((-advantages * logp[:, 0] + advantages * correction) * mask).sum() / 3
    torch.testing.assert_close(loss, reference)
    gradient = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    expected = torch.autograd.grad(reference, logits)[0]
    torch.testing.assert_close(gradient, expected)
    assert not gradient[1].any()


@pytest.mark.asyncio
async def test_split_training_heads_preserve_loss_and_gradients():
    torch.manual_seed(4)
    logits = torch.randn(64, 80, requires_grad=True)
    old = torch.randn(64, 80).log_softmax(-1).topk(32, dim=-1)
    ids = torch.cat([torch.randint(80, (64, 1)), old.indices], dim=-1)
    mask = torch.arange(64) % 4 != 0
    ids[~mask] = -1
    datum = tinker.Datum(
        tinker.ModelInput.from_ints([1] * 64),
        {
            **sparse_targets(ids.numpy()),
            "mask": mask.float(),
            "advantages": mask.float() * -0.7,
            "head_logprobs": old.values,
        },
    )
    objective = PearLoss(int(mask.sum()))
    reference, _ = objective([datum], [logits.log_softmax(-1).gather(1, ids.clamp_min(0))])
    expected = torch.autograd.grad(reference, logits)[0]

    class Client:
        async def forward_backward_custom(self, pieces, callback):
            assert [d.loss_fn_inputs["target_tokens"].shape[1] for d in pieces] == [20, 13]
            assert all(d.model_input == datum.model_input for d in pieces)
            targets = [d.loss_fn_inputs["target_tokens"].to_torch(pad_value=-1) for d in pieces]
            torch.testing.assert_close(torch.cat(targets, dim=-1), ids)
            logp = logits.log_softmax(-1)
            values = [logp.gather(1, target.clamp_min(0)) for target in targets]
            loss, _ = callback(pieces, values)
            loss.backward()
            return loss.detach()

    actual = await objective.forward_backward(Client(), [datum])
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(logits.grad, expected)
    assert not logits.grad[~mask].any()


@pytest.mark.parametrize("objective", ["pear", "stable_reinforce"])
def test_multiturn_targets_and_microbatches_share_normalization(objective):
    task = EpisodeTask("test.Env", {}, "test", 0)
    prompt = tinker.ModelInput.from_ints([1, 2, 3])
    tokens = [4, 5] * 32
    heads = np.tile(np.array([4, 5], dtype=np.int32), (len(tokens), 1))
    old_logp = np.log(np.full(heads.shape, 0.2, dtype=np.float32))
    first = Turn(prompt, tokens, [-1.0] * len(tokens), heads, old_logp, "answer", sequence_id="first")
    # The injected observation is part of the context, with no training targets of its own.
    next_prompt = prompt.append(tinker.EncodedTextChunk(tokens=tokens + [6, 7, 8]))
    second = Turn(next_prompt, [4], [-1.0], heads[:1], old_logp[:1], "answer", sequence_id="second")
    trajectories = [
        Trajectory(Episode({}, success=success), task, EndReason.ENV, [first, second]) for success in (False, True)
    ]
    config = OmegaConf.create(
        {
            "algorithm": {"norm_adv_by_std_in_grpo": True},
            "actor_rollout_ref": {"rollout": {"topk_log_probs": 2}},
            "tinker": {"objective": objective, "train_request_tokens": 1000},
        }
    )
    group = Group("group", 0, 0, trajectories)
    normalizer, batches = training_batches([group], config)
    [data] = list(batches)
    config.tinker.train_request_tokens = data[0].model_input.length
    _, split = training_batches([group], config)
    split = list(split)
    assert [len(batch) for batch in split] == [1, 1]
    assert normalizer == 2 * (len(tokens) + 1)
    if objective == "stable_reinforce":
        for datum, [microbatch], advantage in zip(data, split, group_advantages([0, 1]), strict=True):
            assert set(datum.loss_fn_inputs) == {"target_tokens", "logprobs", "advantages"}
            weights = datum.loss_fn_inputs["advantages"].to_torch()
            expected = torch.zeros_like(weights)
            expected[2:66] = expected[69] = advantage / normalizer
            torch.testing.assert_close(weights, expected)
            torch.testing.assert_close(weights, microbatch.loss_fn_inputs["advantages"].to_torch())
            sampled = [s for s in datum.loss_fn_input_spans if isinstance(s, tinker.SampledProvenanceSpan)]
            assert [(s.sequence_id, s.offset, s.length) for s in sampled] == [("first", 0, 64), ("second", 0, 1)]
        return
    for datum in data:
        assert datum.loss_fn_inputs["target_tokens"].sparse_crow_indices is not None
        mask = datum.loss_fn_inputs["mask"].to_torch()
        assert mask.sum() == len(tokens) + 1
        assert not mask[:2].any() and not mask[66:69].any()
    logits = torch.randn(2, data[0].model_input.length, 10, requires_grad=True)
    values = [
        logit.log_softmax(-1).gather(1, datum.loss_fn_inputs["target_tokens"].to_torch(pad_value=-1).clamp_min(0))
        for logit, datum in zip(logits, data)
    ]
    loss, _ = PearLoss(normalizer)(data, values)
    split_loss = sum(PearLoss(normalizer)([d], [v])[0] for d, v in zip(data, values))
    torch.testing.assert_close(loss, split_loss)
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits, retain_graph=True)[0], torch.autograd.grad(split_loss, logits)[0]
    )


def test_native_checkpoints_keep_tasks_without_serializing_session_bound_trajectories(tmp_path):
    import json
    import pickle

    # This real trajectory deliberately holds an unpickleable image payload: native checkpoints must
    # discard the entire payload before serialization, while leaving the live rollout available to train.
    turn = Turn(tinker.ModelInput.from_ints([1]), [2], [-1.0], np.empty((1, 0)), np.empty((1, 0)), "answer")
    trajectory = Trajectory(
        Episode({"image": lambda: None}), EpisodeTask("test.Env", {}, "test", 0), EndReason.ENV, [turn]
    )
    group = Group("group", 2, 3, [trajectory, None])
    state = RunState(step=4, cursor=5)
    config = OmegaConf.create(
        {"trainer": {"default_local_dir": str(tmp_path)}, "tinker": {"objective": "stable_reinforce"}}
    )
    (tmp_path / "latest.json").write_text(json.dumps({"version": 1, "step": 4}))
    Checkpoints(config).save_pending(state, [group])
    with (tmp_path / "step_00000004.pkl").open("rb") as file:
        saved = pickle.load(file)
    assert saved.groups == [Group("group", 2, 3, [None, None])]
    assert saved.cursor == state.cursor and saved.seed == state.seed
    assert saved.counters["pending_episodes"] == saved.counters["pending_generated_tokens"] == 1
    assert group.trajectories[0] is trajectory and "pending_episodes" not in state.counters
