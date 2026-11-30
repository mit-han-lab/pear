# ruff: noqa: E402 -- skip the optional backend before importing its modules
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from omegaconf import OmegaConf

tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

import httpx

from pear.backends.tinker.state import Checkpoints, RunState


@pytest.fixture
def checkpoint_store(tmp_path, monkeypatch):
    config = OmegaConf.create(
        {
            "trainer": {"default_local_dir": str(tmp_path), "max_actor_ckpt_to_keep": 2},
            "tinker": {"objective": "stable_reinforce"},
        }
    )
    monkeypatch.setattr("pear.backends.tinker.state.signature", lambda config: "recipe")
    client = Mock(save_state=AsyncMock())
    rest = Mock(delete_checkpoint_from_tinker_path=AsyncMock())
    monkeypatch.setattr(tinker, "RestClient", Mock(return_value=rest))
    return Checkpoints(config), client, rest


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [1, 2])
async def test_checkpoint_retention_deletes_remote_saves_across_resume(checkpoint_store, keep):
    checkpoints, client, rest = checkpoint_store
    checkpoints.config.trainer.max_actor_ckpt_to_keep = keep
    paths = []

    async def delete_old(path):
        # Both the new remote save and the local resume point must exist before deleting anything.
        state, latest_path = checkpoints.load()
        assert latest_path == paths[-1] and state.step == len(paths) - 1
        assert path not in paths[-keep:]

    rest.delete_checkpoint_from_tinker_path.side_effect = delete_old
    for step in range(5):
        # Recreate the coordinator and change the remote run ID, as on resume.
        if step == 3:
            checkpoints = Checkpoints(checkpoints.config)
            assert checkpoints.load()[1] == paths[-1]
        paths.append(f"tinker://{'original' if step < 3 else 'resumed'}/weights/step_{step:08d}")
        client.save_state.return_value = SimpleNamespace(path=paths[-1])
        await checkpoints.save(client, RunState(step=step))
        expected = {f"step_{i:08d}" for i in range(max(0, step + 1 - keep), step + 1)}
        assert {p.stem for p in checkpoints.root.glob("step_*.pkl")} == expected
        assert {p.stem for p in checkpoints.root.glob("step_*.json")} == expected
    assert rest.delete_checkpoint_from_tinker_path.await_args_list == [call(path) for path in paths[:-keep]]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["remote", "local"])
async def test_failed_checkpoint_save_does_not_prune(checkpoint_store, monkeypatch, failure):
    checkpoints, client, rest = checkpoint_store
    checkpoints.config.trainer.max_actor_ckpt_to_keep = 1
    client.save_state.return_value = SimpleNamespace(path="tinker://run/weights/step_00000000")
    await checkpoints.save(client, RunState())
    before = {p.name: p.read_bytes() for p in checkpoints.root.iterdir()}
    if failure == "remote":
        client.save_state.side_effect = RuntimeError("save failed")
    else:
        monkeypatch.setattr(checkpoints, "_write_state", Mock(side_effect=RuntimeError("save failed")))
    with pytest.raises(RuntimeError, match="save failed"):
        await checkpoints.save(client, RunState(step=1))
    assert {p.name: p.read_bytes() for p in checkpoints.root.iterdir()} == before
    rest.delete_checkpoint_from_tinker_path.assert_not_awaited()
    assert checkpoints.load()[0].step == 0


@pytest.mark.asyncio
async def test_checkpoint_cleanup_retries_and_accepts_already_deleted_paths(checkpoint_store, caplog):
    checkpoints, client, rest = checkpoint_store
    checkpoints.config.trainer.max_actor_ckpt_to_keep = 1
    paths = [f"tinker://run/weights/step_{step:08d}" for step in range(3)]
    rest.delete_checkpoint_from_tinker_path.side_effect = RuntimeError("service unavailable")
    for step in range(2):
        client.save_state.return_value = SimpleNamespace(path=paths[step])
        await checkpoints.save(client, RunState(step=step))
    assert checkpoints.load()[1] == paths[1]
    assert (checkpoints.root / "step_00000000.pkl").exists()
    assert (checkpoints.root / "step_00000000.json").exists()
    assert "will retry at the next save" in caplog.text

    # A deletion can succeed remotely even if the caller loses the response.
    response = httpx.Response(404, request=httpx.Request("DELETE", "https://example.com/checkpoint"))
    rest.delete_checkpoint_from_tinker_path.side_effect = [
        tinker.NotFoundError("already deleted", response=response, body=None),
        None,
    ]
    client.save_state.return_value = SimpleNamespace(path=paths[2])
    await checkpoints.save(client, RunState(step=2))
    assert rest.delete_checkpoint_from_tinker_path.await_args_list == [call(paths[0]), call(paths[0]), call(paths[1])]
    assert {p.name for p in checkpoints.root.iterdir()} == {
        "latest.json",
        "step_00000002.pkl",
        "step_00000002.json",
    }
