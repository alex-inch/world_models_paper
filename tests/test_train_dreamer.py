import importlib.util
from contextlib import closing
from functools import partial
from pathlib import Path

import gymnasium as gym
import jax
import numpy as np
from flax import nnx

import wandb
from dreamer import Dreamer, DreamerConfig
from dreamer.checkpoints import load_checkpoint

script = Path(__file__).resolve().parents[1] / "scripts/train_dreamer.py"
spec = importlib.util.spec_from_file_location("train_dreamer", script)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_single_env_step_then_train_keeps_state_through_evaluation(
    tmp_path: Path,
) -> None:
    args = runner.TrainArgs(
        name="test",
        env_id="Pendulum-v1",
        num_envs=1,
        cfg=DreamerConfig(
            observation_type="state",
            wm_hidden_dim=8,
            num_latent_dists=2,
            num_latent_classes=3,
            agent_hidden_dim=8,
            state_hidden_dim=8,
            state_embed_dim=8,
            reward_encoding_bins=7,
        ),
        total_steps=4,
        max_episode_steps=3,
        learning_starts=0,
        seq_length=2,
        batch_size=1,
        imagination_horizon=2,
        replay_capacity=16,
        eval_every=2,
        checkpoint_every=2,
        num_eval_episodes=1,
        checkpoint_dir=str(tmp_path),
    )
    factory = partial(runner.make_env, args)
    with (
        closing(
            gym.vector.SyncVectorEnv(
                [factory],
                autoreset_mode=gym.vector.AutoresetMode.DISABLED,
            )
        ) as envs,
        closing(
            gym.vector.SyncVectorEnv(
                [factory],
                autoreset_mode=gym.vector.AutoresetMode.DISABLED,
            )
        ) as eval_envs,
        wandb.init(mode="disabled") as run,
    ):
        agent: Dreamer = runner.train(args, envs, eval_envs, run)
        checkpoint_root = tmp_path / run.id
    assert agent.env_steps == len(agent.replay) == 4
    assert agent.gradient_steps == int(agent._return_scale_state.step) == 3
    np.testing.assert_array_equal(
        agent.replay.data["is_first"][:4, 0], [True, False, False, True]
    )
    assert sorted(path.name for path in checkpoint_root.iterdir()) == [
        "00000000",
        "00000002",
        "00000004",
    ]
    models, metadata = load_checkpoint(checkpoint_root / "00000004")
    assert metadata["env_steps"] == 4
    assert metadata["train_step"] == 3
    assert metadata["model_config"]["observation_type"] == "state"
    for original, restored in zip(
        jax.tree.leaves(nnx.state(agent.actor, nnx.Param)),
        jax.tree.leaves(nnx.state(models["actor"], nnx.Param)),
        strict=True,
    ):
        np.testing.assert_array_equal(original, restored)
