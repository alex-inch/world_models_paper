from collections.abc import Mapping
from contextlib import closing
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
from pathlib import Path
from pprint import pformat
from time import perf_counter
from typing import Literal

import chex
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jaxtyping import UInt8
from loguru import logger

import wandb
from dreamer import Dreamer, DreamerConfig
from dreamer.actor_critic import Actor
from dreamer.checkpoints import save_checkpoint
from dreamer_analysis.diagnostics import EvalRollouts, evaluate_rollouts
from dreamer.policy import choose_action
from dreamer.wm import DreamerBatch, DreamerWM
from wm.envs import CONTROLLER_TRAINING_ENV_SPEC
from wm.utils.obs import crop_obs, normalise_obs


@chex.dataclass(frozen=True)  # freeze so it's hashable
class TrainArgs:
    # Run config
    name: str
    cfg: DreamerConfig
    backend: Literal["mps", "cpu", "cuda"] | None = None

    # Env config
    seed: int = 20
    num_envs: int = 8
    env_id: str = "CarRacing-v3"
    registration_module: str | None = None
    max_episode_steps: int | None = None

    # Training hparams
    total_steps: int = 800_000
    replay_capacity: int = 100_000
    batch_size: int = 16
    seq_length: int = 25
    learning_starts: int = 1_000
    train_every: int = 1  # vector env steps between training calls
    updates_per_train: int = 1
    wm_lr: float = 1e-4
    actor_lr: float = 4e-5
    critic_lr: float = 1e-4
    imagination_horizon: int = 15

    # Eval, checkpointing & debugging
    log_every: int = 1_000  # intervals count total env transitions
    eval_every: int = 10_000
    checkpoint_every: int = 20_000
    num_eval_episodes: int = 64
    checkpoint_dir: str = "experiments/dreamer/checkpoints"
    debug: bool = False


def image_observation(
    observation: UInt8[np.ndarray, "H W C"],
) -> UInt8[np.ndarray, "64 64 3"]:
    # Keep images as uint8 in host replay; Dreamer normalises to [-0.5, 0.5] on-device.
    return crop_obs(observation)


def make_env(args: TrainArgs) -> gym.Env:
    if args.registration_module is not None:
        import_module(args.registration_module)

    # For CarRacing, use the alternative renderer without fonts (much faster on ARC)
    env_id = (
        CONTROLLER_TRAINING_ENV_SPEC if args.env_id == "CarRacing-v3" else args.env_id
    )
    env = gym.make(env_id, max_episode_steps=args.max_episode_steps)

    if args.cfg.observation_type == "image":
        env = gym.wrappers.TransformObservation(
            env,
            image_observation,
            gym.spaces.Box(0, 255, (64, 64, 3), dtype=np.uint8),
        )
    return env


def make_envs(args: TrainArgs) -> gym.vector.AsyncVectorEnv:
    factory = partial(make_env, args)
    return gym.vector.AsyncVectorEnv(
        [factory] * args.num_envs,
        context="spawn",
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )


def setup_logging(args: TrainArgs) -> tuple[TrainArgs, wandb.Run]:
    if args.debug:  # also disables wandb logging
        logger.warning("Running in debug mode.")
        args = replace(
            args,
            total_steps=6,
            num_envs=1,
            batch_size=1,
            seq_length=2,
            learning_starts=2,
            train_every=1,
            updates_per_train=1,
            eval_every=6,
            checkpoint_every=6,
            num_eval_episodes=1,
            max_episode_steps=6,
        )

    # WANDB setup
    run = wandb.init(
        name=args.name,
        project="dreamer-reimplementation",
        config=asdict(args),
        mode="disabled" if args.debug else "online",
    )
    run.define_metric("env_steps")
    run.define_metric("*", step_metric="env_steps")
    return args, run


def _collect_image_rollouts(
    envs: gym.vector.VectorEnv,
    world_model: DreamerWM,
    actor: Actor,
    num_eps: int,
    horizon: int,
    key: jax.Array,
) -> EvalRollouts:
    """Collect fixed-length image rollouts for diagnostic evaluation."""
    num_envs = envs.num_envs
    cfg = world_model.cfg
    dtype = cfg.dtype
    seq_len = horizon + 1

    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    reward_chunks: list[np.ndarray] = []
    cont_chunks: list[np.ndarray] = []

    for _ in range(0, num_eps, num_envs):
        reset_key, key = jax.random.split(key)
        seed = int(jax.random.randint(reset_key, (), 0, np.iinfo(np.int32).max))
        obs, _ = envs.reset(seed=seed)
        image = normalise_obs(obs) - 0.5

        rollout_obs = np.zeros((num_envs, seq_len, *image.shape[1:]), dtype=dtype)
        rollout_acts = np.zeros((num_envs, seq_len, cfg.action_dim), dtype=dtype)
        rollout_conts = np.zeros((num_envs, seq_len), dtype=dtype)
        rollout_rewards = np.zeros((num_envs, seq_len), dtype=np.float32)

        rollout_obs[:, 0] = image
        rollout_conts[:, 0] = 1
        carry = world_model.rssm.initialize_state(num_envs)
        prev_action = jnp.zeros((num_envs, cfg.action_dim), dtype=dtype)
        is_first = jnp.ones(num_envs, dtype=jnp.bool_)

        for t in range(1, seq_len):
            subkey, key = jax.random.split(key)
            carry, acts = choose_action(
                world_model,
                actor,
                carry,
                jnp.asarray(image),
                prev_action,
                is_first,
                subkey,
            )
            acts_np = np.asarray(acts, dtype=np.float32)
            obs, rewards, terminated, truncated, _ = envs.step(acts_np)
            image = normalise_obs(obs) - 0.5

            done = terminated | truncated
            rollout_obs[:, t] = image
            rollout_acts[:, t] = acts_np
            rollout_rewards[:, t] = rewards
            rollout_conts[:, t] = ~done
            prev_action = jnp.asarray(acts_np, dtype=dtype)

            if (
                done.any()
                and t < horizon
                and getattr(envs, "autoreset_mode", None)
                == gym.vector.AutoresetMode.DISABLED
            ):
                obs, _ = envs.reset(options={"reset_mask": done})
                image = normalise_obs(obs) - 0.5
                is_first = jnp.asarray(done, dtype=jnp.bool_)
            else:
                is_first = jnp.zeros(num_envs, dtype=jnp.bool_)

        obs_chunks.append(rollout_obs)
        act_chunks.append(rollout_acts)
        reward_chunks.append(rollout_rewards)
        cont_chunks.append(rollout_conts)

    return EvalRollouts(
        obs=jnp.asarray(np.concatenate(obs_chunks, axis=0)[:num_eps]),
        acts=jnp.asarray(np.concatenate(act_chunks, axis=0)[:num_eps]),
        rewards=jnp.asarray(np.concatenate(reward_chunks, axis=0)[:num_eps]),
        conts=jnp.asarray(np.concatenate(cont_chunks, axis=0)[:num_eps]),
    )


def _eval_image_rollouts(
    agent: Dreamer,
    envs: gym.vector.VectorEnv,
    args: TrainArgs,
    seed: int,
    fixed_batch: DreamerBatch | None,
) -> tuple[Mapping[str, object], DreamerBatch | None]:
    # Clone and reseed the world model so eval renders are deterministic
    world_model = nnx.clone(agent.world_model, arrays=True)
    nnx.reseed(world_model, default=seed)
    collection_key, imagination_key = jax.random.split(jax.random.key(seed))

    horizon = args.max_episode_steps or 1000
    rollouts = _collect_image_rollouts(
        envs,
        world_model,
        agent.actor,
        num_eps=args.num_eval_episodes,
        horizon=horizon,
        key=collection_key,
    )

    return evaluate_rollouts(
        rollouts,
        world_model,
        agent.actor,
        agent.critic,
        agent.target_critic,
        imagination_key,
        imagination_horizon=args.imagination_horizon,
        fixed_batch=fixed_batch,
    )


def _eval_state_rollouts(
    agent: Dreamer,
    envs: gym.vector.VectorEnv,
    args: TrainArgs,
    seed: int,
) -> dict[str, float]:
    # Use a fresh evaluator so eval memory and RNG stay separate from training
    evaluator = Dreamer.from_env(
        envs, config=agent.config, learning_starts=0, seed=seed
    )
    nnx.update(evaluator.world_model, nnx.state(agent.world_model))
    nnx.update(evaluator.actor, nnx.state(agent.actor))
    nnx.reseed(evaluator.world_model, default=seed)

    observations, _ = envs.reset(seed=seed)
    first = np.ones(envs.num_envs, dtype=bool)
    episode_returns = np.zeros(envs.num_envs)
    returns: list[float] = []

    while len(returns) < args.num_eval_episodes:
        actions = evaluator.predict(observations, is_first=first)
        observations, rewards, terminated, truncated, _ = envs.step(np.asarray(actions))
        episode_returns += rewards

        first = terminated | truncated
        if first.any():
            returns.extend(episode_returns[first].tolist())
            episode_returns[first] = 0
            observations, _ = envs.reset(options={"reset_mask": first})

    values = np.asarray(returns[: args.num_eval_episodes])
    return {
        "eval/return_mean": float(values.mean()),
        "eval/return_median": float(np.median(values)),
        "eval/return_std": float(values.std()),
    }


def eval_step(
    agent: Dreamer,
    envs: gym.vector.VectorEnv,
    args: TrainArgs,
    fixed_batch: DreamerBatch | None = None,
) -> tuple[Mapping[str, object], DreamerBatch | None]:
    logger.info("Beginning eval step")
    seed = args.seed + 500_000  # fixed seed offset for eval

    if agent.config.observation_type == "image":
        metrics, fixed_batch = _eval_image_rollouts(
            agent, envs, args, seed, fixed_batch
        )
    else:
        metrics = _eval_state_rollouts(agent, envs, args, seed)

    logger.info(
        f"Eval step completed with mean return {metrics['eval/return_mean']:.2f}"
    )
    return metrics, fixed_batch


def checkpoint(
    agent: Dreamer, args: TrainArgs, run: wandb.Run, started: float, root: Path
) -> None:
    models: dict[str, nnx.Module] = {
        "world_model": agent.world_model,
        "actor": agent.actor,
        "critic": agent.critic,
        "target_critic": agent.target_critic,
    }
    metadata = {
        "train_args": asdict(args),
        "wandb_run_id": run.id,
        "train_step": agent.gradient_steps,
        "env_steps": agent.env_steps,
        "elapsed_seconds": perf_counter() - started,
    }
    save_checkpoint(root / f"{agent.env_steps:08d}", models, agent.config, metadata)


def train(
    args: TrainArgs,
    envs: gym.vector.VectorEnv,
    eval_envs: gym.vector.VectorEnv,
    run: wandb.Run,
) -> Dreamer:
    # Initialise the agent
    agent = Dreamer.from_env(
        envs,
        config=args.cfg,
        seed=args.seed,
        replay_capacity=args.replay_capacity,
        batch_size=args.batch_size,
        sequence_length=args.seq_length,
        imagination_horizon=args.imagination_horizon,
        learning_starts=args.learning_starts,
        wm_lr=args.wm_lr,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
    )

    # Log trainable parameter counts
    parameter_counts = {
        name: sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
        for name, model in (
            ("world_model", agent.world_model),
            ("actor", agent.actor),
            ("critic", agent.critic),
        )
    }
    for name, count in parameter_counts.items():
        logger.info(f"{name}: {count:,} trainable parameters")
    run.config.update({"parameter_counts": parameter_counts})

    # Initial checkpoint & loop bookkeeping
    started = perf_counter()
    checkpoint_root = Path(args.checkpoint_dir) / run.id
    checkpoint(agent, args, run, started, checkpoint_root)
    logger.info(f"Saving model checkpoints in {checkpoint_root}")

    observations, _ = envs.reset(seed=args.seed)
    episode_returns = np.zeros(envs.num_envs)
    last_log = 0
    last_eval = 0
    last_checkpoint = 0
    fixed_eval_batch = None
    pending_metrics: list[dict[str, float | int]] = []
    vector_step = 0

    def flush_train_metrics() -> None:
        if not pending_metrics:
            return
        latest = pending_metrics[-1]
        counters = {"updates", "replay_size", "env_steps", "gradient_steps"}
        averaged: dict[str, float | int] = {
            name: float(np.mean([m[name] for m in pending_metrics]))
            for name in latest
            if name not in counters
        }
        averaged.update(
            updates=int(sum(m["updates"] for m in pending_metrics)),
            replay_size=latest["replay_size"],
            env_steps=latest["env_steps"],
            gradient_steps=latest["gradient_steps"],
        )
        run.log(averaged)
        pending_metrics.clear()

    # Main training loop
    while agent.env_steps < args.total_steps:
        # Environment interaction
        actions = agent.predict(observations)
        next_observations, rewards, terminated, truncated, _ = envs.step(
            np.asarray(actions)
        )
        agent.observe(
            observations, actions, next_observations, rewards, terminated, truncated
        )
        observations = next_observations
        episode_returns += rewards

        # Log finished episodes and reset only the done environments
        done = terminated | truncated
        if done.any():
            run.log({
                "train/episode_return_mean": float(episode_returns[done].mean()),
                "train/episode_return_median": float(np.median(episode_returns[done])),
                "env_steps": agent.env_steps,
            })
            episode_returns[done] = 0
            observations, _ = envs.reset(options={"reset_mask": done})

        # Model & behaviour learning
        vector_step += 1
        should_train = vector_step % args.train_every == 0
        should_log = agent.env_steps - last_log >= args.log_every
        should_checkpoint = agent.env_steps - last_checkpoint >= args.checkpoint_every
        should_eval = agent.env_steps - last_eval >= args.eval_every

        if should_train:
            train_metrics = agent.train(num_updates=args.updates_per_train)
            if train_metrics["updates"] > 0:
                pending_metrics.append(train_metrics)

        if should_log:
            flush_train_metrics()
            last_log = agent.env_steps

        # Periodic checkpointing & evaluation
        if should_checkpoint:
            checkpoint(agent, args, run, started, checkpoint_root)
            last_checkpoint = agent.env_steps

        if should_eval:
            metrics, fixed_eval_batch = eval_step(
                agent, eval_envs, args, fixed_eval_batch
            )
            run.log({**metrics, "env_steps": agent.env_steps})
            last_eval = agent.env_steps

    # Final logging, checkpoint & evaluation
    flush_train_metrics()
    if last_checkpoint != agent.env_steps:
        checkpoint(agent, args, run, started, checkpoint_root)

    if last_eval != agent.env_steps:
        metrics, _ = eval_step(agent, eval_envs, args, fixed_eval_batch)
        run.log({**metrics, "env_steps": agent.env_steps})

    return agent


def main(args: TrainArgs) -> None:
    if args.backend is not None:
        jax.config.update("jax_platforms", args.backend)
    logger.info(f"Using JAX devices: {jax.devices()}")

    args, run = setup_logging(args)
    args_pprint = pformat(asdict(args), sort_dicts=False)
    logger.info(f"Beginning training run with args:\n{args_pprint}")

    if args.env_id == "CarRacing-v3":
        logger.info(
            "Using optimised CarRacing renderer for training and in-run evaluation"
        )

    # Run everything in context managers so they'll close up nicely
    # if the run crashes.
    with (
        run,
        closing(make_envs(args)) as envs,
        closing(make_envs(args)) as eval_envs,
    ):
        train(args, envs, eval_envs, run)


if __name__ == "__main__":
    import tyro

    main(tyro.cli(TrainArgs))
