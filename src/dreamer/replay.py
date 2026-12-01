"""Host replay for contiguous, recurrent state-observation sequences.

Storage is a time-major ring with one independent stream per environment.
Sequences never cross a reset, and include the real final observation. Cached
RSSM states provide context for sequences sampled partway through an episode.
"""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, Shaped, UInt8

from dreamer.wm import DreamerBatch
from dreamer.wm.rssm import RSSMCarry


@dataclass
class ReplaySample:
    batch: DreamerBatch
    initial_state: RSSMCarry
    positions: Int[np.ndarray, "B T"]
    env_indices: Int[np.ndarray, " B"]


class ReplayBuffer:
    """Capacity counts transitions across all environments, rounded down evenly."""

    def __init__(self, capacity: int, sequence_length: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.sequence_length = sequence_length
        self.rng = np.random.default_rng(seed)
        self.num_envs = 0
        self.cursor = 0
        self.size = 0
        self._valid: tuple[Int[np.ndarray, " N"], Int[np.ndarray, " N"]] | None = None
        self.time_capacity: int
        self.data: dict[str, Shaped[np.ndarray, "Capacity B ..."]]

    def __len__(self) -> int:
        return self.size * self.num_envs

    def _initialize(self, row: dict[str, Shaped[np.ndarray, "B ..."]]) -> None:
        self.num_envs = row["obs"].shape[0]
        self.time_capacity = self.capacity // self.num_envs
        self.data = {
            name: np.empty((self.time_capacity,) + value.shape, dtype=value.dtype)
            for name, value in row.items()
        }

    def add(
        self,
        *,
        obs: Float[np.ndarray, "B D"]
        | Float[np.ndarray, "B H W C"]
        | UInt8[np.ndarray, "B H W C"],
        action: Float[np.ndarray, "B A"],
        next_obs: Float[np.ndarray, "B D"]
        | Float[np.ndarray, "B H W C"]
        | UInt8[np.ndarray, "B H W C"],
        reward: Float[np.ndarray, " B"],
        terminated: Bool[np.ndarray, " B"],
        truncated: Bool[np.ndarray, " B"],
        hidden: Float[Array | np.ndarray, "B H"],
        latent: Float[Array | np.ndarray, "B Z"],
        prev_action: Float[np.ndarray, "B A"],
        prev_reward: Float[np.ndarray, " B"],
        prev_cont: Float[np.ndarray, " B"],
        is_first: Bool[np.ndarray, " B"],
    ) -> None:
        row: dict[str, Shaped[Array | np.ndarray, "B ..."]] = {
            "obs": obs,
            "action": action,
            "next_obs": next_obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "hidden": hidden,
            "latent": latent,
            "prev_action": prev_action,
            "prev_reward": prev_reward,
            "prev_cont": prev_cont,
            "is_first": is_first,
        }
        arrays = {name: np.asarray(value) for name, value in row.items()}
        if self.num_envs == 0:
            self._initialize(arrays)
        for name, value in arrays.items():
            self.data[name][self.cursor] = value
        self.cursor = (self.cursor + 1) % self.time_capacity
        self.size = min(self.size + 1, self.time_capacity)
        self._valid = None

    def _valid_starts(self) -> tuple[Int[np.ndarray, " N"], Int[np.ndarray, " N"]]:
        if self._valid is not None:
            return self._valid
        length = self.sequence_length
        if self.size < length:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        order = (self.cursor - self.size + np.arange(self.size)) % self.time_capacity
        ended = self.data["terminated"][order] | self.data["truncated"][order]
        # Also honor manual resets that did not follow an environment done signal.
        cuts = ended[:-1] | self.data["is_first"][order[1:]]
        prefix = np.concatenate((
            np.zeros((1, self.num_envs), dtype=int),
            np.cumsum(cuts, axis=0),
        ))
        valid = prefix[length - 1 :] == prefix[: self.size - length + 1]
        starts, envs = np.nonzero(valid)
        self._valid = order[starts], envs
        return self._valid

    @property
    def ready(self) -> bool:
        return bool(self._valid_starts()[0].size)

    def sample(self, batch_size: int) -> ReplaySample:
        starts, envs = self._valid_starts()
        selected = self.rng.integers(starts.size, size=batch_size)
        envs = envs[selected]
        positions = (
            starts[selected, None] + np.arange(self.sequence_length)
        ) % self.time_capacity
        first = positions[:, 0], envs
        index = positions, envs[:, None]
        data = self.data

        # Each L-transition sample has L+1 observations. Reward and continuation
        # belong to the arriving observation, and actions to the preceding step.
        batch = DreamerBatch(
            observation=jnp.asarray(
                np.concatenate(
                    (data["obs"][first][:, None], data["next_obs"][index]), axis=1
                )
            ),
            prev_action=jnp.asarray(
                np.concatenate(
                    (data["prev_action"][first][:, None], data["action"][index]), axis=1
                )
            ),
            reward=jnp.asarray(
                np.concatenate(
                    (data["prev_reward"][first][:, None], data["reward"][index]), axis=1
                )
            ),
            cont=jnp.asarray(
                np.concatenate(
                    (
                        data["prev_cont"][first][:, None],
                        (~data["terminated"][index]).astype(np.float32),
                    ),
                    axis=1,
                )
            ),
            is_first=jnp.asarray(
                np.concatenate(
                    (
                        data["is_first"][first][:, None],
                        np.zeros((batch_size, self.sequence_length), dtype=bool),
                    ),
                    axis=1,
                )
            ),
        )
        return ReplaySample(
            batch=batch,
            initial_state=(
                jnp.asarray(data["hidden"][first]),
                jnp.asarray(data["latent"][first]),
            ),
            positions=positions,
            env_indices=envs,
        )

    def refresh(
        self,
        sample: ReplaySample,
        hidden: Float[Array | np.ndarray, "B T H"],
        latent: Float[Array | np.ndarray, "B T Z"],
    ) -> None:
        """Refresh incoming memory for the subsequent transitions in a sample."""
        index = sample.positions[:, 1:], sample.env_indices[:, None]
        self.data["hidden"][index] = np.asarray(hidden)[:, :-2]
        self.data["latent"][index] = np.asarray(latent)[:, :-2]
