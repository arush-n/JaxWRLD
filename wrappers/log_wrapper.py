import functools
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import struct

from JaxECON.state import EnvParams, EnvState, FLOAT_DTYPE


@struct.dataclass
class LogWrapperState:
    env_state: EnvState
    episode_return: jnp.ndarray
    episode_length: jnp.ndarray
    returned_episode_return: jnp.ndarray
    returned_episode_length: jnp.ndarray


class LogWrapper:
    """Tracks episode return/length and emits terminal metrics in info."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name: str):
        return getattr(self._env, name)

    def _reward_vec(self, reward_dict: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        return jnp.stack([reward_dict[a] for a in self._env.agents], axis=0)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: jax.Array,
        params: Optional[EnvParams] = None,
    ) -> Tuple[Dict[str, jnp.ndarray], LogWrapperState]:
        obs, env_state = self._env.reset(key, params)
        zeros_f = jnp.zeros((self._env.num_agents,), dtype=FLOAT_DTYPE)
        zeros_i = jnp.zeros((self._env.num_agents,), dtype=jnp.int32)
        state = LogWrapperState(
            env_state=env_state,
            episode_return=zeros_f,
            episode_length=zeros_i,
            returned_episode_return=zeros_f,
            returned_episode_length=zeros_i,
        )
        return obs, state

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: jax.Array,
        state: LogWrapperState,
        actions: Dict[str, jnp.ndarray],
        params: Optional[EnvParams] = None,
    ):
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, actions, params)

        ep_done = done["__all__"]
        reward_vec = self._reward_vec(reward)

        new_episode_return = state.episode_return + reward_vec
        new_episode_length = state.episode_length + 1

        next_episode_return = jnp.where(ep_done, 0.0, new_episode_return)
        next_episode_length = jnp.where(ep_done, 0, new_episode_length)

        returned_episode_return = jnp.where(
            ep_done,
            new_episode_return,
            state.returned_episode_return,
        )
        returned_episode_length = jnp.where(
            ep_done,
            new_episode_length,
            state.returned_episode_length,
        )

        next_state = LogWrapperState(
            env_state=env_state,
            episode_return=next_episode_return,
            episode_length=next_episode_length,
            returned_episode_return=returned_episode_return,
            returned_episode_length=returned_episode_length,
        )

        info_out = dict(info)
        info_out["episode_return"] = next_episode_return
        info_out["episode_length"] = next_episode_length
        info_out["returned_episode_return"] = returned_episode_return
        info_out["returned_episode_length"] = returned_episode_length
        info_out["returned_episode"] = jnp.full((self._env.num_agents,), ep_done)

        return obs, next_state, reward, done, info_out
