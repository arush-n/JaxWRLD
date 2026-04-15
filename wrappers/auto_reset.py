import functools
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from JaxECON.state import EnvParams, EnvState


class AutoResetWrapper:
    """
    Auto-resets terminal episodes in a jit/vmap-safe way.

    On termination, returns:
      - `info["terminal_obs"]`: observation at terminal transition
      - `obs`, `state`: replaced with fresh reset values
    """

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name: str):
        return getattr(self._env, name)

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self,
        key: jax.Array,
        params: Optional[EnvParams] = None,
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState]:
        return self._env.reset(key, params)

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: jax.Array,
        state: EnvState,
        actions: Dict[str, jnp.ndarray],
        params: Optional[EnvParams] = None,
    ):
        key_step, key_reset = jax.random.split(key)

        obs, next_state, rewards, dones, _info = self._env.step(key_step, state, actions, params)
        reset_obs, reset_state = self._env.reset(key_reset, params)

        done_all = dones["__all__"]
        final_state = jax.tree_util.tree_map(
            lambda nxt, rst: jnp.where(done_all, rst, nxt),
            next_state,
            reset_state,
        )
        final_obs = jax.tree_util.tree_map(
            lambda nxt, rst: jnp.where(done_all, rst, nxt),
            obs,
            reset_obs,
        )

        info = {"terminal_obs": obs}
        return final_obs, final_state, rewards, dones, info
