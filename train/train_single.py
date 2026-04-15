import argparse
from dataclasses import dataclass
import os
import platform
from pathlib import Path
import sys
from typing import Dict, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))


def _enable_jax_compilation_cache() -> None:
    """Persist XLA compilations across training runs to reduce startup latency."""
    cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not cache_dir:
        system = platform.system().lower() or "unknown"
        machine = platform.machine().lower() or "unknown"
        cache_dir = str(_REPO_ROOT / ".jax_cache" / f"{system}-{machine}")
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache_dir

    try:
        from jax.experimental.compilation_cache import compilation_cache

        compilation_cache.set_cache_dir(cache_dir)
    except Exception:
        # Keep training functional even when cache API is unavailable.
        pass


_enable_jax_compilation_cache()

from JaxECON import JaxECON
from JaxECON.state import EnvParams, FLOAT_DTYPE
from wrappers import AutoResetWrapper, LogWrapper


@dataclass
class TrainConfig:
    seed: int = 0
    num_envs: int = 32
    rollout_len: int = 64
    total_updates: int = 50
    lr: float = 3e-4
    gamma: float = 0.99
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    hidden_dim: int = 128
    max_steps: int = 500
    eval_episodes: int = 8
    curriculum_preset: str = "full-world"
    intel_ablation_mode: int = 0


class ActorCriticMLP(nn.Module):
    action_dims: Tuple[int, int, int, int, int]
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, obs: jnp.ndarray):
        h = nn.tanh(nn.Dense(self.hidden_dim)(obs))
        h = nn.tanh(nn.Dense(self.hidden_dim)(h))
        logits = tuple(nn.Dense(dim)(h) for dim in self.action_dims)
        value = nn.Dense(1)(h).squeeze(-1)
        return logits, value


def _apply_action_mask(logits: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    safe_mask = jnp.where(
        jnp.any(mask, axis=-1, keepdims=True),
        mask,
        jnp.ones_like(mask),
    )
    return logits + (1.0 - safe_mask.astype(logits.dtype)) * -1e9


def _sample_masked_head(logits: jnp.ndarray, mask: jnp.ndarray, key: jax.Array):
    masked_logits = _apply_action_mask(logits, mask)
    actions = jax.random.categorical(key, masked_logits, axis=-1).astype(jnp.int32)
    logp_all = jax.nn.log_softmax(masked_logits, axis=-1)
    idx = jnp.arange(actions.shape[0], dtype=jnp.int32)
    logp = logp_all[idx, actions]
    entropy = -jnp.sum(jnp.exp(logp_all) * logp_all, axis=-1)
    return actions, logp, entropy


def _argmax_masked_head(logits: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    masked_logits = _apply_action_mask(logits, mask)
    return jnp.argmax(masked_logits, axis=-1).astype(jnp.int32)


def _compute_logp_and_entropy(
    logits_tuple,
    actions: jnp.ndarray,
    masks: Dict[str, jnp.ndarray],
):
    head_names = ("focus", "x", "y", "diplo_target", "diplo_action")
    logp_sum = jnp.zeros((actions.shape[0],), dtype=FLOAT_DTYPE)
    entropy_sum = jnp.zeros((actions.shape[0],), dtype=FLOAT_DTYPE)

    for i, name in enumerate(head_names):
        masked_logits = _apply_action_mask(logits_tuple[i], masks[name])
        logp_all = jax.nn.log_softmax(masked_logits, axis=-1)
        idx = jnp.arange(actions.shape[0], dtype=jnp.int32)
        head_actions = actions[:, i]
        head_logp = logp_all[idx, head_actions]
        head_entropy = -jnp.sum(jnp.exp(logp_all) * logp_all, axis=-1)
        logp_sum = logp_sum + head_logp
        entropy_sum = entropy_sum + head_entropy

    return logp_sum, entropy_sum


def _extract_agent0_masks(mask_batch: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    return {
        "focus": mask_batch["focus"][:, 0, :],
        "x": mask_batch["x"][:, 0, :],
        "y": mask_batch["y"][:, 0, :],
        "diplo_target": mask_batch["diplo_target"][:, 0, :],
        "diplo_action": mask_batch["diplo_action"][:, 0, :],
    }


def _batch_reset(env, key: jax.Array, params: EnvParams, num_envs: int):
    keys = jax.random.split(key, num_envs)
    return jax.vmap(lambda k: env.reset(k, params))(keys)


def _batch_step(env, keys, states, actions, params: EnvParams):
    return jax.vmap(lambda k, s, a: env.step(k, s, a, params))(keys, states, actions)


def _evaluate_policy(
    model: ActorCriticMLP,
    params_model,
    env: JaxECON,
    env_params: EnvParams,
    seed: int,
    episodes: int,
    random_policy: bool,
):
    key = jax.random.PRNGKey(seed)
    returns = []
    tiles = []
    survived = []

    for _ in range(episodes):
        key, key_reset = jax.random.split(key)
        obs, state = env.reset(key_reset, env_params)
        ep_return = 0.0

        done = False
        while not done:
            key, key_act, key_step = jax.random.split(key, 3)
            obs0 = obs["agent_0"][None, :]
            logits, _value = model.apply(params_model, obs0)
            head_masks = env.get_action_head_masks_array(state, env_params)
            masks0 = {
                "focus": head_masks["focus"][0:1, :],
                "x": head_masks["x"][0:1, :],
                "y": head_masks["y"][0:1, :],
                "diplo_target": head_masks["diplo_target"][0:1, :],
                "diplo_action": head_masks["diplo_action"][0:1, :],
            }

            if random_policy:
                k1, k2, k3, k4, k5 = jax.random.split(key_act, 5)
                a_focus, _, _ = _sample_masked_head(logits[0], masks0["focus"], k1)
                a_x, _, _ = _sample_masked_head(logits[1], masks0["x"], k2)
                a_y, _, _ = _sample_masked_head(logits[2], masks0["y"], k3)
                a_tgt, _, _ = _sample_masked_head(logits[3], masks0["diplo_target"], k4)
                a_dip, _, _ = _sample_masked_head(logits[4], masks0["diplo_action"], k5)
            else:
                a_focus = _argmax_masked_head(logits[0], masks0["focus"])
                a_x = _argmax_masked_head(logits[1], masks0["x"])
                a_y = _argmax_masked_head(logits[2], masks0["y"])
                a_tgt = _argmax_masked_head(logits[3], masks0["diplo_target"])
                a_dip = _argmax_masked_head(logits[4], masks0["diplo_action"])

            action = jnp.stack([a_focus, a_x, a_y, a_tgt, a_dip], axis=-1)[0]
            obs, state, rewards, dones, _ = env.step(
                key_step,
                state,
                {"agent_0": action},
                env_params,
            )

            ep_return += float(rewards["agent_0"])
            done = bool(dones["__all__"])

        owned_tiles = float(jnp.sum(state.map_control == jnp.int8(0)))
        alive = float(state.agents.inventory[0, 0] > 0.0)

        returns.append(ep_return)
        tiles.append(owned_tiles)
        survived.append(alive)

    return {
        "mean_return": float(jnp.mean(jnp.array(returns))),
        "mean_tiles": float(jnp.mean(jnp.array(tiles))),
        "survival_rate": float(jnp.mean(jnp.array(survived))),
    }


def run_training(config: TrainConfig):
    base_env = JaxECON(num_agents=1, map_width=16, map_height=16)
    train_env = LogWrapper(AutoResetWrapper(base_env))

    env_params = base_env.params_for_preset(config.curriculum_preset).replace(
        max_steps=config.max_steps,
        intel_ablation_mode=float(config.intel_ablation_mode),
    )

    action_dims = (
        int(base_env.action_space("agent_0").num_categories[0]),
        int(base_env.action_space("agent_0").num_categories[1]),
        int(base_env.action_space("agent_0").num_categories[2]),
        int(base_env.action_space("agent_0").num_categories[3]),
        int(base_env.action_space("agent_0").num_categories[4]),
    )

    model = ActorCriticMLP(action_dims=action_dims, hidden_dim=config.hidden_dim)
    key = jax.random.PRNGKey(config.seed)
    key, init_key = jax.random.split(key)

    init_obs = jnp.zeros((1, base_env.observation_space("agent_0").shape[0]), dtype=FLOAT_DTYPE)
    model_params = model.init(init_key, init_obs)

    optimizer = optax.adam(config.lr)
    opt_state = optimizer.init(model_params)

    key, reset_key = jax.random.split(key)
    obs_batch, state_batch = _batch_reset(train_env, reset_key, env_params, config.num_envs)

    latest_loss = 0.0

    for _ in range(config.total_updates):
        obs_roll = []
        actions_roll = []
        logp_roll = []
        value_roll = []
        reward_roll = []
        done_roll = []
        mask_roll = {k: [] for k in ("focus", "x", "y", "diplo_target", "diplo_action")}

        for _ in range(config.rollout_len):
            key, key_masks = jax.random.split(key)

            mask_batch = jax.vmap(lambda s: base_env.get_action_head_masks_array(s, env_params))(
                state_batch.env_state
            )
            agent_masks = _extract_agent0_masks(mask_batch)

            obs_agent = obs_batch["agent_0"]
            logits_tuple, values = model.apply(model_params, obs_agent)

            k1, k2, k3, k4, k5 = jax.random.split(key_masks, 5)
            a_focus, lp_focus, ent_focus = _sample_masked_head(logits_tuple[0], agent_masks["focus"], k1)
            a_x, lp_x, ent_x = _sample_masked_head(logits_tuple[1], agent_masks["x"], k2)
            a_y, lp_y, ent_y = _sample_masked_head(logits_tuple[2], agent_masks["y"], k3)
            a_tgt, lp_tgt, ent_tgt = _sample_masked_head(logits_tuple[3], agent_masks["diplo_target"], k4)
            a_dip, lp_dip, ent_dip = _sample_masked_head(logits_tuple[4], agent_masks["diplo_action"], k5)

            _entropy = ent_focus + ent_x + ent_y + ent_tgt + ent_dip
            logp = lp_focus + lp_x + lp_y + lp_tgt + lp_dip

            action_batch = jnp.stack([a_focus, a_x, a_y, a_tgt, a_dip], axis=-1)
            env_actions = {"agent_0": action_batch}

            key, step_key = jax.random.split(key)
            step_keys = jax.random.split(step_key, config.num_envs)
            next_obs, next_state, rewards, dones, _infos = _batch_step(
                train_env,
                step_keys,
                state_batch,
                env_actions,
                env_params,
            )

            obs_roll.append(obs_agent)
            actions_roll.append(action_batch)
            logp_roll.append(logp)
            value_roll.append(values)
            reward_roll.append(rewards["agent_0"])
            done_roll.append(dones["__all__"].astype(FLOAT_DTYPE))
            for k in mask_roll:
                mask_roll[k].append(agent_masks[k])

            obs_batch = next_obs
            state_batch = next_state

        obs_t = jnp.stack(obs_roll, axis=0)
        actions_t = jnp.stack(actions_roll, axis=0)
        logp_t = jnp.stack(logp_roll, axis=0)
        value_t = jnp.stack(value_roll, axis=0)
        reward_t = jnp.stack(reward_roll, axis=0)
        done_t = jnp.stack(done_roll, axis=0)
        mask_t = {k: jnp.stack(v, axis=0) for k, v in mask_roll.items()}

        _, bootstrap_value = model.apply(model_params, obs_batch["agent_0"])

        returns_rev = []
        ret = bootstrap_value
        for t in range(config.rollout_len - 1, -1, -1):
            ret = reward_t[t] + config.gamma * ret * (1.0 - done_t[t])
            returns_rev.append(ret)
        returns_t = jnp.stack(returns_rev[::-1], axis=0)

        adv_t = returns_t - value_t
        adv_norm = (adv_t - jnp.mean(adv_t)) / (jnp.std(adv_t) + 1e-8)

        batch_obs = obs_t.reshape((-1, obs_t.shape[-1]))
        batch_actions = actions_t.reshape((-1, actions_t.shape[-1]))
        batch_old_logp = logp_t.reshape((-1,))
        batch_returns = returns_t.reshape((-1,))
        batch_adv = adv_norm.reshape((-1,))
        batch_masks = {k: v.reshape((-1, v.shape[-1])) for k, v in mask_t.items()}

        def _loss_fn(params):
            logits, values_pred = model.apply(params, batch_obs)
            logp_new, entropy = _compute_logp_and_entropy(logits, batch_actions, batch_masks)

            ratio = jnp.exp(logp_new - batch_old_logp)
            surr1 = ratio * batch_adv
            surr2 = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * batch_adv
            policy_loss = -jnp.mean(jnp.minimum(surr1, surr2))
            value_loss = jnp.mean((batch_returns - values_pred) ** 2)
            entropy_bonus = jnp.mean(entropy)

            total_loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_bonus
            return total_loss, (policy_loss, value_loss, entropy_bonus)

        (loss_value, _aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(model_params)
        updates, opt_state = optimizer.update(grads, opt_state, model_params)
        model_params = optax.apply_updates(model_params, updates)
        latest_loss = float(loss_value)

    trained_eval = _evaluate_policy(
        model,
        model_params,
        base_env,
        env_params,
        seed=config.seed + 123,
        episodes=config.eval_episodes,
        random_policy=False,
    )
    random_eval = _evaluate_policy(
        model,
        model_params,
        base_env,
        env_params,
        seed=config.seed + 456,
        episodes=config.eval_episodes,
        random_policy=True,
    )

    improvement_ratio = trained_eval["mean_return"] / max(random_eval["mean_return"], 1e-6)

    return {
        "final_loss": latest_loss,
        "trained": trained_eval,
        "random": random_eval,
        "improvement_ratio": float(improvement_ratio),
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 5 single-agent PPO training for JaxECON.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-len", type=int, default=64)
    parser.add_argument("--total-updates", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument(
        "--curriculum-preset",
        type=str,
        default="full-world",
        choices=["phase0-core", "phase6-dynamic", "full-world"],
    )
    parser.add_argument(
        "--intel-ablation-mode",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="0=full model, 1=blind-noisy ablation, 2=oracle-noiseless ablation",
    )
    args = parser.parse_args()

    cfg = TrainConfig(
        seed=args.seed,
        num_envs=args.num_envs,
        rollout_len=args.rollout_len,
        total_updates=args.total_updates,
        max_steps=args.max_steps,
        eval_episodes=args.eval_episodes,
        curriculum_preset=args.curriculum_preset,
        intel_ablation_mode=args.intel_ablation_mode,
    )

    metrics = run_training(cfg)
    print("Final training metrics:")
    print(metrics)


if __name__ == "__main__":
    main()
