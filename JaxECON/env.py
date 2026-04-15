import functools
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import jax
import jax.numpy as jnp


def _import_spaces_module():
    try:
        from jaxmarl.environments import spaces as jaxmarl_spaces
        return jaxmarl_spaces
    except Exception:
        _JAXMARL_ROOT = Path(__file__).resolve().parents[1] / "JaxMARL"
        if str(_JAXMARL_ROOT) not in sys.path:
            sys.path.append(str(_JAXMARL_ROOT))
        try:
            from jaxmarl.environments import spaces as jaxmarl_spaces
            return jaxmarl_spaces
        except Exception:
            class _MultiDiscrete:
                def __init__(self, num_categories):
                    self.num_categories = jnp.array(num_categories)
                    self.shape = (len(num_categories),)
                    self.dtype = jnp.int32

                def sample(self, rng: jax.Array) -> jnp.ndarray:
                    return jax.random.randint(
                        rng,
                        shape=self.shape,
                        minval=0,
                        maxval=self.num_categories,
                        dtype=self.dtype,
                    )

                def contains(self, x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.all(jnp.logical_and(x >= 0, x < self.num_categories))

            class _Box:
                def __init__(self, low: float, high: float, shape: Tuple[int], dtype=jnp.float32):
                    self.low = low
                    self.high = high
                    self.shape = shape
                    self.dtype = dtype

                def sample(self, rng: jax.Array) -> jnp.ndarray:
                    return jax.random.uniform(
                        rng, shape=self.shape, minval=self.low, maxval=self.high
                    ).astype(self.dtype)

                def contains(self, x: jnp.ndarray) -> jnp.ndarray:
                    return jnp.logical_and(jnp.all(x >= self.low), jnp.all(x <= self.high))

            class _Spaces:
                MultiDiscrete = _MultiDiscrete
                Box = _Box

            return _Spaces


spaces = _import_spaces_module()

from JaxECON.logic import (
    apply_diplomacy_actions,
    apply_focus_actions,
    compute_all_adjacency,
    compute_composite_rewards,
    compute_dones,
    compute_vision_masks,
    ownership_mask,
    step_combat,
    step_dynamic_world,
    step_economy,
    step_population,
)
from JaxECON.state import (
    MAP_CONTROL_DTYPE,
    FLOAT_DTYPE,
    AgentState,
    EnvParams,
    EnvState,
    NPC_FACTIONS,
    NPC_FACTION_RANK,
    EVENT_RING_SIZE,
    GOOD_ENERGY,
    GOOD_FOOD,
    GOOD_INFLUENCE,
    GOOD_MATERIALS,
    GOOD_RARE_ELEMENTS,
    NUM_BUILDING_TYPES,
    NUM_GOODS,
    NUM_TECHS,
    BUILDING_EXTRACTOR,
    BUILDING_BIOSPHERE,
    BUILDING_LABORATORY,
    BUILDING_GARRISON,
)


class JaxECON:
    """
    Phase 3 vectorized JaxECON environment with JaxMARL-style API.

    JAX optimization notes:
    - map_control uses int8 (not int32) — 4x VRAM savings on the most-accessed map tensor.
      Agent IDs 0–3 and unowned=-1 all fit in int8 range [-128, 127].
    - agent_arange and _obs_agent_indices are precomputed in __init__ to avoid
      repeated jnp.arange allocations inside vmapped/jitted calls.
    - reset() and step() are decorated with @partial(jax.jit, static_argnums=(0,))
      so callers can JIT the env methods directly without wrapping.
    - global_obs features are concatenated once per get_obs call and shared across
      the per-agent vmap slice — no redundant per-agent global recomputation.
    - step_economy uses direct column subtraction for upkeep (no zero-array alloc).
    """

    def __init__(
        self,
        num_agents: int = 4,
        map_width: int = 16,
        map_height: int = 16,
        num_building_types: int = NUM_BUILDING_TYPES,
    ):
        self.num_agents = int(num_agents)
        self.map_width = int(map_width)
        self.map_height = int(map_height)
        self.num_building_types = int(num_building_types)

        self.agents = [f"agent_{i}" for i in range(self.num_agents)]
        self.a_to_i = {agent: i for i, agent in enumerate(self.agents)}

        # Precomputed index arrays — reused inside every jitted/vmapped call.
        # Avoids creating new device arrays in the hot path.
        self._agent_arange_i8 = jnp.arange(self.num_agents, dtype=MAP_CONTROL_DTYPE)
        self._obs_agent_indices = jnp.arange(self.num_agents, dtype=jnp.int32)
        self._agent_indices_i32 = jnp.arange(self.num_agents, dtype=jnp.int32)

        # Cached coordinate grids for attack distance and map generation.
        self._grid_x_i32 = jnp.arange(self.map_width, dtype=jnp.int32)[:, None]
        self._grid_y_i32 = jnp.arange(self.map_height, dtype=jnp.int32)[None, :]
        self._grid_x_f = jnp.arange(self.map_width, dtype=FLOAT_DTYPE)[:, None, None]
        self._grid_y_f = jnp.arange(self.map_height, dtype=FLOAT_DTYPE)[None, :, None]

        # Cached masks/tensors reused across jitted calls.
        self._adjacency_zeros = jnp.zeros(
            (self.num_agents, self.map_width, self.map_height),
            dtype=jnp.bool_,
        )
        self._focus_pass_true = jnp.ones((self.num_agents,), dtype=jnp.bool_)
        self._diplo_target_base_mask = jnp.ones(
            (self.num_agents, self.num_agents), dtype=jnp.bool_
        ).at[self._agent_indices_i32, self._agent_indices_i32].set(False)
        self._x_mask_all_true = jnp.ones((self.num_agents, self.map_width), dtype=jnp.bool_)
        self._y_mask_all_true = jnp.ones((self.num_agents, self.map_height), dtype=jnp.bool_)

        # Static regional hazard field (biome-like risk map) for dynamic world systems.
        self._hazard_map = self._build_hazard_map()

        # Precomputed corner spawn positions (static; only used in reset).
        self._corner_positions = jnp.array(
            [
                [0, 0],
                [self.map_width - 1, 0],
                [0, self.map_height - 1],
                [self.map_width - 1, self.map_height - 1],
            ],
            dtype=jnp.int32,
        )

        # Observation layout — Phase 2: Fog of War (partial observability).
        # All map channels are masked by the agent's vision mask before concatenation.
        # Private agent state (inventory, cash, tech, stance) is always fully visible.
        #
        #   visible_map_yields.flatten()   W*H*G    = 1536   (zeros outside vision)
        #   visible_map_control.flatten()  W*H      = 256    (zeros outside vision)
        #   visible_map_forces.flatten()   A*W*H    = 1024   (zeros outside vision)
        #   visible_npc_threat.flatten()   W*H      = 256    (zeros outside vision)
        #   own_inventory                  G        = 6      (always visible)
        #   own_cash                       1        = 1      (always visible)
        #   own_tech_levels                T        = 5      (always visible)
        #   diplomatic_stance_row          A        = 4      (always visible)
        #   Total                                   = 3088
        self._obs_dim = (
            self.map_width * self.map_height * NUM_GOODS          # visible yields
            + self.map_width * self.map_height                    # visible control
            + self.num_agents * self.map_width * self.map_height  # visible forces
            + self.map_width * self.map_height                    # visible npc threat
            + NUM_GOODS                                           # inventory
            + 1                                                   # cash
            + NUM_TECHS                                           # tech levels
            + self.num_agents                                     # diplomatic stance
        )

        action_nvec = [6, self.map_width, self.map_height, self.num_agents, 4]
        self.action_spaces = {a: spaces.MultiDiscrete(action_nvec) for a in self.agents}
        self.observation_spaces = {
            a: spaces.Box(low=0.0, high=float("inf"), shape=(self._obs_dim,), dtype=FLOAT_DTYPE)
            for a in self.agents
        }

    @property
    def default_params(self) -> EnvParams:
        # Building yield multiplier matrix — shape [B, G] = [4, 6].
        # Row = building channel, Column = good index:
        #   [Energy(0), Materials(1), Science(2), Food(3), Rare(4), Influence(5)]
        #
        # Extractor (ch 0): +30% Energy, Materials, Rare Elements
        # Biosphere (ch 1): +50% Food
        # Laboratory (ch 2): Science generated directly in logic.py (map yield irrelevant)
        # Garrison   (ch 3): no yield multiplier — combat defense applied in Phase 3
        building_yield_multipliers = jnp.array(
            [
                #  E     M     Sc    F     R     Inf
                [0.30, 0.30, 0.00, 0.00, 0.30, 0.00],  # Extractor
                [0.00, 0.00, 0.00, 0.50, 0.00, 0.00],  # Biosphere
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # Laboratory (direct science)
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # Garrison
            ],
            dtype=FLOAT_DTYPE,
        )
        return EnvParams(
            map_width=self.map_width,
            map_height=self.map_height,
            num_agents=self.num_agents,
            max_steps=100,
            energy_upkeep=1.0,
            building_yield_multipliers=building_yield_multipliers,
            tech_weight_matrix=jnp.zeros((NUM_TECHS, 3), dtype=FLOAT_DTYPE),
            # Slow extraction decay keeps resources valuable over long horizons.
            resource_depletion_rate=jnp.array(
                [0.002, 0.003, 0.0, 0.002, 0.004, 0.0],
                dtype=FLOAT_DTYPE,
            ),
            population_growth_rate=0.05,
            food_upkeep_per_pop=1.0,
            population_infra_multiplier=0.1,
            influence_per_pop=0.05,
            base_attrition_rate=0.1,
            diplomatic_trade_tax=0.05,
            random_event_chance=0.18,
            npc_decay=0.12,
            npc_spawn_rate=0.04,
            npc_suppression_rate=0.25,
            npc_force_damage_rate=0.5,
            npc_population_damage_rate=0.08,
            event_energy_penalty=2.0,
            event_migration_boost=0.25,
            event_material_bonus=4.0,
            enable_event_chains=0.0,
            event_chain_chance=0.35,
            enable_npc_factions=1.0,
            npc_raider_weight=0.6,
            enable_hazards=1.0,
            hazard_damage_scale=0.04,
            hazard_spawn_bias=0.2,
            enable_npc_diplomacy=1.0,
            npc_diplomacy_threat_threshold=0.8,
            enable_market_shocks=1.0,
            market_shock_scale=0.08,
            enable_intel_noise=1.0,
            intel_noise_scale=0.08,
            intel_ablation_mode=0.0,
            enable_trade_route_disruption=1.0,
            trade_route_slippage_scale=0.06,
            event_cooldown_steps=jnp.array([0.0, 3.0, 3.0, 2.0, 4.0, 3.0], dtype=FLOAT_DTYPE),
            dynamic_curriculum=0.0,
            curriculum_ramp_steps=200.0,
            # Composite reward weights: [materials, science, population, territory, survival]
            reward_weights=jnp.array([0.5, 2.0, 1.0, 0.3, 0.1], dtype=FLOAT_DTYPE),
        )

    def params_for_preset(self, preset: str) -> EnvParams:
        """Return a parameter preset for staged training curricula."""
        name = (preset or "full-world").strip().lower()
        base = self.default_params

        if name == "phase0-core":
            return base.replace(
                random_event_chance=0.0,
                npc_spawn_rate=0.0,
                npc_decay=0.0,
                npc_suppression_rate=0.0,
                npc_force_damage_rate=0.0,
                npc_population_damage_rate=0.0,
                event_energy_penalty=0.0,
                event_migration_boost=0.0,
                event_material_bonus=0.0,
                enable_event_chains=0.0,
                enable_npc_factions=0.0,
                enable_hazards=0.0,
                enable_npc_diplomacy=0.0,
                enable_market_shocks=0.0,
                enable_intel_noise=0.0,
                enable_trade_route_disruption=0.0,
                dynamic_curriculum=0.0,
            )

        if name == "phase6-dynamic":
            return base.replace(
                enable_event_chains=0.0,
                enable_npc_factions=0.0,
                enable_hazards=0.0,
                enable_npc_diplomacy=0.0,
                enable_market_shocks=0.0,
                enable_intel_noise=0.0,
                enable_trade_route_disruption=0.0,
                dynamic_curriculum=0.0,
            )

        if name == "full-world":
            return base.replace(
                enable_event_chains=1.0,
                enable_npc_factions=1.0,
                enable_hazards=1.0,
                enable_npc_diplomacy=1.0,
                enable_market_shocks=1.0,
                enable_intel_noise=1.0,
                enable_trade_route_disruption=1.0,
                dynamic_curriculum=1.0,
            )

        return base

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: jax.Array, params: Optional[EnvParams] = None
    ) -> Tuple[Dict[str, jnp.ndarray], EnvState]:
        """Reset environment state and return per-agent observations."""
        params = self.default_params if params is None else params
        key_map, key_state = jax.random.split(key)

        map_yields = self._generate_map_yields(key_map, params)
        map_control = self._spawn_control_map(params)

        # Start all agents with 60 Energy so they survive Phase 0's 100-step limit.
        inventory = jnp.zeros((self.num_agents, NUM_GOODS), dtype=FLOAT_DTYPE)
        inventory = inventory.at[:, GOOD_ENERGY].set(60.0)

        agent_state = AgentState(
            inventory=inventory,
            cash=jnp.full((self.num_agents,), 100.0, dtype=FLOAT_DTYPE),
            tech_levels=jnp.zeros((self.num_agents, NUM_TECHS), dtype=FLOAT_DTYPE),
            science_points=jnp.zeros((self.num_agents,), dtype=FLOAT_DTYPE),
        )

        state = EnvState(
            agents=agent_state,
            map_control=map_control,
            map_yields=map_yields,
            map_infrastructure=jnp.zeros(
                (self.map_width, self.map_height, self.num_building_types),
                dtype=FLOAT_DTYPE,
            ),
            map_forces=jnp.zeros(
                (self.num_agents, self.map_width, self.map_height), dtype=FLOAT_DTYPE
            ),
            map_population=jnp.zeros(
                (self.num_agents, self.map_width, self.map_height), dtype=FLOAT_DTYPE
            ),
            npc_threat_map=jnp.zeros((self.map_width, self.map_height), dtype=FLOAT_DTYPE),
            npc_faction_factors=jnp.array(
                [[0.65, 0.35], [0.35, 0.65]],
                dtype=FLOAT_DTYPE,
            ),
            event_cooldowns=jnp.zeros((6,), dtype=FLOAT_DTYPE),
            event_ring_buffer=jnp.zeros((EVENT_RING_SIZE, 4), dtype=FLOAT_DTYPE),
            event_ring_index=jnp.array(0, dtype=jnp.int32),
            amm_liquidity=jnp.full((NUM_GOODS,), 1000.0, dtype=FLOAT_DTYPE),
            amm_prices=jnp.ones((NUM_GOODS,), dtype=FLOAT_DTYPE),
            diplomatic_stance=jnp.zeros((self.num_agents, self.num_agents), dtype=jnp.int8),
            active_treaties=jnp.zeros((self.num_agents, self.num_agents, 2), dtype=jnp.bool_),
            router_signals=jnp.zeros((self.num_agents, 8), dtype=FLOAT_DTYPE),
            world_shocks=jnp.zeros((8,), dtype=FLOAT_DTYPE),
            step=jnp.array(0, dtype=jnp.int32),
            terminated=jnp.array(False),
            key=key_state,
        )

        return self.get_obs(state, params), state

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: jax.Array,
        state: EnvState,
        actions: Dict[str, jnp.ndarray],
        params: Optional[EnvParams] = None,
    ) -> Tuple[
        Dict[str, jnp.ndarray],
        EnvState,
        Dict[str, jnp.ndarray],
        Dict[str, jnp.ndarray],
        Dict,
    ]:
        """
        Phase 3 step — execution order:

          1. compute_all_adjacency   — one vmapped convolve2d for all agents
          2. apply_diplomacy_actions — stance/treaty changes (sequential; mutual same-step works)
          3. apply_focus_actions     — strategic: Expand/Develop/Mobilize/Attack/Research
          4. step_economy            — harvest, upkeep, influence gain, starvation force decay
          5. step_population         — food-driven population growth + influence
          6. step_combat             — Lanchester attrition + territory resolution
                    7. step_dynamic_world      — stochastic events + NPC threat pressure
                    8. compute_composite_rewards — dense PPO reward (reuses ctrl_mask from economy)
                    9. compute_dones           — branchless step/starvation termination
        """
        params = self.default_params if params is None else params

        action_tensor = self._stack_actions(actions)

        # Skip adjacency convolution unless at least one agent chose Expand.
        needs_adjacency = jnp.any(action_tensor[:, 0] == jnp.int32(1))
        adj_masks = jax.lax.cond(
            needs_adjacency,
            lambda _: compute_all_adjacency(state.map_control, self._agent_arange_i8),
            lambda _: self._adjacency_zeros,
            operand=None,
        )

        # Diplomatic stance/treaty changes resolve first (before force movements).
        state_after_diplo = apply_diplomacy_actions(state, action_tensor, params)

        # Strategic actions: Expand, Develop, Mobilize, Attack, Research.
        state_after_actions = apply_focus_actions(
            state_after_diplo,
            action_tensor,
            params,
            adj_masks,
            self._grid_x_i32,
            self._grid_y_i32,
        )

        # Economy: harvest, upkeep, Influence generation, starvation force decay.
        # step_economy returns ctrl_mask so we can reuse it for rewards (no recompute).
        next_state, ctrl_mask, _harvested = step_economy(
            state_after_actions, params, self._agent_arange_i8
        )

        # Population: food surplus -> growth -> influence (Phase 4).
        next_state = step_population(next_state, params, ctrl_mask)

        # Combat: Lanchester attrition then territory resolution.
        next_state = step_combat(next_state, params, self._agent_arange_i8)

        # Dynamic world: parameter-level fast gate avoids vmapped execution of
        # the heavy branch in core baseline runs.
        dynamic_enabled = (
            (params.random_event_chance > 0.0)
            | (params.npc_spawn_rate > 0.0)
            | (params.npc_decay > 0.0)
            | (params.npc_suppression_rate > 0.0)
            | (params.npc_force_damage_rate > 0.0)
            | (params.npc_population_damage_rate > 0.0)
            | (params.event_energy_penalty > 0.0)
            | (params.event_migration_boost > 0.0)
            | (params.event_material_bonus > 0.0)
            | (params.enable_event_chains > 0.0)
            | (params.enable_npc_factions > 0.0)
            | (params.enable_hazards > 0.0)
            | (params.enable_npc_diplomacy > 0.0)
            | (params.enable_market_shocks > 0.0)
            | (params.enable_intel_noise > 0.0)
            | (params.enable_trade_route_disruption > 0.0)
        )

        def _run_dynamic(s: EnvState):
            key_world, key_state = jax.random.split(key)
            updated = step_dynamic_world(
                s,
                params,
                key_world,
                self._agent_arange_i8,
                self._hazard_map,
            )
            return updated, key_state

        def _skip_dynamic(s: EnvState):
            # Clear dynamic metadata only when stale values exist.
            # This avoids repeated large array updates in inert baseline rollouts.
            def _check_and_clear(_):
                has_stale = jnp.any(s.world_shocks != 0.0) | jnp.any(s.router_signals[:, 0:8] != 0.0)

                def _clear(_):
                    cleared_router = s.router_signals.at[:, 0:8].set(0.0)
                    return s.replace(
                        world_shocks=jnp.zeros_like(s.world_shocks),
                        router_signals=cleared_router,
                    )

                return jax.lax.cond(has_stale, _clear, lambda _: s, operand=None)

            # Only check stale context on the first inert step.
            cleared = jax.lax.cond(s.step == 0, _check_and_clear, lambda _: s, operand=None)
            return cleared, key

        def _run_dynamic_gate(s: EnvState):
            dynamic_needed = (
                (params.random_event_chance > 0.0)
                | jnp.any(s.npc_threat_map > 0.0)
                | ((params.enable_event_chains > 0.0) & (s.world_shocks[1] > 0.0))
            )
            return jax.lax.cond(dynamic_needed, _run_dynamic, _skip_dynamic, s)

        next_state, key_state = jax.lax.cond(
            dynamic_enabled,
            _run_dynamic_gate,
            _skip_dynamic,
            next_state,
        )

        next_state = next_state.replace(step=state.step + 1, key=key_state)

        agent_done, done_all = compute_dones(next_state, params)
        next_state = next_state.replace(terminated=done_all)

        # Recompute ownership after combat so territory reward reflects final control.
        reward_ctrl_mask = ownership_mask(next_state.map_control, self._agent_arange_i8)

        # Composite reward: log-utility + territory + survival.
        reward_vec = compute_composite_rewards(
            next_state, reward_ctrl_mask, done_all, params.reward_weights
        )

        obs = self.get_obs(next_state, params)
        rewards = {agent: reward_vec[i] for i, agent in enumerate(self.agents)}
        dones = {agent: agent_done[i] for i, agent in enumerate(self.agents)}
        dones["__all__"] = done_all

        return obs, next_state, rewards, dones, {}

    def obs_array(self, state: EnvState, params: Optional[EnvParams] = None) -> jnp.ndarray:
        """
        Phase 2 Fog of War observation: [A, obs_dim] float32.

        Vision pipeline per agent a:
          1. Sources = territory(a) ∪ forces(a)       [W, H] binary
          2. Inflate via 3×3 Moore-neighborhood conv   [W, H] bool  (vision mask)
          3. Mask map data by vision mask              zeros outside vision
          4. Append always-visible private state       inventory, cash, tech, stance

        Obs layout (2832 elements for 4 agents, 16×16 map):
          visible_yields   [W, H, G] flattened = 1536   zeros outside vision
          visible_control  [W, H]    flattened = 256    zeros outside vision (0 = hidden/unowned)
          visible_forces   [A, W, H] flattened = 1024   zeros outside vision
          visible_npc      [W, H]    flattened = 256    zeros outside vision
          own_inventory    [G]                 = 6      always visible
          own_cash         [1]                 = 1      always visible
          own_tech_levels  [T]                 = 5      always visible
          diplomatic_stance[A]                = 4      always visible (values: -1/0/1 → War/Neutral/Allied)

        map_control encoding in obs: raw float (unowned=-1.0, agentN=N.0), zeroed outside vision.
        The observation space declares low=0.0 as the predominant lower bound; map_control and
        diplomatic_stance can produce negative values for visible tiles, which the neural net
        handles via learned embeddings.

        Training note: call obs_array() directly in make_scan_fn — it returns [A, obs_dim]
        without dict construction overhead.
        """
        params = self.default_params if params is None else params

        # Compute all A vision masks in one vmapped convolve2d pass.
        vision_masks = compute_vision_masks(
            state,
            self._agent_arange_i8,
            params.tech_weight_matrix,
        )  # [A, W, H] bool

        def _agent_obs(idx: jnp.ndarray) -> jnp.ndarray:
            mask = vision_masks[idx]                          # [W, H] bool
            mask_f = mask.astype(FLOAT_DTYPE)                 # [W, H] float32

            # Map channels — zero outside vision.
            visible_yields = state.map_yields * mask_f[:, :, None]           # [W, H, G]
            visible_control = jnp.where(
                mask, state.map_control.astype(FLOAT_DTYPE), 0.0
            )                                                                  # [W, H]
            visible_forces = state.map_forces * mask_f[None, :, :]            # [A, W, H]
            visible_npc = state.npc_threat_map * mask_f                        # [W, H]

            # Private agent state — always fully observable.
            return jnp.concatenate(
                [
                    visible_yields.reshape(-1),                               # 1536
                    visible_control.reshape(-1),                              # 256
                    visible_forces.reshape(-1),                               # 1024
                    visible_npc.reshape(-1),                                  # 256
                    state.agents.inventory[idx],                              # 6
                    jnp.expand_dims(state.agents.cash[idx], axis=0),         # 1
                    state.agents.tech_levels[idx],                            # 5
                    state.diplomatic_stance[idx].astype(FLOAT_DTYPE),        # 4
                ],
                axis=0,
            )

        return jax.vmap(_agent_obs)(self._obs_agent_indices)  # [A, obs_dim]

    def get_obs(
        self,
        state: EnvState,
        params: Optional[EnvParams] = None,
    ) -> Dict[str, jnp.ndarray]:
        """JaxMARL-compatible dict observation. Delegates to obs_array()."""
        arr = self.obs_array(state, params)  # [A, obs_dim]
        return {agent: arr[i] for i, agent in enumerate(self.agents)}

    @functools.partial(jax.jit, static_argnums=(0,))
    def get_action_head_masks_array(
        self,
        state: EnvState,
        params: Optional[EnvParams] = None,
    ) -> Dict[str, jnp.ndarray]:
        """
        Return branchless per-head action masks for MultiDiscrete policy heads.

        Shapes:
          focus:        [A, 6]
          x:            [A, W]
          y:            [A, H]
          diplo_target: [A, A]
          diplo_action: [A, 4]
          xy_expand:    [A, W, H]
          xy_owned:     [A, W, H]
        """
        owned = ownership_mask(state.map_control, self._agent_arange_i8) > 0.0       # [A, W, H]
        unowned = state.map_control == jnp.int8(-1)                                   # [W, H]

        materials = state.agents.inventory[:, GOOD_MATERIALS]
        needs_adjacency = jnp.any(materials >= 10.0)
        adj_masks = jax.lax.cond(
            needs_adjacency,
            lambda _: compute_all_adjacency(state.map_control, self._agent_arange_i8),
            lambda _: self._adjacency_zeros,
            operand=None,
        )
        expand_xy = adj_masks & unowned[None, :, :]                                    # [A, W, H]

        science = state.agents.science_points
        tech_count = jnp.sum(state.agents.tech_levels, axis=1)
        has_locked = jnp.any(state.agents.tech_levels == 0.0, axis=1)
        research_cost = 50.0 * (tech_count + 1.0)
        has_forces = jnp.any(state.map_forces > 0.0, axis=(1, 2))

        can_expand = (materials >= 10.0) & jnp.any(expand_xy, axis=(1, 2))
        can_develop = (materials >= 20.0) & jnp.any(owned, axis=(1, 2))
        can_research = (science >= research_cost) & has_locked
        can_mobilize = materials >= 5.0
        can_attack = has_forces

        focus_mask = jnp.stack(
            [
                self._focus_pass_true,
                can_expand,
                can_develop,
                can_research,
                can_mobilize,
                can_attack,
            ],
            axis=1,
        )

        influence = state.agents.inventory[:, GOOD_INFLUENCE]
        diplo_action_mask = jnp.stack(
            [
                jnp.ones((self.num_agents,), dtype=jnp.bool_),
                jnp.ones((self.num_agents,), dtype=jnp.bool_),
                influence >= 10.0,
                influence >= 5.0,
            ],
            axis=1,
        )

        diplo_target_mask = self._diplo_target_base_mask
        has_target = jnp.any(diplo_target_mask, axis=1, keepdims=True)
        diplo_target_mask = jnp.where(has_target, diplo_target_mask, jnp.ones_like(diplo_target_mask))

        npc_active = state.npc_threat_map > 0.0
        xy_any = expand_xy | owned | (state.map_forces > 0.0) | npc_active[None, :, :]
        x_mask = jnp.any(xy_any, axis=2)
        y_mask = jnp.any(xy_any, axis=1)
        x_mask = jnp.where(jnp.any(x_mask, axis=1, keepdims=True), x_mask, self._x_mask_all_true)
        y_mask = jnp.where(jnp.any(y_mask, axis=1, keepdims=True), y_mask, self._y_mask_all_true)

        return {
            "focus": focus_mask,
            "x": x_mask,
            "y": y_mask,
            "diplo_target": diplo_target_mask,
            "diplo_action": diplo_action_mask,
            "xy_expand": expand_xy,
            "xy_owned": owned,
        }

    def get_action_head_masks(
        self,
        state: EnvState,
        params: Optional[EnvParams] = None,
    ) -> Dict[str, Dict[str, jnp.ndarray]]:
        """Return per-agent dict of head masks for policy masking."""
        masks = self.get_action_head_masks_array(state, params)
        return {
            agent: {k: v[i] for k, v in masks.items()}
            for i, agent in enumerate(self.agents)
        }

    def get_avail_actions(
        self,
        state: EnvState,
        params: Optional[EnvParams] = None,
    ) -> Dict[str, jnp.ndarray]:
        """JaxMARL-compatible availability map using focus-head legality."""
        focus_mask = self.get_action_head_masks_array(state, params)["focus"]
        return {agent: focus_mask[i] for i, agent in enumerate(self.agents)}

    def make_scan_fn(self, policy_fn, params=None):
        """
        Return a jax.lax.scan-compatible step function for PPO training.

        policy_fn signature: (obs [A, obs_dim], key) -> actions [A, 5] int32

        The returned scan_fn:
          carry = (PRNGKey, EnvState)
          xs    = None  (use length= argument in lax.scan)
          ys    = (obs [A, obs_dim], actions [A, 5], rewards [A], dones [A])

        Auto-reset: when an episode ends (dones["__all__"]), the carry state is
        replaced with a fresh reset. Both next_state and reset_state are always
        computed (required for static JAX shapes); lax.cond selects at runtime.
        The fresh reset uses a split of the carry key for reproducibility.

        Example usage:
          scan_fn = env.make_scan_fn(my_policy, params)
          (final_carry, traj) = jax.lax.scan(scan_fn, (key, init_state), xs=None, length=500)
          obs_traj, act_traj, rew_traj, done_traj = traj
          # obs_traj shape: [500, A, obs_dim]

        For multi-env training, vmap scan_fn over a batch of (key, state) pairs:
          batched_scan = jax.vmap(lambda k, s: jax.lax.scan(scan_fn, (k, s), None, length=500))
          (_, trajs) = batched_scan(key_batch, state_batch)
        """
        _params = self.default_params if params is None else params

        @jax.jit
        def scan_step(carry, _):
            key, state = carry
            key, action_key, step_key, reset_key = jax.random.split(key, 4)

            obs = self.obs_array(state, _params)                # [A, obs_dim]
            actions_arr = policy_fn(obs, action_key)            # [A, 5] int32

            # Convert to dict for env.step API; this dict is constructed at trace
            # time so there is no Python-loop overhead at runtime.
            actions = {a: actions_arr[i] for i, a in enumerate(self.agents)}

            _, next_state, rewards, dones, _ = self.step(step_key, state, actions, _params)

            reward_arr = jnp.stack([rewards[a] for a in self.agents])   # [A]
            done_arr = jnp.stack([dones[a] for a in self.agents])       # [A]

            # Auto-reset: replace next_state with a fresh episode when __all__ done.
            # reset_state is always computed — JAX requires static shapes in both cond branches.
            _, reset_state = self.reset(reset_key, _params)
            final_state = jax.tree_util.tree_map(
                lambda x, r: jnp.where(dones["__all__"], r, x),
                next_state,
                reset_state,
            )

            return (key, final_state), (obs, actions_arr, reward_arr, done_arr)

        return scan_step

    def _stack_actions(self, actions: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """Stack per-agent action dicts into a single [A, 5] int32 tensor."""
        if isinstance(actions, dict):
            return jnp.stack([actions[a] for a in self.agents], axis=0).astype(jnp.int32)
        return jnp.asarray(actions, dtype=jnp.int32)

    def _spawn_control_map(self, params: EnvParams) -> jnp.ndarray:
        """
        Spawn agents at the 4 corners of the map.
        Uses int8 map_control (4x VRAM vs int32); -1 = unowned tile.
        """
        map_control = jnp.full(
            (self.map_width, self.map_height), -1, dtype=MAP_CONTROL_DTYPE
        )
        # Use static env cardinality here to keep reset jit-safe under JAX tracing.
        num_spawns = min(self.num_agents, 4)
        corner_ids = jnp.arange(num_spawns, dtype=MAP_CONTROL_DTYPE)
        map_control = map_control.at[
            self._corner_positions[:num_spawns, 0],
            self._corner_positions[:num_spawns, 1],
        ].set(corner_ids)
        return map_control

    def _generate_map_yields(self, key: jax.Array, params: EnvParams) -> jnp.ndarray:
        """
        Generate base resource map.

        Layout:
          Energy(0):        uniform 0.5 — survival baseline across entire map
          Materials(1):     uniform 0.5 — expansion capital
          Food(3):          north-heavy linspace(1.0→0.1, H) + noise
          Rare Elements(4): south-heavy linspace(0.1→1.0, H) + noise
          Science(2):       0 everywhere — only from Laboratory buildings
          Influence(5):     0 everywhere — only from population (Phase 4)

        The N↔S Food/Rare asymmetry is the primary structural conflict driver.
        """
        key_food, key_rare, key_mat, key_blobs = jax.random.split(key, 4)

        def _smooth(field: jnp.ndarray) -> jnp.ndarray:
            return (
                field
                + jnp.roll(field, 1, axis=0)
                + jnp.roll(field, -1, axis=0)
                + jnp.roll(field, 1, axis=1)
                + jnp.roll(field, -1, axis=1)
            ) / 5.0

        # Uniform base yields.
        yields = jnp.zeros((self.map_width, self.map_height, NUM_GOODS), dtype=FLOAT_DTYPE)
        yields = yields.at[:, :, GOOD_ENERGY].set(0.5)

        # Materials: moderately clustered deposits from smoothed random fields.
        mat_noise = jax.random.uniform(key_mat, (self.map_width, self.map_height))
        mat_cluster = _smooth(_smooth(mat_noise))
        yields = yields.at[:, :, GOOD_MATERIALS].set(0.2 + 0.6 * mat_cluster)

        # N-S gradient: linspace along H axis, broadcast to W axis.
        north_to_south = jnp.linspace(0.0, 1.0, self.map_height, dtype=FLOAT_DTYPE)  # [H]

        food_base = jnp.broadcast_to(1.0 - north_to_south, (self.map_width, self.map_height))
        food_noise = (jax.random.uniform(key_food, (self.map_width, self.map_height)) - 0.5) * 0.1
        yields = yields.at[:, :, GOOD_FOOD].set(jnp.clip(food_base + food_noise, 0.0, 1.0))

        # Rare elements: southern gradient plus a few local rich veins.
        rare_base = jnp.broadcast_to(north_to_south, (self.map_width, self.map_height))
        rare_noise = (jax.random.uniform(key_rare, (self.map_width, self.map_height)) - 0.5) * 0.08

        num_blobs = 3
        blob_xy = jax.random.uniform(
            key_blobs,
            (num_blobs, 2),
            minval=0.0,
            maxval=1.0,
            dtype=FLOAT_DTYPE,
        )
        blob_x = blob_xy[:, 0] * (self.map_width - 1)
        blob_y = blob_xy[:, 1] * (self.map_height - 1)

        x = self._grid_x_f
        y = self._grid_y_f

        dx2 = (x - blob_x[None, None, :]) ** 2
        dy2 = (y - blob_y[None, None, :]) ** 2
        sigma2 = jnp.array(9.0, dtype=FLOAT_DTYPE)
        blob_field = jnp.sum(jnp.exp(-(dx2 + dy2) / (2.0 * sigma2)), axis=2)
        blob_field = blob_field / jnp.maximum(jnp.max(blob_field), 1e-6)

        rare = jnp.clip(0.75 * rare_base + 0.2 * blob_field + rare_noise, 0.0, 1.0)
        yields = yields.at[:, :, GOOD_RARE_ELEMENTS].set(rare)

        return yields

    def _build_hazard_map(self) -> jnp.ndarray:
        """
        Build a deterministic biome-like hazard field in [0,1] used by dynamic systems.
        """
        x = jnp.linspace(0.0, 1.0, self.map_width, dtype=FLOAT_DTYPE)[:, None]
        y = jnp.linspace(0.0, 1.0, self.map_height, dtype=FLOAT_DTYPE)[None, :]
        wave = 0.55 + 0.25 * jnp.sin(2.0 * jnp.pi * x) + 0.20 * jnp.cos(2.0 * jnp.pi * y)
        return jnp.clip(wave, 0.0, 1.0)
