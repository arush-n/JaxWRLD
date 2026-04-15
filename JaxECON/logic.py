"""
JaxECON core physics — all functions are pure JAX, jit/vmap/scan safe.

Training optimization notes:
  - compute_all_adjacency: one vmapped convolve2d pass for A agents, not A separate
    convolutions inside lax.switch branches (which trace all branches regardless).
  - action_expand takes a precomputed adj_mask to eliminate convolution from the
    switch-branch trace graph entirely.
  - step_economy returns ctrl_mask alongside harvested so env.step can reuse it for
    composite reward computation without a second ownership_mask call.
    - compute_composite_rewards implements Phase 5 log-utility reward shaping with
        population, territory fraction, and per-step survival bonus.
"""
import jax
import jax.numpy as jnp
import jax.scipy.signal as jsp_signal

from JaxECON.state import (
    EnvParams,
    EnvState,
    FLOAT_DTYPE,
    NPC_FACTIONS,
    NPC_FACTION_RANK,
    GOOD_ENERGY,
    GOOD_FOOD,
    GOOD_INFLUENCE,
    GOOD_MATERIALS,
    GOOD_SCIENCE,
    BUILDING_LABORATORY,
    SCIENCE_PER_LAB_LEVEL,
)

EXPAND_MATERIAL_COST = 10.0
DEVELOP_MATERIAL_COST = 20.0
MOBILIZE_MATERIAL_COST = 5.0
BASE_SCIENCE_PER_STEP = 1.0

# Dynamic world event IDs (stored in state.world_shocks[0]).
EVENT_NONE = 0
EVENT_SOLAR_STORM = 1
EVENT_RESOURCE_BOOM = 2
EVENT_MIGRATION_WAVE = 3
EVENT_RAIDER_SURGE = 4
EVENT_ANCIENT_CACHE = 5

# Reward weight indices — matches EnvParams.reward_weights ordering.
RW_MATERIALS = 0
RW_SCIENCE = 1
RW_POPULATION = 2
RW_TERRITORY = 3
RW_SURVIVAL = 4

# 4-neighborhood convolution kernel — used by action_expand adjacency check.
# Center is 0: a tile is not "adjacent to itself".
_ADJACENCY_KERNEL = jnp.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=FLOAT_DTYPE,
)

# 8-neighborhood + center (Moore neighborhood) kernel — used by Fog of War.
# Center is 1: an owned tile grants vision of itself and all 8 surrounding tiles.
_VISION_KERNEL = jnp.ones((3, 3), dtype=FLOAT_DTYPE)


def _smooth_4n(field: jnp.ndarray) -> jnp.ndarray:
    """Cheap 4-neighborhood diffusion used by the NPC threat field."""
    return (
        field
        + jnp.roll(field, 1, axis=0)
        + jnp.roll(field, -1, axis=0)
        + jnp.roll(field, 1, axis=1)
        + jnp.roll(field, -1, axis=1)
    ) / 5.0


def _adjacent_4n(mask: jnp.ndarray) -> jnp.ndarray:
    """Non-wrapping 4-neighborhood adjacency for a single [W, H] bool map."""
    padded = jnp.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    return (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
    )


# ==============================================================================
# Core math primitives
# ==============================================================================

def ownership_mask(map_control: jnp.ndarray, agent_arange: jnp.ndarray) -> jnp.ndarray:
    """
    Per-agent tile ownership mask, shape [A, W, H], dtype float32.

    agent_arange: int8 [A] — precomputed arange(num_agents) from env.__init__.
    Using a precomputed array avoids a jnp.arange() allocation inside the hot path.
    """
    return (map_control[None, :, :] == agent_arange[:, None, None]).astype(FLOAT_DTYPE)


def compute_tech_boosts(tech_levels: jnp.ndarray, tech_weight_matrix: jnp.ndarray) -> jnp.ndarray:
    """Project binary tech vector into continuous stat boosts [A, stat_dim]."""
    return jnp.dot(tech_levels, tech_weight_matrix)


def compute_vision_masks(
    state: EnvState,
    agent_arange: jnp.ndarray,
    tech_weight_matrix: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """
    Compute per-agent Fog of War vision masks: [A, W, H] bool.

    Vision sources for agent a (union of two binary layers):
      - Territory:  tiles where map_control == a
      - Forces:     tiles where map_forces[a] > 0

    Each source pixel inflates to a 3×3 Moore neighborhood (8-directional + center)
    via convolution with _VISION_KERNEL (all-ones 3×3). Any convolution output > 0
    becomes a visible tile.

    All A masks are computed in one jax.vmap pass (one fused kernel on GPU),
    matching the same optimization pattern as compute_all_adjacency.

    Phase 4: vision range scales with technology via tech_weight_matrix[:, 2].
    We convert that boost into 1..3 dilation steps using repeated 3x3 convolutions.
    """
    if tech_weight_matrix is None:
        vision_steps = jnp.ones_like(agent_arange, dtype=jnp.int32)
    else:
        tech_boost = compute_tech_boosts(state.agents.tech_levels, tech_weight_matrix)
        vision_steps = jnp.clip(
            1 + jnp.floor(tech_boost[:, 2]).astype(jnp.int32),
            1,
            3,
        )

    def _mask_for_agent(agent_id: jnp.ndarray, steps: jnp.ndarray) -> jnp.ndarray:
        territory = (state.map_control == agent_id).astype(FLOAT_DTYPE)   # [W, H]
        forces = (state.map_forces[agent_id] > 0).astype(FLOAT_DTYPE)     # [W, H]
        sources = jnp.maximum(territory, forces)                            # union [W, H]

        # Progressive dilation with tech-scaled number of convolution passes.
        dil_1 = jsp_signal.convolve2d(sources, _VISION_KERNEL, mode="same") > 0.0
        dil_2 = jsp_signal.convolve2d(dil_1.astype(FLOAT_DTYPE), _VISION_KERNEL, mode="same") > 0.0
        dil_3 = jsp_signal.convolve2d(dil_2.astype(FLOAT_DTYPE), _VISION_KERNEL, mode="same") > 0.0

        inflated = jax.lax.switch(
            steps - 1,
            (
                lambda _: dil_1,
                lambda _: dil_2,
                lambda _: dil_3,
            ),
            None,
        )
        return inflated > 0.0                                               # [W, H] bool

    return jax.vmap(_mask_for_agent)(agent_arange, vision_steps)  # [A, W, H]


def compute_all_adjacency(
    map_control: jnp.ndarray,
    agent_arange: jnp.ndarray,
) -> jnp.ndarray:
    """
    Compute 4-neighborhood (Manhattan-1) adjacency masks for ALL agents in one pass.

    Returns [A, W, H] bool — True at (w, h) where agent owns at least one
    neighboring tile, i.e., (w, h) is a valid Expand target.

    Why this matters for training performance:
      - The previous approach called _adjacency_mask inside action_expand, which was
        a closure inside lax.switch. lax.switch traces ALL branches at compile time,
        so N agents × 6 branches = N convolve2d traces per step.
      - This function does ONE jax.vmap over N agents, producing N convolve2d ops in
        parallel on the GPU (or 1 fused kernel via XLA vectorization).
      - Precomputing before the dispatch loop also locks in "simultaneous resolution"
        semantics: each agent's adjacency is computed from the initial state, not
        mid-step after other agents have mutated map_control.
    """
    def _adj_for_agent(agent_id: jnp.ndarray) -> jnp.ndarray:
        owned = (map_control == agent_id).astype(FLOAT_DTYPE)  # [W, H]
        return jsp_signal.convolve2d(owned, _ADJACENCY_KERNEL, mode="same") > 0.0

    return jax.vmap(_adj_for_agent)(agent_arange)  # [A, W, H] bool


# ==============================================================================
# Action handlers (pure functions, no side effects)
# ==============================================================================

def action_expand(
    state: EnvState,
    agent_id: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    adj_mask: jnp.ndarray,  # [W, H] bool — precomputed by compute_all_adjacency
) -> EnvState:
    """
    Focus=1: claim an adjacent unowned tile for 10 Materials.

    Validity checks (all branchless via jnp.logical_and):
      - tile (x, y) must be in adj_mask (precomputed, no convolution here)
      - tile (x, y) must be unowned (map_control[x,y] == -1)
      - agent must have >= 10 Materials
    Invalid actions are silent no-ops: state unchanged, no cost.
    """
    adjacent = adj_mask[x, y]
    unowned = state.map_control[x, y] == jnp.array(-1, dtype=state.map_control.dtype)
    has_materials = state.agents.inventory[agent_id, GOOD_MATERIALS] >= EXPAND_MATERIAL_COST
    is_valid = adjacent & unowned & has_materials

    updated_control = jax.lax.cond(
        is_valid,
        lambda ctrl: ctrl.at[x, y].set(agent_id.astype(ctrl.dtype)),
        lambda ctrl: ctrl,
        state.map_control,
    )
    cost = jnp.where(is_valid, EXPAND_MATERIAL_COST, 0.0).astype(FLOAT_DTYPE)
    updated_inventory = state.agents.inventory.at[agent_id, GOOD_MATERIALS].add(-cost)

    return state.replace(
        map_control=updated_control,
        agents=state.agents.replace(inventory=updated_inventory),
    )


def action_develop(
    state: EnvState,
    agent_id: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    building_type: jnp.ndarray,
) -> EnvState:
    """
    Focus=2: add one infra level on an owned tile for 20 Materials (cap 3 per channel).

    building_type comes from action[3] (Diplo_Target, range 0–3 for 4 agents),
    repurposed as the building channel selector when Focus=Develop:
      0 → Extractor (Mines):   boosts Energy / Materials / Rare yield
      1 → Biosphere (Farms):   boosts Food yield
      2 → Laboratory (Labs):   generates Science directly each step
      3 → Garrison  (Forts):   combat defense bonus (Phase 3)

    Each channel's level cap is enforced independently — a tile can have up to 3
    of each building type.
    """
    is_owned = state.map_control[x, y] == agent_id.astype(state.map_control.dtype)
    current_level = state.map_infrastructure[x, y, building_type]
    under_cap = current_level < 3.0
    has_materials = state.agents.inventory[agent_id, GOOD_MATERIALS] >= DEVELOP_MATERIAL_COST
    is_valid = is_owned & under_cap & has_materials

    updated_infra = jax.lax.cond(
        is_valid,
        lambda infra: infra.at[x, y, building_type].add(1.0),
        lambda infra: infra,
        state.map_infrastructure,
    )
    cost = jnp.where(is_valid, DEVELOP_MATERIAL_COST, 0.0).astype(FLOAT_DTYPE)
    updated_inventory = state.agents.inventory.at[agent_id, GOOD_MATERIALS].add(-cost)

    return state.replace(
        map_infrastructure=updated_infra,
        agents=state.agents.replace(inventory=updated_inventory),
    )


def action_research(state: EnvState, agent_id: jnp.ndarray) -> EnvState:
    """
    Focus=3: unlock the first locked tech if science_points >= cost.

    Cost formula: 50 * (current_tech_count + 1)
      tech 0 costs  50, tech 1 costs 100, tech 2 costs 150, etc.

    Uses lax.select (not cond) to update the tech row — avoids tracing two separate
    branches for a scalar bool decision on a small array.
    """
    tech_row = state.agents.tech_levels[agent_id]            # [T]
    locked_mask = tech_row == 0.0                             # [T] bool
    has_locked = jnp.any(locked_mask)
    next_tech_idx = jnp.argmax(locked_mask.astype(jnp.int32))

    research_cost = 50.0 * (jnp.sum(tech_row) + 1.0)
    has_science = state.agents.science_points[agent_id] >= research_cost
    is_valid = has_locked & has_science

    candidate_row = tech_row.at[next_tech_idx].set(1.0)
    updated_tech_row = jax.lax.select(is_valid, candidate_row, tech_row)
    updated_tech_levels = state.agents.tech_levels.at[agent_id].set(updated_tech_row)

    science_cost = jnp.where(is_valid, research_cost, 0.0).astype(FLOAT_DTYPE)
    updated_science = state.agents.science_points.at[agent_id].add(-science_cost)

    return state.replace(
        agents=state.agents.replace(
            tech_levels=updated_tech_levels,
            science_points=updated_science,
        )
    )


def action_mobilize(
    state: EnvState,
    agent_id: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
) -> EnvState:
    """
    Focus=4: recruit one unit of force on an owned tile for 5 Materials.

    Validity checks:
      - tile (x, y) must be owned by agent_id
      - agent must have >= 5 Materials
    Invalid actions are silent no-ops.
    """
    is_owned = state.map_control[x, y] == agent_id.astype(state.map_control.dtype)
    has_materials = state.agents.inventory[agent_id, GOOD_MATERIALS] >= MOBILIZE_MATERIAL_COST
    is_valid = is_owned & has_materials

    updated_forces = jax.lax.cond(
        is_valid,
        lambda f: f.at[agent_id, x, y].add(1.0),
        lambda f: f,
        state.map_forces,
    )
    cost = jnp.where(is_valid, MOBILIZE_MATERIAL_COST, 0.0).astype(FLOAT_DTYPE)
    updated_inventory = state.agents.inventory.at[agent_id, GOOD_MATERIALS].add(-cost)

    return state.replace(
        map_forces=updated_forces,
        agents=state.agents.replace(inventory=updated_inventory),
    )


def action_attack(
    state: EnvState,
    agent_id: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    grid_x: jnp.ndarray | None = None,
    grid_y: jnp.ndarray | None = None,
) -> EnvState:
    """
    Focus=5: move own forces closest to target (x, y) one Manhattan step toward it.

    Algorithm (branchless):
      1. Compute Manhattan distance from every tile to target (x, y).
      2. Mask out tiles with no own forces (set distance to W*H+1).
      3. argmin → source tile (src_x, src_y).
      4. Move all forces at src one step toward target.
      5. Deduct 1 Energy per force unit moved.

    Silent no-op if agent has no forces anywhere.
    """
    forces_a = state.map_forces[agent_id]  # [W, H]

    # Static dimensions from array shape keep this branch jit-safe when traced
    # through lax.switch (all branches are traced regardless of selected focus).
    W, H = forces_a.shape

    # Use cached coordinate grids when provided by env to avoid repeated arange allocs.
    wx = jnp.arange(W, dtype=jnp.int32)[:, None] if grid_x is None else grid_x
    wy = jnp.arange(H, dtype=jnp.int32)[None, :] if grid_y is None else grid_y
    dist = jnp.abs(wx - x) + jnp.abs(wy - y)       # [W, H] Manhattan distance to target

    # Mask out tiles with no forces so they are never picked as source.
    masked_dist = jnp.where(forces_a > 0, dist.astype(FLOAT_DTYPE),
                            jnp.asarray(W * H + 1, dtype=FLOAT_DTYPE))
    has_forces = jnp.any(forces_a > 0)

    # Source tile: nearest tile with own forces.
    src_flat = jnp.argmin(masked_dist.reshape(-1))  # flat index into [W*H]
    src_x = (src_flat // H).astype(jnp.int32)
    src_y = (src_flat % H).astype(jnp.int32)

    # One step toward target (clipped to map bounds).
    dx = jnp.sign(x - src_x).astype(jnp.int32)
    dy = jnp.sign(y - src_y).astype(jnp.int32)
    dst_x = jnp.clip(src_x + dx, 0, W - 1)
    dst_y = jnp.clip(src_y + dy, 0, H - 1)

    # Number of forces to move.
    n_forces = forces_a[src_x, src_y]

    def _do_move(forces: jnp.ndarray) -> jnp.ndarray:
        f = forces.at[agent_id, src_x, src_y].add(-n_forces)
        return f.at[agent_id, dst_x, dst_y].add(n_forces)

    final_forces = jax.lax.cond(has_forces, _do_move, lambda f: f, state.map_forces)

    # Energy cost: 1 Energy per unit moved (0 if no forces to move).
    energy_cost = jnp.where(has_forces, n_forces, 0.0).astype(FLOAT_DTYPE)
    new_inventory = state.agents.inventory.at[agent_id, GOOD_ENERGY].add(-energy_cost)

    return state.replace(
        map_forces=final_forces,
        agents=state.agents.replace(inventory=new_inventory),
    )


# ==============================================================================
# Diplomacy helpers (called from apply_diplomacy_actions)
# ==============================================================================

def _do_trade(
    state: EnvState,
    agent_id: jnp.ndarray,
    target_id: jnp.ndarray,
    params: EnvParams,
) -> EnvState:
    """
    Diplo_Action=1 (Trade): propose a trade treaty.

    Sets active_treaties[agent_id, target_id, 0] = True.
    If the target had ALREADY proposed to the agent (mutual), swap 5 units of each
    agent's highest-inventory good, applying a diplomatic_trade_tax on the exchange.
    """
    # Record this agent's trade proposal.
    new_treaties = state.active_treaties.at[agent_id, target_id, 0].set(True)

    # Check mutuality against the OLD active_treaties (the other side's prior proposal).
    mutual = state.active_treaties[target_id, agent_id, 0]

    # Each agent's highest-surplus good (dynamic; valid inside JAX).
    a_good = jnp.argmax(state.agents.inventory[agent_id]).astype(jnp.int32)
    t_good = jnp.argmax(state.agents.inventory[target_id]).astype(jnp.int32)

    trade_amount = jnp.asarray(5.0, dtype=FLOAT_DTYPE)

    def _execute_trade(inv: jnp.ndarray) -> jnp.ndarray:
        return (
            inv.at[agent_id, a_good].add(-trade_amount)
               .at[agent_id, t_good].add(trade_amount)
               .at[target_id, t_good].add(-trade_amount)
               .at[target_id, a_good].add(trade_amount)
        )

    new_inv = jax.lax.cond(mutual, _execute_trade, lambda inv: inv, state.agents.inventory)

    return state.replace(
        active_treaties=new_treaties,
        agents=state.agents.replace(inventory=new_inv),
    )


def _do_war(
    state: EnvState,
    agent_id: jnp.ndarray,
    target_id: jnp.ndarray,
    params: EnvParams,
) -> EnvState:
    """
    Diplo_Action=2 (War): declare war, setting bilateral hostility.

    Cost: 10 Influence. Sets diplomatic_stance[a, t] = -1 AND [t, a] = -1.
    Silent no-op if insufficient Influence.
    """
    has_influence = state.agents.inventory[agent_id, GOOD_INFLUENCE] >= 10.0

    new_stance = jax.lax.cond(
        has_influence,
        lambda s: s.at[agent_id, target_id].set(jnp.int8(-1))
                   .at[target_id, agent_id].set(jnp.int8(-1)),
        lambda s: s,
        state.diplomatic_stance,
    )
    cost = jnp.where(has_influence, 10.0, 0.0).astype(FLOAT_DTYPE)
    new_inv = state.agents.inventory.at[agent_id, GOOD_INFLUENCE].add(-cost)

    return state.replace(
        diplomatic_stance=new_stance,
        agents=state.agents.replace(inventory=new_inv),
    )


def _do_treaty(
    state: EnvState,
    agent_id: jnp.ndarray,
    target_id: jnp.ndarray,
    params: EnvParams,
) -> EnvState:
    """
    Diplo_Action=3 (Treaty): propose a peace treaty.

    Cost: 5 Influence. Sets active_treaties[a, t, 1] = True.
    If MUTUAL (both sides have proposed), sets diplomatic_stance to +1 (Allied) for both.
    The mutuality check reads new_treaties so same-step mutual proposals work correctly.
    """
    has_influence = state.agents.inventory[agent_id, GOOD_INFLUENCE] >= 5.0

    new_treaties = jax.lax.cond(
        has_influence,
        lambda t: t.at[agent_id, target_id, 1].set(True),
        lambda t: t,
        state.active_treaties,
    )
    # Mutual if the other side has ALSO proposed (in new_treaties, which already
    # reflects earlier agents' turns in the fori_loop this step).
    mutual = new_treaties[target_id, agent_id, 1]
    is_allied = has_influence & mutual

    new_stance = jax.lax.cond(
        is_allied,
        lambda s: s.at[agent_id, target_id].set(jnp.int8(1))
                   .at[target_id, agent_id].set(jnp.int8(1)),
        lambda s: s,
        state.diplomatic_stance,
    )
    cost = jnp.where(has_influence, 5.0, 0.0).astype(FLOAT_DTYPE)
    new_inv = state.agents.inventory.at[agent_id, GOOD_INFLUENCE].add(-cost)

    return state.replace(
        diplomatic_stance=new_stance,
        active_treaties=new_treaties,
        agents=state.agents.replace(inventory=new_inv),
    )


def apply_diplomacy_actions(
    state: EnvState,
    actions: jnp.ndarray,
    params: EnvParams,
) -> EnvState:
    """
    Process diplomatic actions for all agents before strategic actions.

    action[3] = Diplo_Target  (0 to num_agents-1)
    action[4] = Diplo_Action  (0=None, 1=Trade, 2=War, 3=Treaty)

    Suppression rules:
      - When Focus=2 (Develop), action[3] is repurposed as building_type → suppress diplomacy.
      - Self-targeting (target == self) is a silent no-op.

    Sequential fori_loop ensures same-step mutual proposals are detected correctly
    (later agents see earlier agents' stance/treaty changes in the carry state).
    """
    def _body(agent_id: int, carry_state: EnvState) -> EnvState:
        action = actions[agent_id]
        aid = jnp.asarray(agent_id, dtype=jnp.int32)

        focus = jnp.clip(action[0], 0, 5).astype(jnp.int32)
        target_id = jnp.clip(action[3], 0, params.num_agents - 1).astype(jnp.int32)
        diplo_action = jnp.clip(action[4], 0, 3).astype(jnp.int32)

        # Suppress when Focus=Develop (action[3] is building_type) or self-targeting.
        suppress = (focus == jnp.int32(2)) | (target_id == aid)

        def _trade(s: EnvState) -> EnvState:  return _do_trade(s, aid, target_id, params)
        def _war(s: EnvState) -> EnvState:    return _do_war(s, aid, target_id, params)
        def _treaty(s: EnvState) -> EnvState: return _do_treaty(s, aid, target_id, params)
        def _pass(s: EnvState) -> EnvState:   return s

        branches = (_pass, _trade, _war, _treaty)
        state_after_diplo = jax.lax.switch(diplo_action, branches, carry_state)

        # Gate the entire diplomacy result on the suppress flag.
        return jax.lax.cond(suppress, lambda _: carry_state, lambda _: state_after_diplo, None)

    return jax.lax.fori_loop(0, params.num_agents, _body, state)


# ==============================================================================
# Action dispatch
# ==============================================================================

def apply_focus_actions(
    state: EnvState,
    actions: jnp.ndarray,
    params: EnvParams,
    adj_masks: jnp.ndarray,
    grid_x: jnp.ndarray | None = None,
    grid_y: jnp.ndarray | None = None,
) -> EnvState:
    """
    Apply per-agent Focus actions sequentially via lax.fori_loop + lax.switch.

    Action tensor shape: [A, 5]
      action[0] = Focus         — 0=Pass, 1=Expand, 2=Develop, 3=Research, 4=Mobilize*, 5=Attack*
      action[1] = Target_X      — tile X coordinate (Expand, Develop)
      action[2] = Target_Y      — tile Y coordinate (Expand, Develop)
      action[3] = Diplo_Target  — diplomatic agent ID; also building_type (0–3) when Focus=Develop
      action[4] = Diplo_Action  — diplomatic action (wired in Phase 3)

    *Mobilize and Attack are Pass stubs until Phase 3.

    adj_masks: [A, W, H] bool — precomputed by compute_all_adjacency() BEFORE this call.
      Precomputing outside the loop means:
        1. No convolution inside the switch-branch trace graph (lax.switch traces all branches).
        2. Semantics are "simultaneous resolution" — each agent's adjacency reflects the
           board state at the START of the step, not mid-step after earlier agents expand.
        3. Claims still resolve first-wins via the sequential fori_loop.
    """
    def _body(agent_id: int, carry_state: EnvState) -> EnvState:
        action = actions[agent_id]
        aid = jnp.asarray(agent_id, dtype=jnp.int32)
        adj_mask = adj_masks[agent_id]  # [W, H] bool — no computation here

        focus = jnp.clip(action[0], 0, 5).astype(jnp.int32)
        x = jnp.clip(action[1], 0, params.map_width - 1).astype(jnp.int32)
        y = jnp.clip(action[2], 0, params.map_height - 1).astype(jnp.int32)
        building_type = jnp.clip(action[3], 0, 3).astype(jnp.int32)

        def _pass(s: EnvState) -> EnvState:     return s
        def _expand(s: EnvState) -> EnvState:   return action_expand(s, aid, x, y, adj_mask)
        def _develop(s: EnvState) -> EnvState:  return action_develop(s, aid, x, y, building_type)
        def _research(s: EnvState) -> EnvState: return action_research(s, aid)
        def _mobilize(s: EnvState) -> EnvState: return action_mobilize(s, aid, x, y)
        def _attack(s: EnvState) -> EnvState:
            return action_attack(s, aid, x, y, grid_x, grid_y)

        # Focus → branch index: 0=Pass, 1=Expand, 2=Develop, 3=Research, 4=Mobilize, 5=Attack
        branches = (_pass, _expand, _develop, _research, _mobilize, _attack)
        return jax.lax.switch(focus, branches, carry_state)

    # params.num_agents is a static Python int in Flax struct → safe upper bound for fori_loop.
    return jax.lax.fori_loop(0, params.num_agents, _body, state)


# ==============================================================================
# Economy
# ==============================================================================

def step_economy(
    state: EnvState,
    params: EnvParams,
    agent_arange: jnp.ndarray,
):
    """
    Vectorized economy step — zero Python control flow, jit/vmap/scan safe.

    Returns (new_state, ctrl_mask, harvested) — ctrl_mask is returned so env.step
    can reuse it for rewards and population updates without recomputing ownership.

    Pipeline:
      1. ctrl_mask  = ownership_mask(map_control)                   [A, W, H]
      2. tech_boost = dot(tech_levels, tech_weight_matrix)          [A, 3]
      3. infra_boost = einsum(infra, mults)                         [W, H, G]
      4. pop_scale = (1 + pop_infra_mult * owner_pop)               [W, H, 1]
      5. extracted[a,w,h,g] = ownership * yields * prod_mult[a]     [A, W, H, G]
      6. harvested  = sum_{w,h}(extracted)                           [A, G]
      7. lab_science = einsum(ctrl_mask, lab_infra) * rate           [A]
      8. map depletion: map_yields -= depletion_rate * sum_a(extracted[a])
         (Science yield is 0 in map_yields; Labs generate it directly)
      9. energy -= energy_upkeep   (direct column subtract, no alloc)
    """
    ctrl_mask = ownership_mask(state.map_control, agent_arange)  # [A, W, H]

    tech_boost = compute_tech_boosts(state.agents.tech_levels, params.tech_weight_matrix)  # [A, 3]
    prod_mult = 1.0 + tech_boost[:, 0]  # [A]

    # Infrastructure yield boost: infra_boost[w,h,g] = sum_b( infra[w,h,b] * mults[b,g] )
    infra_boost = jnp.einsum("whb,bg->whg", state.map_infrastructure, params.building_yield_multipliers)

    # Population amplifies infrastructure productivity on occupied tiles.
    owner_pop = jnp.sum(ctrl_mask * state.map_population, axis=0)  # [W, H]
    pop_scale = 1.0 + params.population_infra_multiplier * owner_pop[:, :, None]
    actual_yields = state.map_yields * (1.0 + infra_boost) * pop_scale

    extracted = (
        ctrl_mask[:, :, :, None]
        * actual_yields[None, :, :, :]
        * prod_mult[:, None, None, None]
    )  # [A, W, H, G]

    # Harvest from owned tiles: harvested[a,g] = sum_{w,h}( ctrl[a,w,h] * yields[w,h,g] )
    harvested = jnp.sum(extracted, axis=(1, 2))

    # Non-stationarity: extraction depletes base map yields over time.
    extracted_total = jnp.sum(extracted, axis=0)  # [W, H, G]
    depletion = params.resource_depletion_rate[None, None, :] * extracted_total
    new_map_yields = jnp.maximum(state.map_yields - depletion, 0.0)

    # Science from Laboratory buildings (map_yields[:,:,GOOD_SCIENCE] = 0 everywhere).
    lab_infra = state.map_infrastructure[:, :, BUILDING_LABORATORY]
    lab_science = jnp.einsum("awh,wh->a", ctrl_mask, lab_infra) * SCIENCE_PER_LAB_LEVEL
    harvested = harvested.at[:, GOOD_SCIENCE].add(lab_science)

    # Flat science floor: keeps research reachable early (before Labs are built).
    flat_science = jnp.ones(agent_arange.shape[0], dtype=FLOAT_DTYPE) * BASE_SCIENCE_PER_STEP
    new_science_points = state.agents.science_points + harvested[:, GOOD_SCIENCE] + flat_science

    # Energy upkeep — direct subtract avoids a zero-array allocation.
    new_inventory = state.agents.inventory + harvested
    new_inventory = new_inventory.at[:, GOOD_ENERGY].add(
        -jnp.asarray(params.energy_upkeep, dtype=FLOAT_DTYPE)
    )

    # Influence generation: 0.1 per owned tile per step (territory soft power).
    tiles_owned = jnp.sum(ctrl_mask, axis=(1, 2))  # [A]
    influence_gain = tiles_owned * jnp.asarray(0.1, dtype=FLOAT_DTYPE)
    new_inventory = new_inventory.at[:, GOOD_INFLUENCE].add(influence_gain)

    # Force decay on starvation: forces atrophy 10%/step when post-upkeep Energy ≤ 0.
    is_starving = (new_inventory[:, GOOD_ENERGY] <= 0.0).astype(FLOAT_DTYPE)  # [A]
    force_decay = state.map_forces * 0.1 * is_starving[:, None, None]
    new_forces = jnp.maximum(state.map_forces - force_decay, 0.0)

    new_agents = state.agents.replace(
        inventory=new_inventory,
        science_points=new_science_points,
    )
    return (
        state.replace(
            agents=new_agents,
            map_forces=new_forces,
            map_yields=new_map_yields,
        ),
        ctrl_mask,
        harvested,
    )


def step_population(
    state: EnvState,
    params: EnvParams,
    ctrl_mask: jnp.ndarray,
) -> EnvState:
    """
    Phase 4 population dynamics.

    Population grows from food surplus only when an agent already has population.
    This preserves Phase 0-3 behavior (default reset starts with zero population)
    while enabling explicit population curricula in Phase 4 experiments.
    """
    pop = state.map_population  # [A, W, H]
    total_pop = jnp.sum(pop, axis=(1, 2))

    food_available = state.agents.inventory[:, GOOD_FOOD]
    food_needed = total_pop * params.food_upkeep_per_pop
    food_consumed = jnp.minimum(food_available, food_needed)
    food_surplus = jnp.maximum(food_available - food_needed, 0.0)

    has_population = total_pop > 0.0
    denom = jnp.maximum(total_pop, 1.0)
    growth = jnp.where(
        has_population,
        params.population_growth_rate * (food_surplus / denom),
        0.0,
    )  # [A]

    owned_tiles = jnp.sum(ctrl_mask, axis=(1, 2))
    tile_denom = jnp.maximum(owned_tiles, 1.0)
    growth_per_tile = growth / tile_denom

    pop_delta = ctrl_mask * growth_per_tile[:, None, None]
    new_population = pop + pop_delta

    influence_from_pop = params.influence_per_pop * jnp.sum(new_population, axis=(1, 2))
    new_inventory = state.agents.inventory.at[:, GOOD_FOOD].add(-food_consumed)
    new_inventory = new_inventory.at[:, GOOD_INFLUENCE].add(influence_from_pop)

    return state.replace(
        map_population=new_population,
        agents=state.agents.replace(inventory=new_inventory),
    )


def step_dynamic_world(
    state: EnvState,
    params: EnvParams,
    key: jax.Array,
    agent_arange: jnp.ndarray,
    hazard_map: jnp.ndarray | None = None,
) -> EnvState:
    """
    Phase 6/7 dynamic world layer: stochastic events + NPC pressure + compact
    advanced systems (chains, factions, hazards, slippage, intel uncertainty).

    Design goals:
      - Pure array math (jit/vmap safe; no Python loops).
      - Compact state footprint (single threat map + lightweight event metadata).
      - Emergent pressure: frontier spawn, diffusion, suppression by forces,
        attrition on forces/population, and occasional macro events.

    world_shocks encoding (float32[8]):
      [0] event_id
      [1] event_active(0/1)
      [2] mean_npc_threat
      [3] peak_npc_threat
            [4] event_chain_depth
            [5] raider_faction_share
            [6] market_stress
            [7] mean_hazard_pressure
    """
    if hazard_map is None:
        hazard_map = jnp.zeros_like(state.npc_threat_map)
    assert hazard_map is not None
    hazard_field = jnp.asarray(hazard_map, dtype=FLOAT_DTYPE)

    (
        key_trigger,
        key_kind,
        key_spawn,
        key_amount,
        key_chain,
        key_chain_kind,
        key_noise,
        key_forecast,
        key_intel,
    ) = jax.random.split(key, 9)

    ramp_steps = jnp.maximum(jnp.asarray(params.curriculum_ramp_steps, dtype=FLOAT_DTYPE), 1.0)
    curriculum = jnp.where(
        params.dynamic_curriculum > 0.0,
        jnp.clip((state.step.astype(FLOAT_DTYPE) + 1.0) / ramp_steps, 0.0, 1.0),
        jnp.asarray(1.0, dtype=FLOAT_DTYPE),
    )

    chain_template_logits = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -2.0, -1.0, -2.0, 1.5, -1.5],
            [0.0, -1.2, -2.0, -0.4, -1.0, 1.2],
            [0.0, -1.5, 1.0, -2.0, -0.8, -0.5],
            [0.0, 1.2, -1.2, -1.0, -2.0, 0.4],
            [0.0, -0.8, 0.2, 1.0, -1.0, -2.0],
        ],
        dtype=FLOAT_DTYPE,
    )

    cooldowns_decayed = jnp.maximum(state.event_cooldowns - 1.0, 0.0)
    allowed_events = cooldowns_decayed[1:] <= 0.0
    any_allowed = jnp.any(allowed_events)

    base_event_chance = jnp.clip(params.random_event_chance * curriculum, 0.0, 1.0)
    base_trigger = (jax.random.uniform(key_trigger, (), dtype=FLOAT_DTYPE) < base_event_chance) & any_allowed
    base_logits = jnp.where(
        allowed_events,
        jnp.zeros_like(cooldowns_decayed[1:]),
        jnp.full_like(cooldowns_decayed[1:], -1e9),
    )
    sampled_base = (1 + jax.random.categorical(key_kind, base_logits, axis=-1)).astype(jnp.int32)

    prev_event = jnp.clip(state.world_shocks[0].astype(jnp.int32), 0, 5)
    prev_active = state.world_shocks[1] > 0.5
    chain_gate = (params.enable_event_chains > 0.0) & prev_active
    chain_roll = jax.random.uniform(key_chain, (), dtype=FLOAT_DTYPE)
    chain_trigger = chain_gate & (chain_roll < jnp.clip(params.event_chain_chance * curriculum, 0.0, 1.0))

    chain_logits = chain_template_logits[prev_event, 1:]
    chain_logits = jnp.where(allowed_events, chain_logits, jnp.full_like(chain_logits, -1e9))
    chain_valid = jnp.any(chain_logits > -1e8)
    sampled_chain = (1 + jax.random.categorical(key_chain_kind, chain_logits, axis=-1)).astype(jnp.int32)
    chain_active = chain_trigger & chain_valid

    event_active = chain_active | base_trigger
    event_id = jnp.where(
        chain_active,
        sampled_chain,
        jnp.where(base_trigger, sampled_base, jnp.int32(EVENT_NONE)),
    )
    event_active_f = event_active.astype(FLOAT_DTYPE)
    chain_depth = jnp.where(
        event_active,
        jnp.where(chain_active, state.world_shocks[4] + 1.0, 1.0),
        0.0,
    )

    # Event lookup tables (index by event_id).
    energy_penalty_table = jnp.asarray(
        [0.0, params.event_energy_penalty, 0.0, 0.0, 0.0, 0.0],
        dtype=FLOAT_DTYPE,
    )
    material_bonus_table = jnp.asarray(
        [0.0, 0.0, 2.0, 0.0, 0.0, params.event_material_bonus],
        dtype=FLOAT_DTYPE,
    )
    migration_bonus_table = jnp.asarray(
        [0.0, 0.0, 0.0, params.event_migration_boost, 0.0, 0.0],
        dtype=FLOAT_DTYPE,
    )
    # NPC spawning is intentionally event-gated to keep the hot path lean.
    raid_multiplier_table = jnp.asarray([0.0, 0.0, 0.0, 0.0, 1.8, 0.0], dtype=FLOAT_DTYPE)

    event_energy_penalty = energy_penalty_table[event_id] * event_active_f
    event_material_bonus = material_bonus_table[event_id] * event_active_f
    event_migration_bonus = migration_bonus_table[event_id] * event_active_f
    event_raid_mult = raid_multiplier_table[event_id] * event_active_f

    default_factors = jnp.asarray([[0.65, 0.35], [0.35, 0.65]], dtype=FLOAT_DTYPE)
    factors_prev = state.npc_faction_factors
    target_factors = jnp.asarray(
        [
            [
                jnp.clip(
                    params.npc_raider_weight
                    + 0.25 * (event_id == jnp.int32(EVENT_RAIDER_SURGE)).astype(FLOAT_DTYPE),
                    0.05,
                    0.95,
                ),
                0.35 + 0.20 * (event_id == jnp.int32(EVENT_SOLAR_STORM)).astype(FLOAT_DTYPE),
            ],
            [
                0.35 + 0.20 * (event_id == jnp.int32(EVENT_RESOURCE_BOOM)).astype(FLOAT_DTYPE),
                jnp.clip(
                    1.0 - params.npc_raider_weight
                    + 0.20 * (event_id == jnp.int32(EVENT_MIGRATION_WAVE)).astype(FLOAT_DTYPE),
                    0.05,
                    0.95,
                ),
            ],
        ],
        dtype=FLOAT_DTYPE,
    )

    factors_next = jax.lax.cond(
        params.enable_npc_factions > 0.0,
        lambda _: jnp.clip(0.85 * factors_prev + 0.15 * target_factors, 0.05, 1.25),
        lambda _: default_factors,
        operand=None,
    )

    raider_mix = factors_next[0, 0] / jnp.maximum(jnp.sum(factors_next[0]), 1e-6)
    raider_share = jnp.where(
        params.enable_npc_factions > 0.0,
        jnp.clip(raider_mix, 0.05, 0.95),
        1.0,
    )
    nomad_share = 1.0 - raider_share

    threat_prev = state.npc_threat_map
    npc_update_needed = (event_raid_mult > 0.0) | jnp.any(threat_prev > 0.0)

    needs_ctrl_mask = (
        npc_update_needed
        | (event_material_bonus > 0.0)
        | (event_migration_bonus > 0.0)
        | (params.enable_npc_diplomacy > 0.0)
        | (params.enable_hazards > 0.0)
    )

    def _compute_ctrl(_):
        ctrl = ownership_mask(state.map_control, agent_arange)
        tiles = jnp.sum(ctrl, axis=(1, 2))
        return ctrl, tiles

    def _empty_ctrl(_):
        zero_ctrl = jnp.zeros_like(state.map_forces)
        zero_tiles = jnp.zeros((agent_arange.shape[0],), dtype=FLOAT_DTYPE)
        return zero_ctrl, zero_tiles

    ctrl_mask, owned_tiles = jax.lax.cond(
        needs_ctrl_mask,
        _compute_ctrl,
        _empty_ctrl,
        operand=None,
    )

    def _npc_active_branch(_):
        def _spawn_from_raider_event(_):
            # Frontier-biased NPC spawn: pressure appears where empires meet unowned space.
            owned_any = state.map_control >= jnp.int8(0)
            unowned = state.map_control == jnp.int8(-1)
            frontier = _adjacent_4n(owned_any) & unowned
            frontier = jnp.where(jnp.any(frontier), frontier, unowned)
            hazard_bias = 1.0 + jnp.where(
                params.enable_hazards > 0.0,
                params.hazard_spawn_bias * hazard_field,
                0.0,
            )
            frontier_f = frontier.astype(FLOAT_DTYPE) * hazard_bias

            spawn_prob = jnp.clip(params.npc_spawn_rate * event_raid_mult * frontier_f, 0.0, 1.0)
            spawn_roll = jax.random.uniform(key_spawn, state.npc_threat_map.shape, dtype=FLOAT_DTYPE)
            spawn_mag = 0.5 + 1.5 * jax.random.uniform(
                key_amount, state.npc_threat_map.shape, dtype=FLOAT_DTYPE
            )
            return jnp.where(spawn_roll < spawn_prob, spawn_mag, 0.0)

        spawned_threat = jax.lax.cond(
            event_raid_mult > 0.0,
            _spawn_from_raider_event,
            lambda _: jnp.zeros_like(threat_prev),
            operand=None,
        )

        # Threat evolution: diffuse + decay + spawn, then suppress by military presence.
        threat_next = _smooth_4n(threat_prev) * (1.0 - params.npc_decay) + spawned_threat
        total_forces = jnp.sum(state.map_forces, axis=0)
        threat_next = jnp.maximum(threat_next - params.npc_suppression_rate * total_forces, 0.0)

        def _faction_pressures(_):
            basis = jnp.stack([threat_next, hazard_field], axis=0)
            faction_raw = jnp.einsum("fr,rwh->fwh", factors_next, basis)
            normalizer = jnp.maximum(jnp.sum(faction_raw, axis=0), 1e-6)
            r = threat_next * (faction_raw[0] / normalizer)
            n = threat_next * (faction_raw[1] / normalizer)
            return r, n

        def _single_faction(_):
            return threat_next, jnp.zeros_like(threat_next)

        raider_pressure, nomad_pressure = jax.lax.cond(
            params.enable_npc_factions > 0.0,
            _faction_pressures,
            _single_faction,
            operand=None,
        )

        # NPC pressure damages forces proportionally on contested tiles.
        forces = state.map_forces
        npc_force_damage = params.npc_force_damage_rate * (raider_pressure + 0.35 * nomad_pressure)

        def _apply_force_damage(f: jnp.ndarray) -> jnp.ndarray:
            force_total = jnp.sum(f, axis=0)
            force_share = f / jnp.maximum(force_total[None, :, :], 1e-6)
            return jnp.maximum(f - force_share * npc_force_damage[None, :, :], 0.0)

        new_forces = jax.lax.cond(
            jnp.any(forces > 0.0),
            _apply_force_damage,
            lambda f: f,
            forces,
        )

        # Population impact from NPC pressure.
        population = state.map_population
        npc_pop_damage = params.npc_population_damage_rate * (0.35 * raider_pressure + nomad_pressure)

        def _apply_population_damage(p: jnp.ndarray) -> jnp.ndarray:
            pop_total = jnp.sum(p, axis=0)
            pop_share = p / jnp.maximum(pop_total[None, :, :], 1e-6)
            return jnp.maximum(p - pop_share * npc_pop_damage[None, :, :], 0.0)

        pop_after_damage = jax.lax.cond(
            jnp.any(population > 0.0),
            _apply_population_damage,
            lambda p: p,
            population,
        )

        suppressed = jnp.maximum(threat_prev - threat_next, 0.0)
        stabilization_loot = 0.05 * jnp.einsum("awh,wh->a", ctrl_mask, suppressed)
        local_border_threat = jnp.einsum("awh,wh->a", ctrl_mask, threat_next) / jnp.maximum(owned_tiles, 1.0)
        return threat_next, new_forces, pop_after_damage, stabilization_loot, local_border_threat

    def _npc_inactive_branch(_):
        zero_agent = jnp.zeros((agent_arange.shape[0],), dtype=FLOAT_DTYPE)
        return threat_prev, state.map_forces, state.map_population, zero_agent, zero_agent

    threat_next, new_forces, pop_after_damage, stabilization_loot, local_border_threat = jax.lax.cond(
        npc_update_needed,
        _npc_active_branch,
        _npc_inactive_branch,
        operand=None,
    )

    migration_gain = event_migration_bonus * ctrl_mask / jnp.maximum(owned_tiles[:, None, None], 1.0)
    nomad_settlement = (
        0.02
        * nomad_share
        * ctrl_mask
        * threat_next[None, :, :]
        / jnp.maximum(owned_tiles[:, None, None], 1.0)
    )
    new_population = pop_after_damage + migration_gain + nomad_settlement

    hazard_strength = (
        params.hazard_damage_scale
        * curriculum
        * jnp.where(params.enable_hazards > 0.0, 1.0, 0.0)
    )

    def _apply_hazards(_):
        hazard_pressure = hazard_field * (0.35 + 0.65 * event_active_f)
        force_hit = hazard_strength * hazard_pressure
        pop_hit = 0.5 * hazard_strength * hazard_pressure

        forces_h = jnp.maximum(
            new_forces - force_hit[None, :, :] * (new_forces > 0.0).astype(FLOAT_DTYPE),
            0.0,
        )
        pop_h = jnp.maximum(
            new_population - pop_hit[None, :, :] * (new_population > 0.0).astype(FLOAT_DTYPE),
            0.0,
        )
        return forces_h, pop_h, hazard_pressure

    def _skip_hazards(_):
        return new_forces, new_population, jnp.zeros_like(hazard_field)

    hazards_needed = (hazard_strength > 0.0) & (jnp.any(new_forces > 0.0) | jnp.any(new_population > 0.0))
    new_forces, new_population, hazard_pressure = jax.lax.cond(
        hazards_needed,
        _apply_hazards,
        _skip_hazards,
        operand=None,
    )

    # Rewards for stabilizing dangerous regions + event bonuses/costs.
    has_territory = (owned_tiles > 0.0).astype(FLOAT_DTYPE)

    new_inventory = state.agents.inventory
    new_inventory = new_inventory.at[:, GOOD_ENERGY].add(-event_energy_penalty)
    new_inventory = new_inventory.at[:, GOOD_MATERIALS].add(
        has_territory * event_material_bonus + stabilization_loot
    )

    # Event-driven market shocks couple world events to AMM state.
    mean_threat = jnp.mean(threat_next)
    mean_hazard_pressure = jnp.mean(hazard_pressure)
    market_volatility = (
        params.market_shock_scale
        * event_active_f
        * curriculum
        * (1.0 + mean_threat)
    )

    price_delta_table = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.35, 0.05, 0.02, 0.12, 0.08, 0.02],
            [-0.05, -0.25, -0.03, -0.04, -0.18, -0.02],
            [0.02, 0.04, -0.02, 0.30, 0.00, 0.10],
            [0.20, 0.18, 0.05, 0.12, 0.10, 0.04],
            [-0.02, -0.12, -0.08, -0.04, -0.25, 0.02],
        ],
        dtype=FLOAT_DTYPE,
    )
    liquidity_delta_table = jnp.asarray(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.15, -0.06, -0.02, -0.10, -0.08, -0.02],
            [0.05, 0.20, 0.02, 0.05, 0.16, 0.01],
            [0.02, -0.03, 0.00, -0.12, 0.00, -0.04],
            [-0.08, -0.10, -0.02, -0.06, -0.06, -0.02],
            [0.02, 0.08, 0.03, 0.02, 0.22, 0.02],
        ],
        dtype=FLOAT_DTYPE,
    )

    def _apply_market(_):
        delta_p = market_volatility * price_delta_table[event_id]
        delta_l = market_volatility * liquidity_delta_table[event_id]
        prices = jnp.clip(state.amm_prices * (1.0 + delta_p), 0.2, 5.0)
        liquidity = jnp.clip(state.amm_liquidity * (1.0 + delta_l), 100.0, 5000.0)
        stress = jnp.mean(jnp.abs(prices - state.amm_prices))
        return prices, liquidity, stress

    def _skip_market(_):
        return state.amm_prices, state.amm_liquidity, jnp.asarray(0.0, dtype=FLOAT_DTYPE)

    new_prices, new_liquidity, market_event_stress = jax.lax.cond(
        params.enable_market_shocks > 0.0,
        _apply_market,
        _skip_market,
        operand=None,
    )

    # Trade-route disruption couples map chokepoints and world instability to AMM slippage.
    ctrl = state.map_control
    owned = ctrl >= jnp.int8(0)
    edge_x_owned = owned[1:, :] | owned[:-1, :]
    edge_y_owned = owned[:, 1:] | owned[:, :-1]
    edge_x_diff = (ctrl[1:, :] != ctrl[:-1, :]) & edge_x_owned
    edge_y_diff = (ctrl[:, 1:] != ctrl[:, :-1]) & edge_y_owned
    contested_edges = jnp.sum(edge_x_diff.astype(FLOAT_DTYPE)) + jnp.sum(edge_y_diff.astype(FLOAT_DTYPE))
    edge_norm = jnp.maximum(
        jnp.sum(edge_x_owned.astype(FLOAT_DTYPE)) + jnp.sum(edge_y_owned.astype(FLOAT_DTYPE)),
        1.0,
    )
    chokepoint_density = contested_edges / edge_norm
    route_disruption = (
        jnp.where(params.enable_trade_route_disruption > 0.0, 1.0, 0.0)
        * params.trade_route_slippage_scale
        * chokepoint_density
        * (0.5 + mean_threat + mean_hazard_pressure)
    )

    def _apply_route_slippage(_):
        sensitivity = jnp.asarray([0.9, 1.0, 0.6, 0.8, 1.2, 0.4], dtype=FLOAT_DTYPE)
        slip = jnp.clip(route_disruption, 0.0, 0.6)
        prices = jnp.clip(new_prices * (1.0 + slip * sensitivity), 0.2, 5.0)
        liquidity = jnp.clip(new_liquidity * (1.0 - 0.5 * slip * sensitivity), 100.0, 5000.0)
        stress = jnp.mean(jnp.abs(prices - new_prices))
        return prices, liquidity, stress

    def _skip_route_slippage(_):
        return new_prices, new_liquidity, jnp.asarray(0.0, dtype=FLOAT_DTYPE)

    new_prices, new_liquidity, route_stress = jax.lax.cond(
        params.enable_trade_route_disruption > 0.0,
        _apply_route_slippage,
        _skip_route_slippage,
        operand=None,
    )
    market_stress = market_event_stress + route_stress

    # Soft diplomacy nudges: agents under shared high threat drift to truce/alliance.
    def _apply_npc_diplomacy(stance: jnp.ndarray) -> jnp.ndarray:
        threshold = params.npc_diplomacy_threat_threshold * jnp.maximum(curriculum, 0.2)
        high_threat = local_border_threat >= threshold
        pair = high_threat[:, None] & high_threat[None, :]
        pair = pair & (~jnp.eye(agent_arange.shape[0], dtype=jnp.bool_))

        ceasefire = pair & (stance < 0)
        allied = pair & (stance >= 0)
        s = jnp.where(ceasefire, jnp.int8(0), stance)
        s = jnp.where(allied, jnp.int8(1), s)
        return s

    new_stance = jax.lax.cond(
        params.enable_npc_diplomacy > 0.0,
        _apply_npc_diplomacy,
        lambda s: s,
        state.diplomatic_stance,
    )

    # Router channels expose dynamic world context to auxiliary policies/wrappers.
    threat_trend = mean_threat - state.world_shocks[2]
    tech_boost = compute_tech_boosts(state.agents.tech_levels, params.tech_weight_matrix)
    scouting_density = jnp.sum(new_forces, axis=(1, 2)) / jnp.maximum(owned_tiles, 1.0)
    scouting_power = jnp.log1p(jnp.maximum(scouting_density, 0.0)) + jnp.maximum(tech_boost[:, 2], 0.0)
    base_uncertainty = params.intel_noise_scale * curriculum / (1.0 + scouting_power)

    ablation_mode = jnp.clip(jnp.round(params.intel_ablation_mode), 0.0, 2.0).astype(jnp.int32)
    blind_uncertainty = jnp.ones_like(base_uncertainty) * (params.intel_noise_scale * 2.0 + 0.05)
    oracle_uncertainty = jnp.zeros_like(base_uncertainty)
    intel_uncertainty = jnp.where(
        ablation_mode == 1,
        blind_uncertainty,
        jnp.where(ablation_mode == 2, oracle_uncertainty, base_uncertainty),
    )
    intel_uncertainty = intel_uncertainty * jnp.where(params.enable_intel_noise > 0.0, 1.0, 0.0)

    intel_noise = intel_uncertainty * jax.random.normal(
        key_intel,
        (agent_arange.shape[0],),
        dtype=FLOAT_DTYPE,
    )
    intel_local_threat = jnp.maximum(local_border_threat + intel_noise, 0.0)

    next_logits = chain_template_logits[event_id, 1:]
    next_probs = jax.nn.softmax(next_logits)
    expected_next_event = jnp.sum(next_probs * jnp.arange(1, 6, dtype=FLOAT_DTYPE))
    forecast_noise = jnp.mean(intel_uncertainty) * jax.random.normal(key_forecast, (), dtype=FLOAT_DTYPE)
    event_forecast = jnp.clip(expected_next_event + forecast_noise, 0.0, 5.0)

    hazard_exposure = jnp.einsum("awh,wh->a", ctrl_mask, hazard_field) / jnp.maximum(owned_tiles, 1.0)

    router = state.router_signals
    router = router.at[:, 0].set(local_border_threat)
    router = router.at[:, 1].set(mean_threat)
    router = router.at[:, 2].set(event_id.astype(FLOAT_DTYPE))
    router = router.at[:, 3].set(event_active_f)
    router = router.at[:, 4].set(intel_local_threat)
    router = router.at[:, 5].set(event_forecast)
    router = router.at[:, 6].set(market_stress + threat_trend + jnp.mean(intel_uncertainty))
    router = router.at[:, 7].set(hazard_exposure + route_disruption)

    cooldown_steps = params.event_cooldown_steps

    def _set_event_cooldown(cooldowns: jnp.ndarray) -> jnp.ndarray:
        return cooldowns.at[event_id].set(cooldown_steps[event_id])

    cooldowns_next = jax.lax.cond(
        event_active,
        _set_event_cooldown,
        lambda c: c,
        cooldowns_decayed,
    )

    ring_size = state.event_ring_buffer.shape[0]
    ring_index = state.event_ring_index % ring_size
    ring_entry = jnp.array(
        [
            state.step.astype(FLOAT_DTYPE) + 1.0,
            event_id.astype(FLOAT_DTYPE),
            chain_depth,
            market_stress,
        ],
        dtype=FLOAT_DTYPE,
    )

    def _write_ring(buffer: jnp.ndarray) -> jnp.ndarray:
        return buffer.at[ring_index].set(ring_entry)

    ring_next = jax.lax.cond(
        event_active,
        _write_ring,
        lambda b: b,
        state.event_ring_buffer,
    )
    ring_index_next = jnp.where(
        event_active,
        (ring_index + 1) % ring_size,
        ring_index,
    ).astype(jnp.int32)

    world_shocks = jnp.array(
        [
            event_id.astype(FLOAT_DTYPE),
            event_active_f,
            mean_threat,
            jnp.max(threat_next),
            chain_depth,
            raider_share,
            market_stress,
            mean_hazard_pressure,
        ],
        dtype=FLOAT_DTYPE,
    )

    return state.replace(
        map_forces=new_forces,
        map_population=new_population,
        npc_threat_map=threat_next,
        npc_faction_factors=factors_next,
        event_cooldowns=cooldowns_next,
        event_ring_buffer=ring_next,
        event_ring_index=ring_index_next,
        amm_prices=new_prices,
        amm_liquidity=new_liquidity,
        diplomatic_stance=new_stance,
        agents=state.agents.replace(inventory=new_inventory),
        router_signals=router,
        world_shocks=world_shocks,
    )


# ==============================================================================
# Combat (Phase 3)
# ==============================================================================

def step_combat(
    state: EnvState,
    params: EnvParams,
    agent_arange: jnp.ndarray,
) -> EnvState:
    """
    Lanchester-attrition combat step — fully vectorised, no Python control flow.

    Pipeline:
      1. Build hostility matrix H[i,j] = 1.0 if diplomatic_stance[i,j] == -1 (War).
      2. Compute effective forces with tech multiplier (tech_weight_matrix[:, 1] = combat col).
      3. Damage received by agent i at tile (w,h) = Σ_j eff_forces[j,w,h] * H[i,j]
      4. Attrite: new_forces = max(forces - damage * base_attrition_rate, 0).
      5. Territory resolution (branchless):
           a. Defender (owner) wiped on their tile → tile becomes unowned.
           b. Solo occupier on unowned tile claims it.

    Allied agents (stance == +1) and neutral agents (stance == 0) contribute 0 to
    the hostility matrix, so they deal no damage to each other.
    """
    # --- 1. Hostility matrix [A, A] float32 -----------------------------------
    hostility = (state.diplomatic_stance == jnp.int8(-1)).astype(FLOAT_DTYPE)  # [A, A]

    # --- 2. Effective forces with combat tech boost ---------------------------
    # tech_weight_matrix[:, 1] selects the "combat" stat column [T] → dot → [A]
    combat_tech = compute_tech_boosts(state.agents.tech_levels, params.tech_weight_matrix)[:, 1]
    eff_forces = state.map_forces * (1.0 + combat_tech[:, None, None])               # [A, W, H]

    # --- 3. Damage[i,w,h] = Σ_j( eff_forces[j,w,h] * hostility[i,j] ) --------
    damage = jnp.einsum("jwh,ij->iwh", eff_forces, hostility)  # [A, W, H]

    # --- 4. Attrition ---------------------------------------------------------
    new_forces = jnp.maximum(
        state.map_forces - damage * jnp.asarray(params.base_attrition_rate, dtype=FLOAT_DTYPE),
        0.0,
    )  # [A, W, H]

    # --- 5a. Defender wiped → tile becomes unowned ----------------------------
    # ctrl_float[a,w,h] = 1.0 iff agent a owns tile (w,h).
    ctrl_float = (
        state.map_control[None, :, :] == agent_arange[:, None, None]
    ).astype(FLOAT_DTYPE)                                           # [A, W, H]

    # owner_forces[w,h] = owner's forces on that tile before/after combat.
    # Ownership only changes on defender wipe if a defender was actually present.
    owner_forces_prev = jnp.sum(ctrl_float * state.map_forces, axis=0)  # [W, H]
    owner_forces = jnp.sum(ctrl_float * new_forces, axis=0)             # [W, H]

    is_owned = (state.map_control >= jnp.int8(0))                 # [W, H] bool
    defender_lost = is_owned & (owner_forces_prev > 0.0) & (owner_forces == 0.0)

    new_control = jnp.where(defender_lost, jnp.int8(-1), state.map_control)  # [W, H]

    # --- 5b. Solo occupier claims unowned tile --------------------------------
    still_unowned = (new_control == jnp.int8(-1))                  # [W, H] bool
    n_occupiers = jnp.sum(new_forces > 0.0, axis=0)               # [W, H] int32
    solo = still_unowned & (n_occupiers == 1)                      # [W, H] bool
    # argmax over axis=0 gives the sole occupier's index (safe because n_occupiers==1).
    occupier_id = jnp.argmax(new_forces, axis=0).astype(jnp.int8)  # [W, H] int8

    new_control = jnp.where(solo, occupier_id, new_control)       # [W, H]

    return state.replace(map_forces=new_forces, map_control=new_control)


# ==============================================================================
# Rewards & termination
# ==============================================================================

def compute_composite_rewards(
    state: EnvState,
    ctrl_mask: jnp.ndarray,
    done_all: jnp.ndarray,
    reward_weights: jnp.ndarray,
) -> jnp.ndarray:
    """
    Phase 5 composite reward with logarithmic marginal utility.

    reward[a] = w[0] * log(1 + materials[a])
              + w[1] * log(1 + science_points[a])
              + w[2] * log(1 + total_population[a])
              + w[3] * territory_fraction[a]      (tiles_owned / W*H)
              + w[4] * survival_bonus             (1.0 while alive, 0.0 on termination)

    Args:
        state:          EnvState after economy/combat updates.
        ctrl_mask:      [A, W, H] — ownership mask (reused from step_economy, no recompute)
        done_all:       scalar bool — episode termination flag
        reward_weights: [5] — from EnvParams.reward_weights
    """
    total_tiles = ctrl_mask.shape[1] * ctrl_mask.shape[2]           # W*H (static)
    territory = jnp.sum(ctrl_mask, axis=(1, 2)) / total_tiles        # [A]
    survival = 1.0 - done_all.astype(FLOAT_DTYPE)                    # scalar, broadcasts
    total_population = jnp.sum(state.map_population, axis=(1, 2))     # [A]

    mats_utility = jnp.log1p(jnp.maximum(state.agents.inventory[:, GOOD_MATERIALS], 0.0))
    sci_utility = jnp.log1p(jnp.maximum(state.agents.science_points, 0.0))
    pop_utility = jnp.log1p(jnp.maximum(total_population, 0.0))

    return (
        reward_weights[RW_MATERIALS] * mats_utility
        + reward_weights[RW_SCIENCE] * sci_utility
        + reward_weights[RW_POPULATION] * pop_utility
        + reward_weights[RW_TERRITORY] * territory
        + reward_weights[RW_SURVIVAL] * survival
    )  # [A]


def compute_dones(state: EnvState, params: EnvParams):
    """
    Branchless termination check — jit/vmap/scan safe.

    Per-agent done: step >= max_steps  OR  energy <= 0 (starvation).
    __all__:        step limit hit      OR  any agent starved.
    """
    step_done = state.step >= params.max_steps
    starved = state.agents.inventory[:, GOOD_ENERGY] <= 0.0
    agent_done = jnp.logical_or(step_done, starved)
    done_all = jnp.logical_or(step_done, jnp.any(starved))
    return agent_done, done_all
