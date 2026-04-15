# 🌍 JaxWrld-v1: Master Research & Engineering Roadmap

## 🧠 The Concept
JaxWrld is a fully vectorized, multi-agent grand strategy environment built purely in JAX. It condenses the complex mechanics of 4X games (like *Stellaris* or *Civilization*) into a dense, branchless tensor space optimized for Reinforcement Learning. 

Rather than relying on CPU-bound, object-oriented simulation, JaxWrld represents the world as a strict mathematical pipeline. Agents navigate a localized "Fog of War" on a 16×16 spatial grid, managing a highly constrained 6-resource economy: *Energy, Materials, Science, Food, Rare Elements, and Influence*. 

By utilizing asymmetric resource generation and an Automated Market Maker (AMM), the environment structurally forces agents into non-zero-sum interactions. This creates a dense reward landscape that naturally elicits emergent, long-horizon behaviors—such as arms races, resource cartels, proxy wars, and betrayals—capable of being bridged to an LLM-driven semantic diplomacy router.

---

## 🎯 The Core Goals
1. **The Engineering Goal:** Prove that complex, multi-agent grand strategy can be simulated at thousands of steps per second entirely on local consumer hardware (16GB VRAM) by eliminating variable-length arrays, `for` loops, and CPU-to-GPU memory bottlenecks.
2. **The Research Goal:** Solve the RL credit assignment problem inherent in complex strategy games by aggressively compressing the economic state space, allowing Proximal Policy Optimization (PPO) to learn sophisticated trade and combat policies without requiring massive cloud compute budgets.
3. **The Professional Goal:** Ship a production-grade portfolio piece that conforms to the JaxMARL API, demonstrating mastery of hardware-aware JAX vectorization, curriculum design, and multi-agent systems to top-tier AI labs.

---

## 🏗️ Architecture Overview

### The Separation of State from Parameters
The foundational design pattern: **immutable math lives in `EnvParams`, mutable world lives in `EnvState`**.

| Layer | Dataclass | What It Holds | Copies Per `vmap` |
|-------|-----------|---------------|-------------------|
| Rules | `EnvParams` | `building_yield_multipliers`, `tech_weight_matrix`, `resource_depletion_rate`, `dependency_thresholds`, `resource_id_properties`, `qol_penalty_rate` | **1** (shared) |
| World | `EnvState` | `agents: AgentState`, `map_*` tensors, `map_resource_ids`, `amm_*`, `diplomatic_stance`, `world_shocks` | **N** (one per env) |
| Agent | `AgentState` | `inventory`, `cash`, `tech_levels`, `science_points` | Nested inside `EnvState` |

### The 6-Resource Economy

| Index | Resource | Role | Tradable on AMM? | Generation |
|-------|----------|------|-------------------|------------|
| 0 | **Energy** | Survival & Upkeep. 0 → starvation/force decay | ✅ | Uniform across map |
| 1 | **Materials** | Expansion capital. Buildings & military | ✅ | Moderate clustering |
| 2 | **Science** | Tech progression. Cannot be bought | ❌ (treaty-shareable) | From specific buildings |
| 3 | **Food** | Population growth multiplier | ✅ | Clustered NORTH |
| 4 | **Rare Elements** | Late-game tech & advanced military | ✅ | Clustered SOUTH |
| 5 | **Influence** | Diplomatic currency. War/treaties/AMM tax | ❌ | From population & buildings |

> The asymmetric Food↔Rare Elements gradient across the N↔S axis is the primary conflict driver. Agents spawning near Food must trade with or conquer agents near Rare Elements.

### The Action Space (Multi-Discrete)
Each agent outputs a single `int32[5]` vector per timestep:

```
action = [Focus, Target_X, Target_Y, Diplo_Target, Diplo_Action]
```

| Index | Name | Size | Values |
|-------|------|------|--------|
| 0 | `Focus` | 6 | 0=Pass, 1=Expand, 2=Develop, 3=Research, 4=Mobilize, 5=Attack |
| 1 | `Target_X` | 16 | X coordinate on the grid |
| 2 | `Target_Y` | 16 | Y coordinate on the grid |
| 3 | `Diplo_Target` | `num_agents` | Which agent to target diplomatically |
| 4 | `Diplo_Action` | 4 | 0=None, 1=Offer Trade, 2=Declare War, 3=Propose Treaty |

### Observation (Partial Observability via Fog of War)
Each agent sees **only** what its territory and forces can detect.

**Pipeline:**
1. Build `vision_sources` from `map_control` + `map_forces` → boolean `[W, H]`
2. Convolve with 3×3 kernel via `jax.scipy.signal.convolve2d` → inflated vision mask
3. Multiply global `map_yields` and enemy `map_forces` by this mask → zeros outside vision
4. Concatenate masked map data + own `AgentState` → flatten to `float32[obs_dim]`

### Core Math Functions

**Production** (Hadamard products + einsum):
```
infra_boost = dot(map_infrastructure, building_yield_multipliers)    # [W,H,G]
actual_yields = map_yields * (1.0 + infra_boost) * shock_modifier   # [W,H,G]
agent_incomes = einsum('awh,whg->ag', control_mask, actual_yields)  # [A,G]
```

**Combat** (Lanchester attrition):
```
combat_tech = dot(tech_levels, tech_weight_matrix)[:, 1]            # [A]
effective_forces = map_forces * (1.0 + combat_tech[:, None, None])  # [A,W,H]
hostility_mask = where(diplomatic_stance == -1, 1.0, 0.0)          # [A,A]
incoming_damage = einsum('jwh,ij->iwh', effective_forces, hostility) # [A,W,H]
new_forces = max(forces - damage * attrition_rate, 0.0)
```

**AMM (Constant-Product Bonding Curve):**
```
# Agent buys qty of good g:
new_liquidity_g = amm_liquidity[g] - qty
cost = (amm_liquidity[g] * amm_prices[g]) / new_liquidity_g - amm_prices[g]
# Price rises as liquidity drops (x * y = k model)
```

### Complexity Compression: EU-Level Depth Without VRAM Explosion

The secret to achieving *Stellaris/EU5*-level strategic depth on a 4060 Ti is to decouple **Mechanical Complexity** (tensor channels) from **Semantic Complexity** (how those tensors are interpreted). We use 4 mathematical shortcuts:

| Complex Feature | Traditional Way (Slow) | JaxWrld Way (Fast) |
| :--- | :--- | :--- |
| **Unique Materials** | 50 Resource Channels | 1 `resource_id` Channel + Lookup Table in `EnvParams` |
| **Unique Buildings** | 50 Building Types | 4 Classes + Sigmoid Dependency Scalars |
| **Pop Tiers** | Individual Pop Objects | Scalar QoL Penalty on the Pop Tensor |
| **Trade Depth** | Complex P2P AI | Logarithmic Utility + AMM |

#### 1. Recursive Production (Dependency Scalars)
Buildings don't just multiply yields — they have **input requirements** gated by a sigmoid.
```
production = (base_yield × building_level) · σ(inventory[required_good] − threshold)
```
If an agent runs out of Rare Elements, their Laboratory's Science output drops to near-zero. The agent learns: *"I need that Purple Resource or my Science buildings shut down."* This replaces 50 unique building types with 4 building classes + a `dependency_matrix` in `EnvParams`.

**New `EnvParams` field:**
```python
# Shape: [num_building_types, num_goods] — threshold of required good per building
# e.g., Laboratory (ch 2) requires 5.0 Rare Elements to operate at full efficiency
dependency_thresholds: jnp.ndarray  # [B, G]
```

#### 2. Population Tiers (QoL Penalty)
Instead of modeling individual citizen tiers, we compute a scalar "Quality of Life" index:
```
QoL = tanh(inventory[Food] / pop_count + inventory[Rare] / pop_count)
stability_penalty = population × (1 − QoL)
```
High population without luxury goods (Food, Rare Elements) causes a stability penalty that drains Influence and Energy. This gives the agent the "pressure" of a complex society without any new tensor channels.

#### 3. Ghost Resources (Resource ID Embedding)
Instead of 20 material channels (Iron, Copper, Silk, Spices...), each tile has a single extra `resource_id` field:
```
map_resource_ids: [W, H] → int8  (0 = generic, 1–N = specialty types)
```
A static lookup table in `EnvParams` maps IDs to AMM price multipliers and tech requirements:
```python
# Shape: [num_resource_subtypes, 2] — columns: [price_multiplier, tech_requirement]
resource_id_properties: jnp.ndarray  # e.g., ID 3 ("Silk") → [2.5x price, needs Tech 2]
```
The agent's CNN sees a spatial map of IDs but only needs to learn *"high-ID tiles are worth more Cash but need better Tech"* — not 20 separate economic loops.

#### 4. Logarithmic Marginal Utility (Comparative Advantage)
The utility of hoarding drops off logarithmically:
```
utility(good_g) = log(1 + inventory[g])
```
The 1st unit of Food is life-saving. The 1,000th unit is nearly worthless. This mathematically forces trade: an agent with 1,000 Food will "feel" no reward for keeping it, but a starving neighbor will offer massive Materials for it. The AMM price curve naturally reflects this via the constant-product invariant.

---

## 📋 Engineering Task Board

### Phase 0: The Minimal Slice & JaxMARL API
**Goal:** Build a uniform, single-agent world that compiles flawlessly and conforms to the JaxMARL `MultiAgentEnv` interface. No AMM, no asymmetry, no combat.

**Files:** `state.py`, `env.py`, `logic.py`

* [ ] Define the explicit `EnvParams` dataclass with all static fields (`map_width=16`, `map_height=16`, `building_yield_multipliers`, `tech_weight_matrix`, `resource_depletion_rate`, `base_attrition_rate`, `diplomatic_trade_tax`). Thread it through `reset()` and `step()` as a static argument.
* [ ] Conform to the JaxMARL `MultiAgentEnv` API:
    * `reset(key: PRNGKey) -> (obs_dict, state)`
    * `step(key, state, actions_dict) -> (obs_dict, state, rewards_dict, dones_dict, infos)`
    * `observation_space(agent: str) -> Space`
    * `action_space(agent: str) -> MultiDiscrete([6, 16, 16, num_agents, 4])`
* [ ] Write a basic **uniform** map generator in `reset()`: all tiles yield `0.5` Energy and `0.5` Materials. No Food/Rare/Science/Influence yet. Spawn agents in corners.
* [ ] Write minimal `step_economy()` in `logic.py`:
    * Harvest yields from owned tiles → add to `inventory`
    * Deduct `1.0` Energy per agent per step (upkeep)
    * No infrastructure multipliers yet
* [ ] **Define Reward:** `+1` per unit of Materials harvested per step.
* [ ] **Define Termination:** `step >= 100` OR `inventory[GOOD_ENERGY] <= 0` (starvation).
* [ ] **Sanity Test:** Write `tests/test_throughput.py`:
    * `jax.vmap` over 1,024 envs taking random actions for 100 steps
    * Assert: compiles, runs under 2 seconds, no OOM on 8GB VRAM
    * Assert: `state.step == 100` after the loop
    * Assert: `inventory[GOOD_MATERIALS] > 0` (agents harvested something)

---

### Phase 1: Action Semantics & State Mutation
**Goal:** Connect the multi-discrete action space to concrete state mutations. Full observability still (no fog).

**Files:** `logic.py`, `env.py`

* [ ] Implement the `[Focus, Target_X, Target_Y, Diplo_Target, Diplo_Action]` action parser in `step()`. Use `jax.lax.switch` on `Focus` to dispatch to the correct handler.
* [ ] Implement `action_expand(state, agent_id, x, y, params)`:
    * Check: tile at `(x,y)` is adjacent to an existing owned tile (Manhattan distance ≤ 1)
    * Check: agent has `≥ 10 Materials`
    * Mutate: `map_control[x,y] = agent_id`, deduct Materials
    * Invalid actions are no-ops (no crash, no reward)
* [ ] Implement `action_develop(state, agent_id, x, y, params)`:
    * Check: `map_control[x,y] == agent_id`
    * Check: agent has `≥ 20 Materials`
    * Mutate: `map_infrastructure[x,y, 0] += 1`, deduct Materials
    * Infrastructure level caps at 3
* [ ] Implement `action_research(state, agent_id, params)`:
    * Check: `science_points >= tech_cost` (e.g., `50 * (current_level + 1)`)
    * Mutate: `tech_levels[next_unlocked_tech] = 1`, deduct science_points
* [ ] Update `get_obs()` to return the **raw, unmasked** global state slice (full observability for debugging). Flatten `[map_control, map_yields, map_infrastructure, own_inventory, own_cash]` into a single 1D vector per agent.
* [ ] Implement **Action Masking** in `get_avail_actions(state, params)` → `Dict[str, jnp.ndarray]`:
    * Return a boolean mask per agent of shape `[total_action_combinations]` or per-head masks:
        ```python
        # Per-head masks (more efficient for MultiDiscrete):
        focus_mask: [6]   # e.g., Expand=0 if Materials < 10, Develop=0 if Materials < 20
        xy_mask: [16, 16] # e.g., only adjacent unowned tiles valid for Expand
        diplo_mask: [4]   # e.g., War=0 if Influence < 10
        ```
    * Focus mask logic:
        * `Pass` (0): always valid
        * `Expand` (1): valid iff `inventory[Materials] >= 10` AND at least one adjacent unowned tile exists
        * `Develop` (2): valid iff `inventory[Materials] >= 20` AND agent owns at least one tile
        * `Research` (3): valid iff `science_points >= 50 * (tech_count + 1)` AND at least one locked tech remains
        * `Mobilize` (4): valid iff `inventory[Materials] >= 5` (Phase 3)
        * `Attack` (5): valid iff agent has any forces > 0 (Phase 3)
    * All masks must be **branchless** (`jnp.where` only, no Python `if`)
    * PPO integration: the Actor applies `logits += (1 - mask) * -1e8` before softmax, killing invalid action probability to ~0
* [ ] **Sanity Test:** Write `tests/test_actions.py`:
    * Pass a hardcoded `Expand` action to tile `(1, 0)` for Agent 0 (who starts at `(0, 0)`)
    * Assert: `map_control[1, 0] == 0` and `inventory[GOOD_MATERIALS]` decreased by 10
    * Pass a hardcoded `Develop` action to tile `(0, 0)` for Agent 0
    * Assert: `map_infrastructure[0, 0, 0] == 1` and Materials decreased by 20
    * Test that expanding to a non-adjacent tile is a no-op
    * **Action Mask Tests:**
        * Set Agent 0 Materials to 0 → assert `focus_mask[1] == False` (Expand disabled)
        * Set Agent 0 Materials to 15 → assert `focus_mask[1] == True` but `focus_mask[2] == False`
        * Assert mask shape matches action space dimensions

---

### Phase 2: Perception (Fog of War)
**Goal:** Implement partial observability using spatial convolutions so agents must scout.

**Files:** `env.py` (refactor `get_obs()`)

* [ ] Write `_compute_vision_mask(state, agent_idx)`:
    * Union of `map_control == agent_idx` and `map_forces[agent_idx] > 0` → boolean `[W, H]`
    * `jax.scipy.signal.convolve2d` with a `3×3` ones kernel, `mode='same'`
    * Result `> 0.0` → boolean vision mask
    * `jax.vmap` across all agents
* [ ] Apply vision mask:
    * `visible_yields = map_yields * vision_mask[:, :, :, None]` — zeros out unseen tiles
    * `visible_enemy_forces = map_forces * vision_mask[None, :, :]` — hide enemy armies you can't see
    * Own inventory, cash, tech are always visible (private information)
* [ ] Flatten & concatenate into final observation vector per agent. Document the exact obs dimension and semantic layout:
    ```
    obs = [
        visible_map_yields.flatten(),     # 16*16*6 = 1536
        visible_map_control.flatten(),    # 16*16   = 256
        visible_map_forces.flatten(),     # A*16*16 = 1024 (4 agents)
        own_inventory,                    # 6
        own_cash,                         # 1
        own_tech_levels,                  # 5
        diplomatic_stance_row,            # A = 4
    ]
    # Total obs_dim ≈ 2832
    ```
* [ ] Register observation space as `Box(low=0.0, high=inf, shape=(obs_dim,))`.
* [ ] **Sanity Test:** Write `tests/test_fow.py`:
    * Spawn Agent 0 at `(0, 0)` with no forces elsewhere
    * Query `get_obs()` — assert visible yields at `(15, 15)` are exactly `0.0`
    * Place an Agent 0 force at `(8, 8)` — assert tiles `(7,7)` through `(9,9)` are now visible
    * Assert observation vector shape matches expected `obs_dim`

---

### Phase 3: The Physics of Power (Combat & Diplomacy)
**Goal:** Introduce agent-to-agent interaction through force projection and diplomatic state changes.

**Files:** `logic.py` (add `step_combat`, `step_diplomacy`), `env.py` (wire into `step()`)

* [ ] Implement `action_mobilize(state, agent_id, x, y, params)`:
    * Check: `map_control[x,y] == agent_id` and `inventory[GOOD_MATERIALS] >= 5`
    * Mutate: `map_forces[agent_id, x, y] += 1.0`, deduct 5 Materials
* [ ] Implement `action_attack(state, agent_id, x, y, params)`:
    * Move forces from nearest owned tile toward `(x, y)` (simplified: just set `map_forces[agent_id, x, y] += transfer`)
    * Forces can only move 1 tile per step (Manhattan), costs 1 Energy per unit moved
* [ ] Implement `step_combat(state, params)` using Lanchester attrition:
    * For each tile `(x, y)`, if forces from 2+ agents overlap AND `diplomatic_stance == -1` (War):
        ```python
        hostility = where(diplomatic_stance == -1, 1.0, 0.0)        # [A, A]
        combat_tech = dot(tech_levels, tech_weight_matrix)[:, 1]     # [A]
        eff_forces = map_forces * (1 + combat_tech[:, None, None])   # [A, W, H]
        damage = einsum('jwh,ij->iwh', eff_forces, hostility)        # [A, W, H]
        new_forces = max(map_forces - damage * attrition_rate, 0.0)
        ```
    * If all of an agent's forces on a tile hit 0, the tile becomes unowned (`map_control[x,y] = -1`)
    * If only one agent has forces on an unowned tile, they claim it
* [ ] Implement `action_diplomacy(state, agent_id, target_id, diplo_action, params)`:
    * `Declare War (2)`: costs `10 Influence`. Set `diplomatic_stance[agent_id, target_id] = -1` and reciprocally `diplomatic_stance[target_id, agent_id] = -1`
    * `Offer Trade (1)`: sets a trade flag in `active_treaties[agent_id, target_id, 0] = True`. If both agents have it set, execute a resource swap (e.g., swap 5 units of each agent's highest-surplus good)
    * `Propose Treaty (3)`: costs `5 Influence`. Sets `diplomatic_stance` to `1` (Allied) if both propose. Allies cannot damage each other in combat.
* [ ] Wire `step_combat()` and diplomacy into the main `step()` loop. Execution order:
    1. Parse actions
    2. Process diplomatic actions (stance changes)
    3. Process strategic actions (expand, develop, mobilize, attack, research)
    4. `step_economy()` (harvest, upkeep, depletion)
    5. `step_combat()` (resolve overlapping forces)
    6. Compute rewards
    7. Check termination
* [ ] **Sanity Test:** Write `tests/test_combat.py`:
    * Place Agent 0 forces at `(8, 8)` and Agent 1 forces at `(8, 8)`
    * Set `diplomatic_stance[0, 1] = 0` (Neutral) — run `step_combat` — assert 0 damage
    * Set `diplomatic_stance[0, 1] = -1` (War) — run `step_combat` — assert forces decreased
    * Set `diplomatic_stance[0, 1] = 1` (Allied) — assert 0 damage

---

### Phase 3.5: Scripted Baselines & Dynamics Validation
**Goal:** Validate the economy/combat/diplomacy systems qualitatively before introducing the chaos of RL training.

**Files:** `scripts/baselines.py`

* [ ] Write a **"Greedy Farmer"** scripted policy:
    * Always picks `Focus=2` (Develop) on its home tile
    * Never builds military
    * Expands to adjacent tiles when Materials > 30
* [ ] Write a **"Warmonger"** scripted policy:
    * Mobilizes all Materials into forces every turn
    * Declares War on the nearest agent
    * Attacks the nearest enemy tile
    * Never develops infrastructure
* [ ] Write a **"Trader"** scripted policy:
    * Proposes treaties with all neighbors
    * Focuses on developing infrastructure and trading on the AMM
    * Only mobilizes when at war
* [ ] **Validation Run:** Pit Farmer vs. Warmonger vs. Trader in a 500-step episode:
    * Assert: Warmonger conquers Farmer's undefended tiles within ~100 steps
    * Assert: Trader accumulates more total wealth than Warmonger if no war is declared
    * Assert: Energy starvation triggers force decay (forces drop when Energy = 0)
    * Log: Resource curves, territory size over time, AMM prices → save as matplotlib plots

---

### Phase 4: Growth Dynamics, Complexity Compression & The AMM
**Goal:** Layer in multiplicative complexity, non-stationarity, market-driven price formation, **and the 4 mathematical shortcut systems** that give the environment EU5-level depth without exploding the training state space.

**Files:** `logic.py` (add `step_tech`, `step_population`, `apply_dependency_gates`, `compute_qol`), `market.py` (rewrite with AMM + log utility), `env.py` (update `reset()` with ghost resources), `state.py` (add new `EnvParams` fields)

#### 4a. Tech Tree & Recursive Production
* [ ] Implement the **Tech Tree** (binary vector + weight matrix):
    * `tech_levels: [num_techs]` where each is `{0, 1}`
    * `tech_boost = dot(tech_levels, tech_weight_matrix)` → `[stat_dim]`
    * `stat_dim` indices: `[0]=production_mult, [1]=combat_mult, [2]=vision_range`
    * Hook into `step_economy()`: `actual_yields *= (1 + tech_boost[:, 0, None])`
    * Hook into `step_combat()`: `effective_forces *= (1 + tech_boost[:, 1])[:, None, None]`
    * Hook into `get_obs()`: vision kernel size = `3 + 2 * tech_boost[:, 2]` (upgradeable scouting)
* [ ] Implement **Recursive Production (Dependency Scalars)** in `logic.py`:
    * Add `dependency_thresholds: jnp.ndarray  # [B, G]` to `EnvParams`
    * In `step_economy()`, gate each building's output with a sigmoid on required inventory:
        ```python
        # For each building type b, check if agent has the required good
        dep_gate = jax.nn.sigmoid(inventory[:, None, :] - params.dependency_thresholds[None, :, :])  # [A, B, G]
        # Multiply into per-building yield boost: building_output *= min(dep_gate, axis=-1)
        gated_boost = infra_boost * jnp.min(dep_gate, axis=-1, keepdims=True)  # sigmoid clamps [0,1]
        ```
    * **Concrete dependency defaults** (in `default_params`):
        * Laboratory (ch 2) requires `5.0 Rare Elements` → without Rare, Science production → 0
        * Extractor (ch 0) requires `2.0 Energy` → without Energy, mining slows to a crawl
        * Biosphere (ch 1) requires `1.0 Materials` → farms need infrastructure maintenance
    * **Sanity Test:** Set agent inventory of Rare Elements to 0 → assert Laboratory Science output ≈ 0. Set to 10 → assert full output.

#### 4b. Population & QoL Penalty
* [ ] Implement `step_population(state, params)`:
    * Population grows if `inventory[GOOD_FOOD] > pop_count * upkeep_per_pop`
    * `new_pop = pop + growth_rate * (food_surplus / pop_count)`
    * Population acts as a **multiplier** on infrastructure yields: `infra_boost *= (1 + 0.1 * pop)`
    * Population generates `Influence`: `influence_gen = 0.05 * total_pop`
* [ ] Implement **QoL Penalty (Population Tiers)** in `logic.py`:
    * Add `qol_penalty_rate: float = 0.1` to `EnvParams`
    * Compute Quality of Life per agent:
        ```python
        pop_count = jnp.sum(map_population[a], axis=(0, 1))  # scalar per agent
        qol = jnp.tanh((inventory[a, GOOD_FOOD] + inventory[a, GOOD_RARE_ELEMENTS]) / jnp.maximum(pop_count, 1.0))
        stability_penalty = pop_count * (1.0 - qol) * params.qol_penalty_rate
        # Drain from Influence first, then Energy
        inventory[a, GOOD_INFLUENCE] -= jnp.minimum(stability_penalty, inventory[a, GOOD_INFLUENCE])
        remaining = stability_penalty - jnp.minimum(stability_penalty, inventory[a, GOOD_INFLUENCE])
        inventory[a, GOOD_ENERGY] -= remaining
        ```
    * **The emergent behavior:** Agents who expand population aggressively without securing Food/Rare supply lines will destabilize. This creates the "overextension" mechanic from Stellaris.
    * **Sanity Test:** Grow population to 50 with 0 Food → assert Influence and Energy drain. Grow population to 50 with 100 Food → assert penalty ≈ 0.

#### 4c. Ghost Resources (Resource ID Embedding)
* [ ] Add `map_resource_ids: jnp.ndarray  # [W, H] int8` to `EnvState`
* [ ] Add `resource_id_properties: jnp.ndarray  # [num_subtypes, 2]` to `EnvParams`
    * Column 0: AMM price multiplier (e.g., Silk = 2.5×, Iron = 1.0×)
    * Column 1: tech level required to harvest (e.g., Silk needs Tech 2)
* [ ] In `reset()`, generate `map_resource_ids` with Gaussian-clustered placement:
    * Subtypes 1–4 clustered in random map quadrants using `jax.random.choice`
    * Subtype 0 = generic (no modifier)
* [ ] In `step_economy()`, apply the price multiplier when calculating harvest value:
    ```python
    id_mult = params.resource_id_properties[map_resource_ids, 0]  # [W, H]
    tech_req = params.resource_id_properties[map_resource_ids, 1]  # [W, H]
    can_harvest = (agent_tech_level >= tech_req).astype(float)     # [A, W, H] via broadcast
    actual_yields *= id_mult[None, :, :, None] * can_harvest[:, :, :, None]
    ```
* [ ] Include `map_resource_ids` (cast to float) in the observation vector
* [ ] **Sanity Test:** Place a Silk tile (ID=3, price_mult=2.5) under Agent 0's control → assert harvested cash value is 2.5× a generic tile. Set Agent 0 tech_level below requirement → assert 0 harvest from that tile.

#### 4d. AMM & Logarithmic Utility
* [ ] Implement the **AMM (Constant-Product Market Maker)** in `market.py`:
    * State: `amm_liquidity[g]` for each tradable good (`g ∈ {0, 1, 3, 4}` — Energy, Materials, Food, Rare)
    * **Science and Influence are NOT tradable** on the AMM
    * Buy: `cost = (L_g * P_g) / (L_g - qty) - P_g` (price increases as liquidity drops)
    * Sell: `revenue = P_g - (L_g * P_g) / (L_g + qty)` (price decreases as liquidity rises)
    * Update `amm_prices[g]` after each trade based on new liquidity ratios
    * Apply `diplomatic_trade_tax` as a surcharge for agents with negative `diplomatic_stance` toward the majority
    * Apply **Ghost Resource price multipliers**: trades involving high-ID resources cost more AMM liquidity
* [ ] Implement **Logarithmic Marginal Utility** as the reward shaping function:
    * Replace linear inventory reward with: `utility(g) = log(1 + inventory[g])`
    * Composite reward becomes:
        ```python
        reward = sum_g( w[g] * log(1 + inventory[g]) )  # diminishing returns on hoarding
        ```
    * **The trade trigger:** Agent A with 1,000 Food gets ≈0 marginal reward from more Food. Agent B (starving) gets massive marginal reward. The AMM price curve naturally facilitates the exchange.
* [ ] Implement **asymmetric map generation** in `reset()` (already partially done):
    * `GOOD_ENERGY`: uniform at `0.5` across all tiles (survival baseline)
    * `GOOD_MATERIALS`: moderate random clustering via `jax.random.uniform * 0.8`
    * `GOOD_FOOD`: North-biased gradient `linspace(1.0, 0.1, H)` + noise
    * `GOOD_RARE_ELEMENTS`: South-biased gradient `linspace(0.1, 1.0, H)` + clustering via 2D Gaussian blobs
    * `GOOD_SCIENCE`: only generated by specific buildings (not from map yields)
    * `GOOD_INFLUENCE`: only generated by population (not from map yields)
    * **Ghost Resource IDs**: clustered asymmetrically, high-value types near Rare Elements
* [ ] Implement **resource depletion**: `map_yields[x,y,g] -= depletion_rate[g] * harvested_amount` (non-stationary)
* [ ] **Sanity Test:** Write `tests/test_amm.py`:
    * Initialize AMM with `liquidity = [1000, 1000, 1000, 1000]` and `prices = [1, 1, 1, 1]`
    * Simulate Agent 0 buying 100 Materials → assert price of Materials increased
    * Simulate Agent 1 selling 200 Materials → assert price returned below initial
    * Assert: Science buy attempt returns a no-op (not tradable)
    * Assert: total value (`liquidity * price`) is approximately conserved (constant product invariant)
* [ ] **Sanity Test:** Write `tests/test_log_utility.py`:
    * Give Agent 0 inventory = [1000, 0, 0, 0, 0, 0] and Agent 1 = [0, 1000, 0, 0, 0, 0]
    * Assert: `log(1 + 1000) ≈ 6.9` total utility each (hoarding one good)
    * Simulate a balanced trade → assert total utility increases for both agents (Pareto improvement)

---

### Phase 5: The Crucible (Single-Agent RL)
**Goal:** Prove the full environment is learnable by a single agent against a static/scripted world.

**Files:** `train/train_single.py`, adapt from `JaxMARL/baselines/IPPO/`

* [ ] Refine `reward_weights` in `EnvParams` to incorporate **logarithmic utility**:
    ```python
    reward_weights: jnp.ndarray = jnp.array([0.5, 2.0, 1.0, 0.3, 0.1])  # [5]
    #  [materials, science, population, territory, survival]
    ```
* [ ] Implement the composite reward function in `logic.py` using **log marginal utility**:
    ```python
    # Logarithmic utility creates diminishing returns — forces trade
    log_utility = jnp.sum(reward_weights[:NUM_GOODS] * jnp.log1p(inventory), axis=-1)  # [A]
    # Plus territory and survival bonuses
    reward = (
        log_utility +
        w['territory'] * tiles_owned / total_tiles +
        w['survival'] * (1.0 - terminated)
    )
    ```
* [ ] Integrate PureJaxRL or CleanRL PPO:
    * Actor: 2-layer MLP → MultiDiscrete head (5 categorical outputs)
    * Critic: 2-layer MLP → scalar value
    * Input: flattened `obs` vector from `get_obs()`
    * **Action masking**: apply `logits += (1 - action_mask) * -1e8` before softmax in the Actor forward pass. The mask comes from `get_avail_actions()` (Phase 1). This prevents the network from wasting gradient updates on impossible actions.
* [ ] Implement **`AutoResetWrapper`** in `wrappers/auto_reset.py`:
    * Wraps `env.step()` to intercept `done_all == True`
    * Automatically calls `env.reset()` for terminated environments within the `vmap` batch
    * Returns the **terminal observation** in `info["terminal_obs"]` (needed for correct GAE bootstrapping) and replaces `obs` with the fresh reset observation
    * Must be jit-compatible: use `jax.lax.cond(done_all, reset_fn, identity_fn)` — no Python branching
    * This is critical because `jax.lax.scan` over the training loop cannot pause for manual resets
* [ ] Implement **`LogWrapper`** in `wrappers/log_wrapper.py`:
    * Tracks cumulative episode return and episode length inside the `info` dict
    * On episode termination, copies `episode_return` and `episode_length` to `info["returned_episode_return"]` and `info["returned_episode_length"]`
    * Resets internal counters on auto-reset
    * These metrics feed directly into WandB / TensorBoard logging in the training loop
* [ ] **Training Config:**
    * Envs per batch: 256 (parallel via `vmap`)
    * Episode length: 500 steps
    * Total frames: 10M
    * Single agent, no enemies (just harvest + build + research)
    * Wrappers applied: `LogWrapper(AutoResetWrapper(env))`
* [ ] **Termination:** `step >= 500` OR `inventory[GOOD_ENERGY] <= 0`
* [ ] **Sanity Test:**
    * Assert: trained agent consistently scores `> 5×` random baseline within 10M frames
    * Assert: agent learns to expand territory (tiles_owned > 5 by episode end)
    * Assert: agent avoids starvation (Energy stays above 0 in 90%+ of episodes)
    * Assert: `AutoResetWrapper` correctly resets on starvation (state.step resets to 0, inventory re-initialized)
    * Assert: `LogWrapper` reports non-zero `returned_episode_return` after first episode ends
    * Plot: reward curve, territory growth, resource accumulation over training

---

### Phase 6: Multi-Agent Emergence & Metrics
**Goal:** Scale to 4 agents, enable self-play, and hunt for research-grade emergent behaviors.

**Files:** `train/train_multi.py`, `analysis/metrics.py`

* [ ] Scale `vmap` to 4 independent policies (or shared-weight self-play with agent ID conditioning):
    * Shared network: `obs = concat(obs_vec, one_hot(agent_id))` → same MLP for all agents
    * Or: 4 independent networks with separate optimizers
* [ ] **Define Multi-Agent Reward:**
    * `+0.1` per step alive (survival pressure)
    * `+1.0` per relative wealth superiority (own_total_resources / mean_total_resources)
    * `-5.0` on elimination (all territory lost)
    * `+0.05` per active alliance (cooperative incentive)
* [ ] **Define Termination:** Last agent standing, OR `step >= 1000`.
* [ ] Implement First-Class Logging & Metrics dashboard:
    * [ ] **AMM Price Volatility**: `std(amm_prices)` over rolling 50-step windows
    * [ ] **Gini Coefficient**: measure inequality of total agent wealth per step
    * [ ] **Treaty Stability**: count of treaties formed vs. broken per episode
    * [ ] **War Frequency**: fraction of steps where any `diplomatic_stance == -1`
    * [ ] **Territory Herfindahl Index**: market concentration of tile ownership
    * [ ] **Tech Race**: which agent researches which tech first
    * [ ] **Action Mask Utilization**: fraction of actions that were mask-legal vs. would-have-been-invalid (measures how much the mask is helping)
* [ ] Implement **Checkpointing** via `orbax.checkpoint` or `flax.training.checkpoints`:
    * Save full training state (network params, optimizer state, env state, step count) every 1,000 PPO updates
    * Checkpoint directory: `checkpoints/{run_name}/step_{N}/`
    * Support resuming training from any checkpoint (load → continue `lax.scan` loop)
    * Keep only the last 5 checkpoints to manage disk space (auto-prune)
* [ ] Implement **Deterministic Evaluation** in `eval/evaluate.py`:
    * Load saved checkpoint → reconstruct Actor network
    * Run `eval_episodes` (e.g., 50) using `argmax` on action logits (no sampling, no exploration noise)
    * Action masks still applied during eval (legal moves only)
    * Record per-step state snapshots for visualization:
        * `map_control` heatmaps per timestep → animate as GIF
        * Resource curves (inventory over time) → matplotlib line plots
        * AMM price trajectories → matplotlib line plots
    * Output: `eval_results.json` with aggregate stats (mean reward, mean territory, mean episode length)
    * This is how you generate the final portfolio-quality plots without training noise
* [ ] **The Research Sweep:** Hyperparameter sweep over AMM initial liquidity:
    * Test hypothesis: *"Does lower market liquidity (scarcer trade) correlate with higher war frequency?"*
    * Sweep: `amm_liquidity ∈ [100, 500, 1000, 5000]`
    * Measure: war_frequency, gini_coefficient, avg_episode_length across 50 seeds each
    * Plot: liquidity vs. conflict rate, overlay Gini
    * Each sweep point: train → checkpoint → deterministic eval → aggregate metrics

---

### Phase 7: The Semantic Router (Optional LLM Bridge)
**Goal:** Connect the purely symbolic environment to a language model as an optional sidecar policy that handles high-level diplomacy.

**Files:** `router/semantic_router.py`, `router/state_formatter.py`, `router/treaty_parser.py`

* [ ] Implement `state_to_prompt(state, agent_id)` in `state_formatter.py`:
    * Extract: own resources, territory count, diplomatic stances, recent combat results
    * Format as structured natural language: *"You are Agent 2. You control 12 tiles. You have 45 Materials and 3 Rare Elements. Agent 0 declared war on you 5 turns ago. Agent 3 is your ally."*
* [ ] Implement `parse_treaty_response(llm_text)` in `treaty_parser.py`:
    * Parse structured LLM output → update `active_treaties` and `diplomatic_stance` tensors
    * Supported actions: propose alliance, declare war, offer trade deal, break treaty
    * Return a `router_signals` vector that gets injected into `EnvState`
* [ ] Build the `SemanticRouter` class:
    * Triggers every N steps (e.g., every 25 steps = "diplomatic summit")
    * For each agent: format state → LLM call → parse response → update `router_signals`
    * The RL policy can condition on `router_signals` in its observation
* [ ] Ensure the environment runs correctly when the LLM module is **disabled** (pure RL mode):
    * `router_signals` stays zeros
    * No external API calls
    * All diplomacy is handled by `Diplo_Action` in the action space
* [ ] **Sanity Test:**
    * Trigger the router, feed Agent 0 a "hostile" state (enemy on border, low resources)
    * Assert: LLM proposes war or defensive treaty
    * Assert: parser correctly sets `diplomatic_stance[0, enemy] = -1`
    * Assert: full episode runs with router enabled, no crashes, latency < 2s per diplomatic summit

---

## 📁 Final File Structure

```
JaxWRLD/
├── JaxECON/
│   ├── __init__.py
│   ├── state.py          # EnvParams, AgentState, EnvState, resource constants
│   ├── env.py            # JaxECON class: reset(), step(), get_obs()
│   ├── logic.py          # step_economy(), step_combat(), step_population(), step_tech()
│   └── market.py         # AMM: buy(), sell(), update_prices()
├── train/
│   ├── train_single.py   # Phase 5: Single-agent PPO
│   └── train_multi.py    # Phase 6: Multi-agent self-play
├── wrappers/
│   ├── auto_reset.py     # Phase 5: intercept dones and vmap-reset
│   └── log_wrapper.py    # Phase 5: cumulative episode returns/lengths
├── eval/
│   └── evaluate.py       # Phase 6: Deterministic eval & checkpoint loading
├── scripts/
│   ├── baselines.py      # Phase 3.5: Scripted policies (Farmer, Warmonger, Trader)
│   └── visualize.py      # Matplotlib plotting for episodes
├── analysis/
│   └── metrics.py        # Gini, volatility, war frequency, Herfindahl
├── router/
│   ├── semantic_router.py   # Phase 7: LLM bridge
│   ├── state_formatter.py   # EnvState → natural language prompt
│   └── treaty_parser.py     # LLM text → tensor updates
├── tests/
│   ├── test_throughput.py   # Phase 0: vmap compilation & memory
│   ├── test_actions.py      # Phase 1: state mutation correctness
│   ├── test_fow.py          # Phase 2: fog of war masking
│   ├── test_combat.py       # Phase 3: attrition & diplomacy
│   └── test_amm.py          # Phase 4: market maker invariants
├── JaxMARL/                 # Reference library (upstream)
├── main.py                  # Quick test entry point
└── plan.md                  # This document
```

---

## 🔬 Research Questions This Platform Can Answer

1. **Does market scarcity drive conflict?** Sweep AMM liquidity and measure war frequency.
2. **Do agents learn to specialize?** Track which resources each agent prioritizes across training.
3. **Is cooperation stable?** Measure treaty duration vs. betrayal rate over self-play generations.
4. **Can LLMs improve RL diplomacy?** Compare win rates with and without the semantic router.
5. **Does asymmetric resource placement create predictable alliance patterns?** Track which map-quadrant agents ally most frequently.
6. **Does logarithmic utility naturally produce trade?** Compare trade volume under linear vs. log reward shaping.
7. **Do dependency scalars create emergent supply chains?** Track whether agents learn to secure Rare Elements *before* building Laboratories.
8. **Does QoL pressure prevent runaway expansion?** Measure whether agents learn sustainable population growth or boom-bust cycles.
9. **Do ghost resources create geopolitical "chokepoints"?** Track whether agents contest high-ID tile clusters more than generic tiles.

---

## 📐 VRAM Budget Estimate (4 Agents, 16×16 Grid, 1024 Parallel Envs)

| Tensor | Shape per Env | Bytes | × 1024 Envs |
|--------|--------------|-------|-------------|
| `map_yields` | `[16, 16, 6]` | 6,144 | 6.0 MB |
| `map_control` | `[16, 16]` int8 | 256 | 0.25 MB |
| `map_resource_ids` | `[16, 16]` int8 | 256 | 0.25 MB |
| `map_infrastructure` | `[16, 16, 4]` | 4,096 | 4.0 MB |
| `map_forces` | `[4, 16, 16]` | 4,096 | 4.0 MB |
| `map_population` | `[4, 16, 16]` | 4,096 | 4.0 MB |
| `diplomatic_stance` | `[4, 4]` int8 | 16 | 0.016 MB |
| `AgentState` (all fields) | ~`[4, 18]` | 288 | 0.28 MB |
| `amm_*` + `world_shocks` | ~50 floats | 200 | 0.2 MB |
| **Total per batch** | | | **~19 MB** |
| **EnvParams (shared, 1 copy)** | dep_thresholds + id_props + matrices | ~2 KB | **0.002 MB** |

> **Verdict:** At ~19 MB for 1,024 parallel environments, this fits comfortably within 8 GB VRAM. The complexity compression techniques (ghost resources, dependency scalars, QoL penalty, log utility) add nearly **zero** VRAM cost because their weight matrices live in `EnvParams` (shared, not copied per env). The int8 optimizations on `map_control` and `diplomatic_stance` save an additional ~3 MB.