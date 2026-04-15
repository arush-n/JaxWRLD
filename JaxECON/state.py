import jax
import jax.numpy as jnp
from flax import struct

# Canonical dtypes — defined once so every tensor uses the same precision.
# int8 for map_control: agent IDs 0-3 and unowned=-1 all fit in [-128, 127],
# saving 4x VRAM vs int32 on the most frequently accessed map tensor.
MAP_CONTROL_DTYPE = jnp.int8
FLOAT_DTYPE = jnp.float32

# ==============================================================================
# GLOBAL CONSTANTS: Resource Types (6 Core Goods)
# ==============================================================================
NUM_GOODS = 6
GOOD_ENERGY = 0
GOOD_MATERIALS = 1
GOOD_SCIENCE = 2
GOOD_FOOD = 3
GOOD_RARE_ELEMENTS = 4
GOOD_INFLUENCE = 5

NUM_BUILDING_TYPES = 4
NUM_TECHS = 5
NPC_FACTIONS = 2
NPC_FACTION_RANK = 2
EVENT_RING_SIZE = 8

# Building channel indices (4-channel tensor, like RGBA image channels).
# Each channel is an independent infra level [0..3] per tile.
BUILDING_EXTRACTOR = 0   # Mines   — boosts Energy, Materials, Rare Elements yield
BUILDING_BIOSPHERE = 1   # Farms   — boosts Food yield
BUILDING_LABORATORY = 2  # Labs    — generates Science directly (not via map yield)
BUILDING_GARRISON = 3    # Forts   — no yield boost; provides combat defense (Phase 3)

# Science generated per unit of Laboratory infra level per owned tile per step.
SCIENCE_PER_LAB_LEVEL = 0.2


@struct.dataclass
class EnvParams:
    """Static configuration and mathematical weights shared across vmapped envs."""

    map_width: int = 16
    map_height: int = 16
    num_agents: int = 4
    max_steps: int = 100
    energy_upkeep: float = 1.0

    # [num_building_types, num_goods]
    building_yield_multipliers: jnp.ndarray = struct.field(
        pytree_node=True,
        default_factory=lambda: jnp.zeros((NUM_BUILDING_TYPES, NUM_GOODS), dtype=jnp.float32),
    )

    # [num_techs, stat_dim]
    tech_weight_matrix: jnp.ndarray = struct.field(
        pytree_node=True,
        default_factory=lambda: jnp.zeros((NUM_TECHS, 3), dtype=jnp.float32),
    )

    # [num_goods]
    resource_depletion_rate: jnp.ndarray = struct.field(
        pytree_node=True,
        default_factory=lambda: jnp.zeros((NUM_GOODS,), dtype=jnp.float32),
    )

    population_growth_rate: float = 0.05
    food_upkeep_per_pop: float = 1.0
    population_infra_multiplier: float = 0.1
    influence_per_pop: float = 0.05

    base_attrition_rate: float = 0.1
    diplomatic_trade_tax: float = 0.05

    # Dynamic world knobs (Phase 6): compact, JAX-friendly stochastic events + NPC pressure.
    random_event_chance: float = 0.18
    npc_decay: float = 0.12
    npc_spawn_rate: float = 0.04
    npc_suppression_rate: float = 0.25
    npc_force_damage_rate: float = 0.5
    npc_population_damage_rate: float = 0.08
    event_energy_penalty: float = 2.0
    event_migration_boost: float = 0.25
    event_material_bonus: float = 4.0

    # Advanced dynamic systems (Phase 7): all gates are scalar toggles (0/1)
    # so branches can short-circuit in jitted hot paths.
    enable_event_chains: float = 0.0
    event_chain_chance: float = 0.35

    enable_npc_factions: float = 1.0
    npc_raider_weight: float = 0.6

    enable_hazards: float = 1.0
    hazard_damage_scale: float = 0.04
    hazard_spawn_bias: float = 0.2

    enable_npc_diplomacy: float = 1.0
    npc_diplomacy_threat_threshold: float = 0.8

    enable_market_shocks: float = 1.0
    market_shock_scale: float = 0.08

    enable_intel_noise: float = 1.0
    intel_noise_scale: float = 0.08
    # 0: full intel model, 1: blind/high-uncertainty ablation, 2: oracle/noiseless ablation.
    intel_ablation_mode: float = 0.0

    enable_trade_route_disruption: float = 1.0
    trade_route_slippage_scale: float = 0.06

    event_cooldown_steps: jnp.ndarray = struct.field(
        pytree_node=True,
        default_factory=lambda: jnp.array([0.0, 3.0, 3.0, 2.0, 4.0, 3.0], dtype=jnp.float32),
    )

    dynamic_curriculum: float = 0.0
    curriculum_ramp_steps: float = 200.0

    # Composite reward weights — shape [5].
    # Index mapping (use RW_* constants in logic.py):
    #   [0] log(1 + materials)
    #   [1] log(1 + science_points)
    #   [2] log(1 + population)
    #   [3] territory_fraction
    #   [4] survival_bonus
    reward_weights: jnp.ndarray = struct.field(
        pytree_node=True,
        default_factory=lambda: jnp.array([0.5, 2.0, 1.0, 0.3, 0.1], dtype=jnp.float32),
    )


@struct.dataclass
class AgentState:
    """Per-agent mutable state batched over [num_agents, ...]."""

    inventory: jnp.ndarray
    cash: jnp.ndarray
    tech_levels: jnp.ndarray
    science_points: jnp.ndarray


@struct.dataclass
class EnvState:
    """Full mutable world state represented as a single PyTree."""

    agents: AgentState

    map_control: jnp.ndarray
    map_yields: jnp.ndarray
    map_infrastructure: jnp.ndarray
    map_forces: jnp.ndarray
    map_population: jnp.ndarray
    npc_threat_map: jnp.ndarray
    npc_faction_factors: jnp.ndarray
    event_cooldowns: jnp.ndarray
    event_ring_buffer: jnp.ndarray
    event_ring_index: jnp.ndarray

    amm_liquidity: jnp.ndarray
    amm_prices: jnp.ndarray

    diplomatic_stance: jnp.ndarray
    active_treaties: jnp.ndarray
    router_signals: jnp.ndarray

    world_shocks: jnp.ndarray
    step: jnp.ndarray
    terminated: jnp.ndarray
    key: jax.Array