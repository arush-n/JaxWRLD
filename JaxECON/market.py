import jax.numpy as jnp
from typing import Tuple
from JaxECON.state import AgentState
from JaxECON.state import (
        FLOAT_DTYPE,
        GOOD_ENERGY,
        GOOD_FOOD,
        GOOD_MATERIALS,
        GOOD_RARE_ELEMENTS,
        NUM_GOODS,
)


# Tradable pool excludes Science and Influence.
TRADABLE_GOODS = jnp.array(
        [GOOD_ENERGY, GOOD_MATERIALS, GOOD_FOOD, GOOD_RARE_ELEMENTS],
        dtype=jnp.int32,
)


def _safe_good_index(good_idx: jnp.ndarray | int) -> jnp.ndarray:
        return jnp.clip(jnp.asarray(good_idx, dtype=jnp.int32), 0, NUM_GOODS - 1)


def is_tradable_good(good_idx: jnp.ndarray | int) -> jnp.ndarray:
        idx = _safe_good_index(good_idx)
        return jnp.any(TRADABLE_GOODS == idx)


def amm_buy(
        liquidity: jnp.ndarray,
        prices: jnp.ndarray,
        good_idx: jnp.ndarray | int,
        quantity: jnp.ndarray | float,
        min_liquidity: float = 1e-3,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Constant-product AMM buy (agent removes units from pool):
            k = L * P
            L' = L - q
            P' = k / L'
            buy_cost = P' - P

        Returns:
            (new_liquidity, new_prices, buy_cost, executed_qty, success)
        """
        idx = _safe_good_index(good_idx)
        q = jnp.maximum(jnp.asarray(quantity, dtype=FLOAT_DTYPE), 0.0)

        old_l = liquidity[idx]
        old_p = prices[idx]
        valid_trade = is_tradable_good(idx) & (q > 0.0) & ((old_l - q) > min_liquidity)

        new_l = jnp.where(valid_trade, old_l - q, old_l)
        k = old_l * old_p
        new_p = jnp.where(valid_trade, k / new_l, old_p)
        buy_cost = jnp.where(valid_trade, new_p - old_p, 0.0)
        executed_qty = jnp.where(valid_trade, q, 0.0)

        next_liquidity = liquidity.at[idx].set(new_l)
        next_prices = prices.at[idx].set(new_p)
        return next_liquidity, next_prices, buy_cost, executed_qty, valid_trade


def amm_sell(
        liquidity: jnp.ndarray,
        prices: jnp.ndarray,
        good_idx: jnp.ndarray | int,
        quantity: jnp.ndarray | float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Constant-product AMM sell (agent adds units to pool):
            k = L * P
            L' = L + q
            P' = k / L'
            sell_revenue = P - P'

        Returns:
            (new_liquidity, new_prices, sell_revenue, executed_qty, success)
        """
        idx = _safe_good_index(good_idx)
        q = jnp.maximum(jnp.asarray(quantity, dtype=FLOAT_DTYPE), 0.0)

        old_l = liquidity[idx]
        old_p = prices[idx]
        valid_trade = is_tradable_good(idx) & (q > 0.0)

        new_l = jnp.where(valid_trade, old_l + q, old_l)
        k = old_l * old_p
        new_p = jnp.where(valid_trade, k / new_l, old_p)
        sell_revenue = jnp.where(valid_trade, old_p - new_p, 0.0)
        executed_qty = jnp.where(valid_trade, q, 0.0)

        next_liquidity = liquidity.at[idx].set(new_l)
        next_prices = prices.at[idx].set(new_p)
        return next_liquidity, next_prices, sell_revenue, executed_qty, valid_trade

def clear_market(bids: jnp.ndarray, asks: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Backward-compatible stub for earlier API. Uses a simple midpoint price and
    matches min(total bids, total asks) uniformly.
    """
    total_bid = jnp.sum(bids)
    total_ask = jnp.sum(asks)
    clearing_price = jnp.array(0.5, dtype=FLOAT_DTYPE)
    matched_total = jnp.minimum(total_bid, total_ask)
    bid_share = bids / jnp.maximum(total_bid, 1e-6)
    matched_quantities = bid_share * matched_total
    return clearing_price, matched_quantities

def process_trades(agent_states: AgentState, price: jnp.ndarray, volume: jnp.ndarray) -> AgentState:
    """
    Backward-compatible no-op for legacy callers.
    """
    return agent_states
