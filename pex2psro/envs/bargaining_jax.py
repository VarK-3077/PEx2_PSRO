"""JAX-native Bargaining game environment (gymnax-compatible).

A 2-player sequential bargaining game over a pool of items.
Players alternate making offers (proposing a division of items).
The other player can accept or counter-offer.
Episode ends when an offer is accepted or max offers reached.

Rewards are terminal only: each player gets dot(valuation, items_received).

Matches: open_spiel/python/games/bargaining_generalized.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from functools import partial
import itertools

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


# Pre-compute all valid offers for item_types=3, max_pool=7
ITEM_TYPES = 3
MAX_POOL_SIZE = 7
MIN_POOL_SIZE = 5
MAX_TOTAL_VALUATION = 10
MIN_TOTAL_VALUATION = 5
MAX_GAME_LENGTH = 10

def _compute_offer_map():
    """Pre-compute all valid offers as a static JAX array."""
    offers = []
    for c in itertools.product(
            range(0, MAX_POOL_SIZE - ITEM_TYPES + 2), repeat=ITEM_TYPES):
        if sum(c) <= MAX_POOL_SIZE:
            offers.append(c)
    return jnp.array(offers, dtype=jnp.int32)

OFFER_MAP = _compute_offer_map()  # shape (num_offers, 3)
NUM_OFFERS = OFFER_MAP.shape[0]
ACCEPT_IDX = NUM_OFFERS
NUM_ACTIONS = NUM_OFFERS + 1  # offers + accept

# Observation: [agreement(1), num_offers(1), pool(3), valuation(3), last_offer(3)] = 11
OBS_DIM = 11


@struct.dataclass
class BargainingState:
    pool: jnp.int32               # shape (3,)
    valuations_p0: jnp.float32    # shape (3,)
    valuations_p1: jnp.float32    # shape (3,)
    last_offer: jnp.int32         # shape (3,) — most recent offer
    num_offers: jnp.int32         # scalar
    curr_player: jnp.int32        # 0 or 1
    agreement_reached: jnp.bool_
    offering_player: jnp.int32    # who made the accepted offer
    game_over: jnp.bool_
    returns_p0: jnp.float32
    returns_p1: jnp.float32
    time: jnp.int32


@struct.dataclass
class BargainingParams(EnvParams):
    max_game_length: int = MAX_GAME_LENGTH
    discount: float = 0.99


class BargainingEnv(Environment[BargainingState, BargainingParams]):
    """JAX-native 2-player Bargaining game.

    This is a 2-PLAYER env. Use with SingleAgentWrapper for SAC training.

    Observation: [agreement(1), num_offers(1), pool(3), valuation(3), last_offer(3)]
    """

    @property
    def default_params(self) -> BargainingParams:
        return BargainingParams()

    def step_env(self, key, state, action, params):
        """Apply one action (offer or accept)."""
        action = jnp.int32(action)
        is_accept = (action == ACCEPT_IDX) & (state.num_offers > 0)

        # --- Accept path ---
        offering_player_if_accept = 1 - state.curr_player  # the OTHER player made the offer
        last_offer = state.last_offer

        # Compute terminal rewards if accepting
        val_p0 = state.valuations_p0
        val_p1 = state.valuations_p1
        pool = state.pool

        # Offering player gets what they proposed
        offer_items = last_offer
        leftover_items = pool - offer_items

        # Rewards depend on who offered
        reward_offering = jnp.dot(
            jnp.where(offering_player_if_accept == 0, val_p0, val_p1).astype(jnp.float32),
            offer_items.astype(jnp.float32))
        reward_other = jnp.dot(
            jnp.where(offering_player_if_accept == 0, val_p1, val_p0).astype(jnp.float32),
            leftover_items.astype(jnp.float32))

        returns_p0_accept = jnp.where(
            offering_player_if_accept == 0, reward_offering, reward_other)
        returns_p1_accept = jnp.where(
            offering_player_if_accept == 0, reward_other, reward_offering)

        # --- Offer path ---
        # Look up the offer from OFFER_MAP
        # Clamp action to valid range for offer lookup
        offer_idx = jnp.clip(action, 0, NUM_OFFERS - 1)
        new_offer = OFFER_MAP[offer_idx]
        new_num_offers = state.num_offers + 1

        # Check if max offers exceeded (disagreement)
        max_exceeded = new_num_offers > params.max_game_length

        # --- Combine paths ---
        new_state = BargainingState(
            pool=state.pool,
            valuations_p0=state.valuations_p0,
            valuations_p1=state.valuations_p1,
            last_offer=jnp.where(is_accept, state.last_offer, new_offer),
            num_offers=jnp.where(is_accept, state.num_offers, new_num_offers),
            curr_player=1 - state.curr_player,
            agreement_reached=is_accept,
            offering_player=jnp.where(
                is_accept, offering_player_if_accept, state.offering_player),
            game_over=is_accept | max_exceeded,
            returns_p0=jnp.where(is_accept, returns_p0_accept, jnp.float32(0.0)),
            returns_p1=jnp.where(is_accept, returns_p1_accept, jnp.float32(0.0)),
            time=state.time + 1,
        )

        done = new_state.game_over

        # Terminal reward for training player (0 if disagreement)
        reward = jnp.where(
            state.curr_player == 0,
            new_state.returns_p0,
            new_state.returns_p1)
        # Only give reward at terminal
        reward = jnp.where(done, reward, jnp.float32(0.0))

        obs = self.get_obs(new_state, params)

        info = {
            "returns_p0": new_state.returns_p0,
            "returns_p1": new_state.returns_p1,
        }

        return obs, new_state, reward, done, info

    def reset_env(self, key, params):
        """Reset: sample pool and valuations randomly."""
        key, k_pool, k_val0, k_val1, k_player = jax.random.split(key, 5)

        # Sample pool: each item count in [1, max_pool - (item_types-1)]
        # Keep sampling until valid (sum in [min_pool, max_pool])
        # For JIT, use rejection sampling with a fixed max attempts
        def sample_pool(key):
            pool = jax.random.randint(
                key, (ITEM_TYPES,), 1, MAX_POOL_SIZE - (ITEM_TYPES - 2))
            return pool

        pool = sample_pool(k_pool)
        # Clip sum to valid range
        pool_sum = jnp.sum(pool)
        # If sum > max, scale down; if sum < min, scale up
        pool = jnp.where(
            pool_sum > MAX_POOL_SIZE,
            jnp.clip(pool, 1, MAX_POOL_SIZE // ITEM_TYPES),
            pool)
        pool = jnp.maximum(pool, 1)  # ensure at least 1 of each

        # Sample valuations: uniform in [1, max_val - (item_types-1)]
        val_p0 = jax.random.uniform(
            k_val0, (ITEM_TYPES,),
            minval=1.0,
            maxval=float(MAX_TOTAL_VALUATION - (ITEM_TYPES - 1)))
        val_p1 = jax.random.uniform(
            k_val1, (ITEM_TYPES,),
            minval=1.0,
            maxval=float(MAX_TOTAL_VALUATION - (ITEM_TYPES - 1)))

        # Random starting player
        starting_player = jax.random.randint(k_player, (), 0, 2)

        state = BargainingState(
            pool=pool,
            valuations_p0=val_p0,
            valuations_p1=val_p1,
            last_offer=jnp.zeros(ITEM_TYPES, dtype=jnp.int32),
            num_offers=jnp.int32(0),
            curr_player=starting_player,
            agreement_reached=jnp.bool_(False),
            offering_player=jnp.int32(-1),
            game_over=jnp.bool_(False),
            returns_p0=jnp.float32(0.0),
            returns_p1=jnp.float32(0.0),
            time=jnp.int32(0),
        )

        obs = self.get_obs(state, params)
        return obs, state

    def get_obs(self, state, params=None, key=None):
        """Observation: [agreement(1), num_offers(1), pool(3), valuation(3), last_offer(3)]."""
        agreement = jnp.array([state.agreement_reached.astype(jnp.float32)])
        num_offers = jnp.array([state.num_offers.astype(jnp.float32)])
        pool = state.pool.astype(jnp.float32)

        # Valuation for current player
        valuation = jnp.where(
            state.curr_player == 0,
            state.valuations_p0,
            state.valuations_p1)

        last_offer = state.last_offer.astype(jnp.float32)

        return jnp.concatenate([agreement, num_offers, pool, valuation, last_offer])

    def is_terminal(self, state, params):
        return state.game_over

    def legal_action_mask(self, state):
        """Returns shape (NUM_ACTIONS,) mask."""
        # All offers where each item count <= pool count are legal
        offer_legal = jnp.all(OFFER_MAP <= state.pool[None, :], axis=1)  # (num_offers,)

        # Accept is legal only after first offer
        accept_legal = (state.num_offers > 0).astype(jnp.float32)

        mask = jnp.concatenate([
            offer_legal.astype(jnp.float32),
            jnp.array([accept_legal])
        ])

        # If game is over, no actions legal
        mask = jnp.where(state.game_over, jnp.zeros_like(mask), mask)
        return mask

    @property
    def name(self):
        return "BargainingGeneralized"

    @property
    def num_actions(self):
        return NUM_ACTIONS

    def action_space(self, params=None):
        return spaces.Discrete(NUM_ACTIONS)

    def observation_space(self, params=None):
        return spaces.Box(
            low=-jnp.inf, high=jnp.inf,
            shape=(OBS_DIM,),
            dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})

    # === Additional methods for SingleAgentWrapper ===

    def get_obs_for_player(self, state, player, params=None):
        """Get observation for a specific player."""
        # Swap valuation based on player
        modified_state = state.replace(curr_player=player)
        return self.get_obs(modified_state, params)

    def get_returns(self, state):
        return jnp.array([state.returns_p0, state.returns_p1])

    def apply_action(self, state, action, params):
        """Apply action and return new state only."""
        action = jnp.int32(action)
        is_accept = (action == ACCEPT_IDX) & (state.num_offers > 0)

        offering_player_if_accept = 1 - state.curr_player
        offer_items = state.last_offer
        leftover_items = state.pool - offer_items

        val_p0 = state.valuations_p0
        val_p1 = state.valuations_p1

        reward_offering = jnp.dot(
            jnp.where(offering_player_if_accept == 0, val_p0, val_p1).astype(jnp.float32),
            offer_items.astype(jnp.float32))
        reward_other = jnp.dot(
            jnp.where(offering_player_if_accept == 0, val_p1, val_p0).astype(jnp.float32),
            leftover_items.astype(jnp.float32))

        returns_p0_accept = jnp.where(
            offering_player_if_accept == 0, reward_offering, reward_other)
        returns_p1_accept = jnp.where(
            offering_player_if_accept == 0, reward_other, reward_offering)

        offer_idx = jnp.clip(action, 0, NUM_OFFERS - 1)
        new_offer = OFFER_MAP[offer_idx]
        new_num_offers = state.num_offers + 1
        max_exceeded = new_num_offers > params.max_game_length

        return BargainingState(
            pool=state.pool,
            valuations_p0=state.valuations_p0,
            valuations_p1=state.valuations_p1,
            last_offer=jnp.where(is_accept, state.last_offer, new_offer),
            num_offers=jnp.where(is_accept, state.num_offers, new_num_offers),
            curr_player=1 - state.curr_player,
            agreement_reached=is_accept,
            offering_player=jnp.where(
                is_accept, offering_player_if_accept, state.offering_player),
            game_over=is_accept | max_exceeded,
            returns_p0=jnp.where(is_accept, returns_p0_accept, jnp.float32(0.0)),
            returns_p1=jnp.where(is_accept, returns_p1_accept, jnp.float32(0.0)),
            time=state.time + 1,
        )
