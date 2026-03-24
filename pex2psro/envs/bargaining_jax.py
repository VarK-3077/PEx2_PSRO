"""JAX-native Bargaining game environment (gymnax-compatible).

Faithfully ports the C++ OpenSpiel "bargaining" game (Lewis et al., 2017).
Uses pre-loaded instances, proper γ^t discount, and 93-dim observation tensors.

Matches: open_spiel/games/bargaining.cc
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from functools import partial
import itertools

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


# ============================================================================
# Constants matching C++ bargaining.h
# ============================================================================

NUM_ITEM_TYPES = 3
POOL_MAX_NUM_ITEMS = 7
POOL_MIN_NUM_ITEMS = 5
TOTAL_VALUE_ALL_ITEMS = 10
NUM_PLAYERS = 2
DEFAULT_MAX_TURNS = 10
DEFAULT_DISCOUNT = 1.0

# Pre-compute all valid offers (C++ CreateOffers, item 0 varies fastest)
def _create_offers():
    offers = []
    for k in range(POOL_MAX_NUM_ITEMS + 1):
        for j in range(POOL_MAX_NUM_ITEMS + 1):
            for i in range(POOL_MAX_NUM_ITEMS + 1):
                if i + j + k <= POOL_MAX_NUM_ITEMS:
                    offers.append((i, j, k))
    return jnp.array(offers, dtype=jnp.int32)

OFFER_MAP = _create_offers()        # shape (120, 3)
NUM_OFFERS = OFFER_MAP.shape[0]     # 120
ACCEPT_IDX = NUM_OFFERS             # 120
NUM_ACTIONS = NUM_OFFERS + 1        # 121

# Observation tensor: 1 + 11 + 3*8 + 3*11 + 3*8 = 93
OBS_DIM = (1 + (DEFAULT_MAX_TURNS + 1) +
           NUM_ITEM_TYPES * (POOL_MAX_NUM_ITEMS + 1) +
           NUM_ITEM_TYPES * (TOTAL_VALUE_ALL_ITEMS + 1) +
           NUM_ITEM_TYPES * (POOL_MAX_NUM_ITEMS + 1))
assert OBS_DIM == 93

# Information state tensor: 1 + 11 + 3*8 + 3*11 + max_turns*3*8 = 309
INFO_STATE_DIM = (1 + (DEFAULT_MAX_TURNS + 1) +
                  NUM_ITEM_TYPES * (POOL_MAX_NUM_ITEMS + 1) +
                  NUM_ITEM_TYPES * (TOTAL_VALUE_ALL_ITEMS + 1) +
                  DEFAULT_MAX_TURNS * NUM_ITEM_TYPES * (POOL_MAX_NUM_ITEMS + 1))
assert INFO_STATE_DIM == 309

# Default instances from C++ kDefaultInstancesString (bargaining.h:72-92)
# 20 instances: 10 base × 2 symmetric (player values swapped in each pair)
# Format: (pool, p0_values, p1_values)
_DEFAULT_INSTANCES = [
    ([1,2,3], [8,1,0], [4,0,2]),
    ([1,2,3], [4,0,2], [8,1,0]),
    ([1,4,1], [4,1,2], [2,2,0]),
    ([1,4,1], [2,2,0], [4,1,2]),
    ([2,2,1], [1,1,6], [0,4,2]),
    ([2,2,1], [0,4,2], [1,1,6]),
    ([1,4,1], [9,0,1], [2,2,0]),
    ([1,4,1], [2,2,0], [9,0,1]),
    ([1,4,1], [5,1,1], [0,1,6]),
    ([1,4,1], [0,1,6], [5,1,1]),
    ([4,1,1], [2,1,1], [1,0,6]),
    ([4,1,1], [1,0,6], [2,1,1]),
    ([3,1,1], [1,4,3], [0,2,8]),
    ([3,1,1], [0,2,8], [1,4,3]),
    ([1,1,3], [0,1,3], [1,3,2]),
    ([1,1,3], [1,3,2], [0,1,3]),
    ([1,3,1], [2,2,2], [10,0,0]),
    ([1,3,1], [10,0,0], [2,2,2]),
    ([1,2,2], [2,3,1], [4,0,3]),
    ([1,2,2], [4,0,3], [2,3,1]),
]

DEFAULT_POOLS = jnp.array([i[0] for i in _DEFAULT_INSTANCES], dtype=jnp.int32)
DEFAULT_VALUES_P0 = jnp.array([i[1] for i in _DEFAULT_INSTANCES], dtype=jnp.int32)
DEFAULT_VALUES_P1 = jnp.array([i[2] for i in _DEFAULT_INSTANCES], dtype=jnp.int32)
NUM_INSTANCES = len(_DEFAULT_INSTANCES)  # 20


# ============================================================================
# State and Params
# ============================================================================

@struct.dataclass
class BargainingState:
    pool: jnp.int32                # (3,)
    values_p0: jnp.int32           # (3,) — integer valuations
    values_p1: jnp.int32           # (3,)
    offers: jnp.int32              # (max_turns, 3) — padded offer history
    num_offers: jnp.int32          # how many offers made so far
    curr_player: jnp.int32         # 0 or 1
    starting_player: jnp.int32     # who went first (for proposer calculation)
    agreement_reached: jnp.bool_
    discount_acc: jnp.float32      # accumulated discount multiplier
    game_over: jnp.bool_
    returns_p0: jnp.float32
    returns_p1: jnp.float32
    time: jnp.int32                # move_number (chance=0, first action=1, etc.)


@struct.dataclass
class BargainingParams(EnvParams):
    max_game_length: int = DEFAULT_MAX_TURNS
    discount: float = 0.99
    max_steps_in_episode: int = DEFAULT_MAX_TURNS


# ============================================================================
# Helper: cumulative one-hot (thermometer encoding)
# ============================================================================

def _cumulative_onehot(value, max_size):
    """Returns array of size max_size with indices 0..value set to 1.0."""
    return (jnp.arange(max_size) <= value).astype(jnp.float32)


# ============================================================================
# Environment
# ============================================================================

class BargainingEnv(Environment[BargainingState, BargainingParams]):
    """JAX-native 2-player Bargaining game matching C++ OpenSpiel implementation.

    Supports both observation (93-dim, last offer) and information_state
    (309-dim, full offer history) modes.
    Actions: 120 offers + 1 accept = 121 total.
    """

    def __init__(self, use_info_state=False):
        super().__init__()
        self._use_info_state = use_info_state

    @property
    def default_params(self) -> BargainingParams:
        return BargainingParams()

    def step_env(self, key, state, action, params):
        """Apply one action (offer or accept)."""
        action = jnp.int32(action)

        # Discount update: C++ applies at move_number_ >= 3 BEFORE DoApplyAction.
        # move_number_ is the count BEFORE this action is applied (base class
        # increments AFTER DoApplyAction). So move_number_=3 means this is
        # the 4th call to DoApplyAction (chance=0, first_action=1, second=2, third=3).
        # In our JAX env: time=1 after reset (chance resolved), incremented each step.
        # So state.time before step = move_number_ before DoApplyAction.
        # Discount applies when state.time >= 3 (i.e., 3rd+ real action).
        new_time = state.time + 1
        new_discount = jnp.where(
            (state.time >= 3) & (params.discount < 1.0),
            state.discount_acc * params.discount,
            state.discount_acc)

        # --- Accept path ---
        is_accept = (action == ACCEPT_IDX) & (state.num_offers > 0)

        # Proposer formula: C++ line 95
        # ((offers_.size() + 1 + starting_player_) % 2)
        proposer = ((state.num_offers + 1 + state.starting_player) % 2)
        other = 1 - proposer

        # Last offer quantities
        last_offer_idx = jnp.maximum(state.num_offers - 1, 0)
        last_offer = state.offers[last_offer_idx]

        # Proposer's values and other's values
        proposer_values = jnp.where(
            proposer == 0, state.values_p0, state.values_p1)
        other_values = jnp.where(
            proposer == 0, state.values_p1, state.values_p0)

        ret_proposer = jnp.dot(
            proposer_values.astype(jnp.float32),
            last_offer.astype(jnp.float32))
        ret_other = jnp.dot(
            other_values.astype(jnp.float32),
            (state.pool - last_offer).astype(jnp.float32))

        # Apply discount
        ret_proposer = ret_proposer * new_discount
        ret_other = ret_other * new_discount

        # Assign to p0/p1
        ret_p0_accept = jnp.where(proposer == 0, ret_proposer, ret_other)
        ret_p1_accept = jnp.where(proposer == 0, ret_other, ret_proposer)

        # --- Offer path ---
        offer_idx = jnp.clip(action, 0, NUM_OFFERS - 1)
        new_offer = OFFER_MAP[offer_idx]

        # Write offer into history
        new_offers = state.offers.at[state.num_offers].set(new_offer)
        new_num_offers = state.num_offers + 1

        # Terminal: num_offers >= max_turns
        offer_terminal = new_num_offers >= params.max_game_length

        # --- Combine paths ---
        new_state = BargainingState(
            pool=state.pool,
            values_p0=state.values_p0,
            values_p1=state.values_p1,
            offers=jnp.where(is_accept, state.offers, new_offers),
            num_offers=jnp.where(is_accept, state.num_offers, new_num_offers),
            curr_player=jnp.where(is_accept, state.curr_player,
                                  1 - state.curr_player),
            starting_player=state.starting_player,
            agreement_reached=is_accept,
            discount_acc=new_discount,
            game_over=state.game_over | is_accept | (jnp.where(is_accept, False, offer_terminal)),
            returns_p0=jnp.where(state.game_over, state.returns_p0,
                                 jnp.where(is_accept, ret_p0_accept, jnp.float32(0.0))),
            returns_p1=jnp.where(state.game_over, state.returns_p1,
                                 jnp.where(is_accept, ret_p1_accept, jnp.float32(0.0))),
            time=new_time,
        )

        done = new_state.game_over

        # Reward = terminal returns for the player who just acted
        reward_p0 = jnp.where(done, new_state.returns_p0, jnp.float32(0.0))
        reward_p1 = jnp.where(done, new_state.returns_p1, jnp.float32(0.0))
        reward = jnp.where(state.curr_player == 0, reward_p0, reward_p1)

        obs = self.get_obs(new_state, params)

        info = {
            "returns_p0": new_state.returns_p0,
            "returns_p1": new_state.returns_p1,
        }

        return obs, new_state, reward, done, info

    def reset_env(self, key, params):
        """Reset: sample instance and starting player (chance node resolution)."""
        # Symmetric: 40 outcomes = 20 instances × 2 starting players
        # C++ line 424-426: action = 2*i + j
        chance_action = jax.random.randint(key, (), 0, NUM_INSTANCES * 2)
        instance_idx = chance_action // 2
        starting_player = chance_action % 2

        pool = DEFAULT_POOLS[instance_idx]
        values_p0 = DEFAULT_VALUES_P0[instance_idx]
        values_p1 = DEFAULT_VALUES_P1[instance_idx]

        state = BargainingState(
            pool=pool,
            values_p0=values_p0,
            values_p1=values_p1,
            offers=jnp.zeros((DEFAULT_MAX_TURNS, NUM_ITEM_TYPES),
                             dtype=jnp.int32),
            num_offers=jnp.int32(0),
            curr_player=starting_player,
            starting_player=starting_player,
            agreement_reached=jnp.bool_(False),
            discount_acc=jnp.float32(1.0),
            game_over=jnp.bool_(False),
            returns_p0=jnp.float32(0.0),
            returns_p1=jnp.float32(0.0),
            time=jnp.int32(1),  # move_number 0 was the chance node
        )

        obs = self.get_obs(state, params)
        return obs, state

    def get_obs(self, state, params=None, key=None):
        """Return observation for curr_player.

        93-dim (observation) or 309-dim (information_state) depending on mode.
        """
        if self._use_info_state:
            return self._get_info_state(state)
        return self._get_observation(state)

    def _get_obs_common(self, state, obs, offset):
        """Encode the shared prefix: agreement, offer count, pool, values."""
        # 1. Agreement reached? (1 element)
        obs = obs.at[offset].set(state.agreement_reached.astype(jnp.float32))
        offset += 1

        # 2. Offer count — C++ uses ABSOLUTE index
        obs = obs.at[state.num_offers].set(1.0)
        offset += DEFAULT_MAX_TURNS + 1  # 11

        # 3. Pool — cumulative one-hot per item (3 × 8)
        for i in range(NUM_ITEM_TYPES):
            cum = _cumulative_onehot(state.pool[i], POOL_MAX_NUM_ITEMS + 1)
            obs = obs.at[offset:offset + POOL_MAX_NUM_ITEMS + 1].set(cum)
            offset += POOL_MAX_NUM_ITEMS + 1

        # 4. Current player's values — cumulative one-hot per item (3 × 11)
        my_values = jnp.where(
            state.curr_player == 0, state.values_p0, state.values_p1)
        for i in range(NUM_ITEM_TYPES):
            cum = _cumulative_onehot(
                my_values[i], TOTAL_VALUE_ALL_ITEMS + 1)
            obs = obs.at[offset:offset + TOTAL_VALUE_ALL_ITEMS + 1].set(cum)
            offset += TOTAL_VALUE_ALL_ITEMS + 1

        return obs, offset

    def _get_observation(self, state):
        """93-dim observation: shared prefix + last offer only."""
        obs = jnp.zeros(OBS_DIM, dtype=jnp.float32)
        obs, offset = self._get_obs_common(state, obs, 0)

        # 5. Last offer — cumulative one-hot per item (3 × 8)
        has_offers = state.num_offers > 0
        last_offer_idx = jnp.maximum(state.num_offers - 1, 0)
        last_offer = state.offers[last_offer_idx]
        for i in range(NUM_ITEM_TYPES):
            cum = _cumulative_onehot(
                last_offer[i], POOL_MAX_NUM_ITEMS + 1)
            cum = jnp.where(has_offers, cum, jnp.zeros_like(cum))
            obs = obs.at[offset:offset + POOL_MAX_NUM_ITEMS + 1].set(cum)
            offset += POOL_MAX_NUM_ITEMS + 1

        return obs

    def _get_info_state(self, state):
        """309-dim information state: shared prefix + ALL offers history.

        Matches C++ InformationStateTensor (bargaining.cc:244-299).
        """
        obs = jnp.zeros(INFO_STATE_DIM, dtype=jnp.float32)
        obs, offset = self._get_obs_common(state, obs, 0)

        # 5. All offers — cumulative one-hot per item per turn
        #    (max_turns × 3 × 8 = 240)
        for k in range(DEFAULT_MAX_TURNS):
            has_offer = k < state.num_offers
            offer = state.offers[k]
            for i in range(NUM_ITEM_TYPES):
                cum = _cumulative_onehot(
                    offer[i], POOL_MAX_NUM_ITEMS + 1)
                cum = jnp.where(has_offer, cum, jnp.zeros_like(cum))
                obs = obs.at[offset:offset + POOL_MAX_NUM_ITEMS + 1].set(cum)
                offset += POOL_MAX_NUM_ITEMS + 1

        return obs

    def is_terminal(self, state, params):
        return state.game_over

    def legal_action_mask(self, state):
        """121-dim mask: legal offers + accept."""
        # Each offer is legal if all quantities <= pool
        offer_legal = jnp.all(OFFER_MAP <= state.pool[None, :], axis=1)

        # Accept is legal only after first offer
        accept_legal = (state.num_offers > 0).astype(jnp.float32)

        mask = jnp.concatenate([
            offer_legal.astype(jnp.float32),
            jnp.array([accept_legal])
        ])

        # If game is over, nothing is legal
        mask = jnp.where(state.game_over, jnp.zeros_like(mask), mask)
        return mask

    @property
    def name(self):
        return "Bargaining"

    @property
    def num_actions(self):
        return NUM_ACTIONS

    def action_space(self, params=None):
        return spaces.Discrete(NUM_ACTIONS)

    def observation_space(self, params=None):
        dim = INFO_STATE_DIM if self._use_info_state else OBS_DIM
        return spaces.Box(
            low=0.0, high=1.0,
            shape=(dim,),
            dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})

    # === Additional methods for SingleAgentWrapper ===

    def get_obs_for_player(self, state, player, params=None):
        modified = state.replace(curr_player=player)
        return self.get_obs(modified, params)

    def get_returns(self, state):
        return jnp.array([state.returns_p0, state.returns_p1])

    def apply_action(self, state, action, params):
        """Apply action, return new state only (for SA wrapper)."""
        action = jnp.int32(action)
        new_time = state.time + 1

        new_discount = jnp.where(
            (state.time >= 3) & (params.discount < 1.0),
            state.discount_acc * params.discount,
            state.discount_acc)

        is_accept = (action == ACCEPT_IDX) & (state.num_offers > 0)

        proposer = ((state.num_offers + 1 + state.starting_player) % 2)
        other = 1 - proposer

        last_offer_idx = jnp.maximum(state.num_offers - 1, 0)
        last_offer = state.offers[last_offer_idx]

        proposer_values = jnp.where(
            proposer == 0, state.values_p0, state.values_p1)
        other_values = jnp.where(
            proposer == 0, state.values_p1, state.values_p0)

        ret_proposer = jnp.dot(
            proposer_values.astype(jnp.float32),
            last_offer.astype(jnp.float32)) * new_discount
        ret_other = jnp.dot(
            other_values.astype(jnp.float32),
            (state.pool - last_offer).astype(jnp.float32)) * new_discount

        ret_p0_accept = jnp.where(proposer == 0, ret_proposer, ret_other)
        ret_p1_accept = jnp.where(proposer == 0, ret_other, ret_proposer)

        offer_idx = jnp.clip(action, 0, NUM_OFFERS - 1)
        new_offer = OFFER_MAP[offer_idx]
        new_offers = state.offers.at[state.num_offers].set(new_offer)
        new_num_offers = state.num_offers + 1
        offer_terminal = new_num_offers >= params.max_game_length

        return BargainingState(
            pool=state.pool,
            values_p0=state.values_p0,
            values_p1=state.values_p1,
            offers=jnp.where(is_accept, state.offers, new_offers),
            num_offers=jnp.where(is_accept, state.num_offers, new_num_offers),
            curr_player=jnp.where(is_accept, state.curr_player,
                                  1 - state.curr_player),
            starting_player=state.starting_player,
            agreement_reached=is_accept,
            discount_acc=new_discount,
            game_over=state.game_over | is_accept | jnp.where(is_accept, False, offer_terminal),
            returns_p0=jnp.where(state.game_over, state.returns_p0,
                                 jnp.where(is_accept, ret_p0_accept, jnp.float32(0.0))),
            returns_p1=jnp.where(state.game_over, state.returns_p1,
                                 jnp.where(is_accept, ret_p1_accept, jnp.float32(0.0))),
            time=new_time,
        )
