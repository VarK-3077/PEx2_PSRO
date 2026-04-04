"""JAX-native Negotiation Game (gymnax-compatible).

Faithful port of OpenSpiel's negotiation game (Lewis et al., 2017).
Two players negotiate over items with private valuations, communicating
via proposals and utterances.

Game flow per round:
  1. Current player makes a proposal (or accepts last proposal)
  2. Current player makes an utterance (if enabled)
  3. Turn switches to other player

Actions:
  [0, NUM_PROPOSALS-2]: Proposal (base-6 encoding of item quantities)
  [NUM_PROPOSALS-1]:    Accept last proposal
  [NUM_PROPOSALS, NUM_ACTIONS-1]: Utterance (base-5 encoding of symbols)

Terminal when: agreement reached OR max proposals exhausted,
AND the final utterance has been made (if utterances enabled).

Rewards: Proposer gets dot(own_values, proposed_alloc).
         Other gets dot(own_values, pool - proposed_alloc).
         Zero if no agreement.
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from functools import partial

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


# ============================================================================
# Constants (matching OpenSpiel C++ defaults)
# ============================================================================

NUM_ITEMS = 3
MAX_QUANTITY = 5        # per item in pool
MAX_VALUE = 10          # per item per player
MAX_PROPOSALS = 10      # max proposals per episode (kMaxSteps)
NUM_SYMBOLS = 5         # vocabulary size for utterances
UTTERANCE_DIM = 3       # length of each utterance
NUM_PLAYERS = 2

# Action space
_BASE = MAX_QUANTITY + 1  # 6
NUM_PROPOSAL_ACTIONS = _BASE ** NUM_ITEMS  # 216 distinct proposals
ACCEPT_IDX = NUM_PROPOSAL_ACTIONS          # 216 = accept action
NUM_PROPOSALS = NUM_PROPOSAL_ACTIONS + 1   # 217 (proposals + accept)
NUM_UTTERANCES = NUM_SYMBOLS ** UTTERANCE_DIM  # 125
NUM_ACTIONS = NUM_PROPOSALS + NUM_UTTERANCES   # 342

# Observation dimensions
# curr_player(2) + turn_type(2) + terminal_agreement(2)
# + pool(NUM_ITEMS * _BASE) + own_values(NUM_ITEMS * (MAX_VALUE+1))
# + last_proposal(NUM_ITEMS * _BASE) + last_utterance(UTTERANCE_DIM * NUM_SYMBOLS)
OBS_DIM = 2 + 2 + 2 + NUM_ITEMS * _BASE + NUM_ITEMS * (MAX_VALUE + 1) + \
          NUM_ITEMS * _BASE + UTTERANCE_DIM * NUM_SYMBOLS  # 90

# Turn types
TURN_PROPOSAL = 0
TURN_UTTERANCE = 1

# Pre-compute proposal map: action_idx → [q0, q1, q2]
# Base-6 decoding: q0 = idx % 6, q1 = (idx // 6) % 6, q2 = idx // 36
_proposal_map = np.zeros((NUM_PROPOSAL_ACTIONS, NUM_ITEMS), dtype=np.int32)
for i in range(NUM_PROPOSAL_ACTIONS):
    val = i
    for j in range(NUM_ITEMS):
        _proposal_map[i, j] = val % _BASE
        val //= _BASE
PROPOSAL_MAP = jnp.array(_proposal_map)

# Pre-compute utterance map: utt_idx → [s0, s1, s2]
_utterance_map = np.zeros((NUM_UTTERANCES, UTTERANCE_DIM), dtype=np.int32)
for i in range(NUM_UTTERANCES):
    val = i
    for j in range(UTTERANCE_DIM):
        _utterance_map[i, j] = val % NUM_SYMBOLS
        val //= NUM_SYMBOLS
UTTERANCE_MAP = jnp.array(_utterance_map)


# ============================================================================
# State and Params
# ============================================================================

@struct.dataclass
class NegotiationState:
    pool: jnp.int32               # (NUM_ITEMS,) item quantities
    values_p0: jnp.int32          # (NUM_ITEMS,) player 0 valuations
    values_p1: jnp.int32          # (NUM_ITEMS,) player 1 valuations
    max_steps: jnp.int32          # sampled per episode [4, 10]
    proposals: jnp.int32          # (MAX_PROPOSALS, NUM_ITEMS) padded
    num_proposals: jnp.int32      # count of proposals made
    last_utterance: jnp.int32     # (UTTERANCE_DIM,)
    num_utterances: jnp.int32     # count of utterances made
    curr_player: jnp.int32        # 0 or 1
    turn_type: jnp.int32          # TURN_PROPOSAL or TURN_UTTERANCE
    agreement_reached: jnp.bool_
    game_over: jnp.bool_
    returns_p0: jnp.float32
    returns_p1: jnp.float32


@struct.dataclass
class NegotiationParams(EnvParams):
    max_steps_in_episode: int = 2 * MAX_PROPOSALS  # proposals + utterances
    max_game_length: int = 2 * MAX_PROPOSALS


# ============================================================================
# Helper functions
# ============================================================================

def _sample_truncated_poisson(key, lam=7.0, low=4, high=10):
    """Sample from Poisson(lam) truncated to [low, high]."""
    def body(carry):
        key, val, count = carry
        key, subkey = jax.random.split(key)
        val = jnp.int32(jax.random.poisson(subkey, lam))
        return (key, val, count + 1)

    def cond(carry):
        _, val, count = carry
        return ((val < low) | (val > high)) & (count < 100)

    init = (key, jnp.int32(0), jnp.int32(0))
    _, result, _ = jax.lax.while_loop(cond, body, init)
    return jnp.clip(result, low, high)


def _compute_returns(state):
    """Compute terminal returns based on agreement."""
    # Who proposed the last proposal? Proposals alternate: P0 proposes first (idx 0),
    # P1 proposes second (idx 1), etc. Proposer of last = (num_proposals-1) % 2
    # mapped to starting_player. Since P0 always starts:
    # proposer = (num_proposals - 1) % 2, where 0=P0, 1=P1
    last_idx = jnp.maximum(state.num_proposals - 1, 0)
    last_proposal = state.proposals[last_idx]

    proposer = last_idx % 2  # 0 = P0 proposed, 1 = P1 proposed
    # Proposer gets their share, other gets remainder
    proposer_alloc = last_proposal
    other_alloc = state.pool - last_proposal

    p0_alloc = jnp.where(proposer == 0, proposer_alloc, other_alloc)
    p1_alloc = jnp.where(proposer == 0, other_alloc, proposer_alloc)

    r0 = jnp.sum(state.values_p0 * p0_alloc).astype(jnp.float32)
    r1 = jnp.sum(state.values_p1 * p1_alloc).astype(jnp.float32)

    # Zero returns if no agreement
    r0 = jnp.where(state.agreement_reached, r0, 0.0)
    r1 = jnp.where(state.agreement_reached, r1, 0.0)
    return r0, r1


# ============================================================================
# Environment
# ============================================================================

class NegotiationEnv(Environment[NegotiationState, NegotiationParams]):
    """JAX-native 2-player Negotiation Game.

    Observation: 90-dim vector (curr_player, turn_type, terminal/agreement,
    pool, own_values, last_proposal, last_utterance).
    """

    @property
    def default_params(self) -> NegotiationParams:
        return NegotiationParams()

    def step_env(self, key, state, action, params):
        new_state = self.apply_action(state, action, params)
        done = self.is_terminal(new_state, params)
        obs = self.get_obs(new_state, params)

        # Reward only when transitioning to terminal
        r0, r1 = _compute_returns(new_state)
        reward = jnp.where(
            done & ~state.game_over,
            jnp.where(state.curr_player == 0, r0, r1),
            0.0)

        info = {
            "returns_p0": jnp.where(done, r0, 0.0),
            "returns_p1": jnp.where(done, r1, 0.0),
        }
        return obs, new_state, reward, done, info

    def reset_env(self, key, params):
        """Sample game instance (pool, valuations, max_steps) and initialize."""
        k1, k2, k3, k4 = jax.random.split(key, 4)

        # Sample max_steps from truncated Poisson(7) in [4, 10]
        max_steps = _sample_truncated_poisson(k1)

        # Sample pool: each item uniform in [0, MAX_QUANTITY]
        pool = jax.random.randint(k2, (NUM_ITEMS,), 0, MAX_QUANTITY + 1)

        # Sample valuations: each uniform in [0, MAX_VALUE], with sum > 0
        def sample_values(key):
            def body(carry):
                key, vals = carry
                key, subkey = jax.random.split(key)
                vals = jax.random.randint(subkey, (NUM_ITEMS,), 0, MAX_VALUE + 1)
                return (key, vals)
            def cond(carry):
                _, vals = carry
                return jnp.sum(vals) == 0
            init = (key, jnp.zeros(NUM_ITEMS, dtype=jnp.int32))
            _, result = jax.lax.while_loop(cond, body, init)
            return result

        values_p0 = sample_values(k3)
        values_p1 = sample_values(k4)

        state = NegotiationState(
            pool=pool,
            values_p0=values_p0,
            values_p1=values_p1,
            max_steps=max_steps,
            proposals=jnp.zeros((MAX_PROPOSALS, NUM_ITEMS), dtype=jnp.int32),
            num_proposals=jnp.int32(0),
            last_utterance=jnp.zeros(UTTERANCE_DIM, dtype=jnp.int32),
            num_utterances=jnp.int32(0),
            curr_player=jnp.int32(0),
            turn_type=jnp.int32(TURN_PROPOSAL),
            agreement_reached=jnp.bool_(False),
            game_over=jnp.bool_(False),
            returns_p0=jnp.float32(0.0),
            returns_p1=jnp.float32(0.0),
        )
        obs = self.get_obs(state, params)
        return obs, state

    def apply_action(self, state, action, params):
        """Apply proposal, accept, or utterance action. Pure state transition."""
        action = jnp.int32(action)
        is_proposal_turn = state.turn_type == TURN_PROPOSAL

        # === PROPOSAL TURN ===
        is_accept = (action == ACCEPT_IDX) & (state.num_proposals > 0)
        is_new_proposal = is_proposal_turn & ~is_accept

        # Decode proposal (ignored if accept or utterance turn)
        proposal_idx = jnp.minimum(action, NUM_PROPOSAL_ACTIONS - 1)
        new_proposal = PROPOSAL_MAP[proposal_idx]

        # Update proposals array
        new_proposals = jnp.where(
            is_new_proposal,
            state.proposals.at[state.num_proposals].set(new_proposal),
            state.proposals)
        new_num_proposals = jnp.where(
            is_new_proposal,
            state.num_proposals + 1,
            state.num_proposals)

        # Agreement
        new_agreement = state.agreement_reached | (is_proposal_turn & is_accept)

        # After proposal: stay same player, switch to utterance
        post_proposal_player = state.curr_player
        post_proposal_turn = jnp.int32(TURN_UTTERANCE)

        # === UTTERANCE TURN ===
        utt_idx = jnp.minimum(action - NUM_PROPOSALS, NUM_UTTERANCES - 1)
        utt_idx = jnp.maximum(utt_idx, 0)
        new_utterance = UTTERANCE_MAP[utt_idx]

        new_last_utterance = jnp.where(
            ~is_proposal_turn,
            new_utterance,
            state.last_utterance)
        new_num_utterances = jnp.where(
            ~is_proposal_turn,
            state.num_utterances + 1,
            state.num_utterances)

        # After utterance: switch player, back to proposal
        post_utterance_player = 1 - state.curr_player
        post_utterance_turn = jnp.int32(TURN_PROPOSAL)

        # Select based on turn type
        new_curr_player = jnp.where(is_proposal_turn,
                                     post_proposal_player,
                                     post_utterance_player)
        new_turn_type = jnp.where(is_proposal_turn,
                                   post_proposal_turn,
                                   post_utterance_turn)

        # Terminal check: (agreement OR proposals exhausted) AND utterances caught up
        proposals_exhausted = new_num_proposals >= state.max_steps
        terminal_condition = new_agreement | proposals_exhausted
        utterances_caught_up = new_num_utterances >= new_num_proposals
        new_game_over = state.game_over | (terminal_condition & utterances_caught_up)

        # Compute returns at terminal
        temp_state = state.replace(
            proposals=new_proposals,
            num_proposals=new_num_proposals,
            agreement_reached=new_agreement,
        )
        r0, r1 = _compute_returns(temp_state)
        new_returns_p0 = jnp.where(new_game_over & ~state.game_over, r0, state.returns_p0)
        new_returns_p1 = jnp.where(new_game_over & ~state.game_over, r1, state.returns_p1)

        return NegotiationState(
            pool=state.pool,
            values_p0=state.values_p0,
            values_p1=state.values_p1,
            max_steps=state.max_steps,
            proposals=new_proposals,
            num_proposals=new_num_proposals,
            last_utterance=new_last_utterance,
            num_utterances=new_num_utterances,
            curr_player=new_curr_player,
            turn_type=new_turn_type,
            agreement_reached=new_agreement,
            game_over=new_game_over,
            returns_p0=new_returns_p0,
            returns_p1=new_returns_p1,
        )

    def get_obs(self, state, params=None, key=None):
        """90-dim observation matching OpenSpiel's ObservationTensor."""
        # Current player one-hot (2)
        obs_player = jax.nn.one_hot(state.curr_player, NUM_PLAYERS)
        obs_player = jnp.where(state.game_over, jnp.zeros(NUM_PLAYERS), obs_player)

        # Turn type one-hot (2)
        obs_turn = jax.nn.one_hot(state.turn_type, 2)

        # Terminal + agreement status (2)
        obs_status = jnp.array([
            state.game_over.astype(jnp.float32),
            state.agreement_reached.astype(jnp.float32),
        ])

        # Pool: per-item one-hot (NUM_ITEMS * _BASE = 18)
        obs_pool = jax.nn.one_hot(state.pool, _BASE).flatten()

        # Own values: per-item one-hot (NUM_ITEMS * (MAX_VALUE+1) = 33)
        my_values = jnp.where(
            state.curr_player == 0, state.values_p0, state.values_p1)
        obs_values = jax.nn.one_hot(my_values, MAX_VALUE + 1).flatten()

        # Last proposal: per-item one-hot (NUM_ITEMS * _BASE = 18)
        has_proposals = state.num_proposals > 0
        last_idx = jnp.maximum(state.num_proposals - 1, 0)
        last_proposal = state.proposals[last_idx]
        obs_last_proposal = jnp.where(
            has_proposals,
            jax.nn.one_hot(last_proposal, _BASE).flatten(),
            jnp.zeros(NUM_ITEMS * _BASE))

        # Last utterance: per-dim one-hot (UTTERANCE_DIM * NUM_SYMBOLS = 15)
        has_utterances = state.num_utterances > 0
        obs_last_utterance = jnp.where(
            has_utterances,
            jax.nn.one_hot(state.last_utterance, NUM_SYMBOLS).flatten(),
            jnp.zeros(UTTERANCE_DIM * NUM_SYMBOLS))

        return jnp.concatenate([
            obs_player, obs_turn, obs_status,
            obs_pool, obs_values,
            obs_last_proposal, obs_last_utterance,
        ]).astype(jnp.float32)

    def is_terminal(self, state, params):
        return state.game_over

    def legal_action_mask(self, state):
        """342-dim mask. Proposals OR utterances legal, never both."""
        # Terminal: nothing legal
        terminal_mask = jnp.zeros(NUM_ACTIONS)

        # Proposal turn mask
        # Valid proposals: each item qty <= pool qty
        valid_proposals = jnp.all(PROPOSAL_MAP <= state.pool[None, :], axis=1)
        proposal_mask = jnp.zeros(NUM_ACTIONS)
        proposal_mask = proposal_mask.at[:NUM_PROPOSAL_ACTIONS].set(valid_proposals.astype(jnp.float32))
        # Accept: legal only if at least one proposal made
        proposal_mask = proposal_mask.at[ACCEPT_IDX].set(
            (state.num_proposals > 0).astype(jnp.float32))

        # Utterance turn mask: all utterances legal
        utterance_mask = jnp.zeros(NUM_ACTIONS)
        utterance_mask = utterance_mask.at[NUM_PROPOSALS:].set(1.0)

        # Select based on state
        is_proposal = state.turn_type == TURN_PROPOSAL
        active_mask = jnp.where(is_proposal, proposal_mask, utterance_mask)
        return jnp.where(state.game_over, terminal_mask, active_mask)

    def get_returns(self, state):
        return jnp.array([state.returns_p0, state.returns_p1])

    def get_obs_for_player(self, state, player, params=None):
        modified = state.replace(curr_player=jnp.int32(player))
        return self.get_obs(modified, params)

    @property
    def name(self):
        return "Negotiation"

    @property
    def num_actions(self):
        return NUM_ACTIONS

    def action_space(self, params=None):
        return spaces.Discrete(NUM_ACTIONS)

    def observation_space(self, params=None):
        return spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,),
                          dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})
