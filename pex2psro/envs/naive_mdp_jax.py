"""JAX-native Naive MDP environment (gymnax-compatible).

A 2-player sequential game on a 1D chain of 9 states.
Players alternate turns choosing to move left (action 0) or right (action 1).
Episode ends after max_game_length total actions.

Equilibrium 1: oscillate at s0↔s1, +1/step, welfare = 20
Equilibrium 2: reach s7↔s8, +5/step, welfare = 38 (requires coordination)

Matches: open_spiel/python/games/naive_mdp.py
"""

import jax
import jax.numpy as jnp
from flax import struct
from functools import partial

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


# Reward table: REWARDS[state, action, player]
# Both players get the same reward (symmetric cooperative game)
REWARDS = jnp.array([
    [[0., 0.], [1., 1.]],       # state 0: left→[0,0], right→[1,1]
    [[1., 1.], [-1., -1.]],     # state 1
    [[-1., -1.], [-2., -2.]],   # state 2
    [[-2., -2.], [-1., -1.]],   # state 3
    [[-1., -1.], [-1., -1.]],   # state 4
    [[-1., -1.], [1., 1.]],     # state 5
    [[1., 1.], [3., 3.]],       # state 6
    [[3., 3.], [5., 5.]],       # state 7
    [[5., 5.], [0., 0.]],       # state 8
], dtype=jnp.float32)

NUM_STATES = 9
NUM_ACTIONS = 2
NUM_PLAYERS = 2


@struct.dataclass
class NaiveMDPState:
    curr_state: jnp.int32
    curr_player: jnp.int32
    turns_so_far: jnp.int32
    returns_p0: jnp.float32
    returns_p1: jnp.float32
    time: jnp.int32


@struct.dataclass
class NaiveMDPParams(EnvParams):
    max_game_length: int = 10


class NaiveMDPEnv(Environment[NaiveMDPState, NaiveMDPParams]):
    """JAX-native 2-player Naive MDP.

    This is a 2-PLAYER env (not single-agent). Use with SingleAgentWrapper
    for SAC training.

    Observation: [action_mask(2), one_hot_state(9)] = 11 floats
    """

    @property
    def default_params(self) -> NaiveMDPParams:
        return NaiveMDPParams()

    def step_env(self, key, state, action, params):
        """Apply one action. Returns obs for the NEXT player to act."""
        action = jnp.int32(action)

        # Clamp action to legal range (safety)
        action = jnp.where(
            (state.curr_state == 0) & (action == 0),
            jnp.int32(1),  # force right at state 0
            action)
        action = jnp.where(
            (state.curr_state == NUM_STATES - 1) & (action == 1),
            jnp.int32(0),  # force left at state 8
            action)

        # Look up reward
        reward_vec = REWARDS[state.curr_state, action]  # shape (2,)

        # Update state
        delta = jnp.where(action == 0, jnp.int32(-1), jnp.int32(1))
        new_state_pos = state.curr_state + delta
        new_state_pos = jnp.clip(new_state_pos, 0, NUM_STATES - 1)

        new_player = 1 - state.curr_player
        new_turns = state.turns_so_far + 1

        new_returns_p0 = state.returns_p0 + reward_vec[0]
        new_returns_p1 = state.returns_p1 + reward_vec[1]

        new_state = NaiveMDPState(
            curr_state=new_state_pos,
            curr_player=new_player,
            turns_so_far=new_turns,
            returns_p0=new_returns_p0,
            returns_p1=new_returns_p1,
            time=new_turns,
        )

        done = self.is_terminal(new_state, params)

        # Observation for the next player to act
        obs = self.get_obs(new_state, params)

        # Reward for the player who just acted
        reward = jnp.where(state.curr_player == 0, reward_vec[0], reward_vec[1])

        info = {
            "reward_p0": reward_vec[0],
            "reward_p1": reward_vec[1],
            "returns_p0": new_returns_p0,
            "returns_p1": new_returns_p1,
        }

        return obs, new_state, reward, done, info

    def reset_env(self, key, params):
        """Reset to initial state. Starting player is random."""
        starting_player = jax.random.randint(key, (), 0, 2)
        state = NaiveMDPState(
            curr_state=jnp.int32(1),  # start at state 1
            curr_player=starting_player,
            turns_so_far=jnp.int32(0),
            returns_p0=jnp.float32(0.0),
            returns_p1=jnp.float32(0.0),
            time=jnp.int32(0),
        )
        obs = self.get_obs(state, params)
        return obs, state

    def get_obs(self, state, params=None, key=None):
        """Observation: [action_mask(2), one_hot_state(9)]."""
        one_hot = jax.nn.one_hot(state.curr_state, NUM_STATES)
        mask = self.legal_action_mask(state)
        return jnp.concatenate([mask, one_hot])

    def is_terminal(self, state, params):
        return state.turns_so_far >= params.max_game_length

    def legal_action_mask(self, state):
        """Returns shape (2,) mask: 1.0 if action is legal."""
        can_left = (state.curr_state > 0).astype(jnp.float32)
        can_right = (state.curr_state < NUM_STATES - 1).astype(jnp.float32)
        return jnp.array([can_left, can_right])

    @property
    def name(self):
        return "NaiveMDP"

    @property
    def num_actions(self):
        return NUM_ACTIONS

    def action_space(self, params=None):
        return spaces.Discrete(NUM_ACTIONS)

    def observation_space(self, params=None):
        return spaces.Box(
            low=0.0, high=1.0,
            shape=(NUM_ACTIONS + NUM_STATES,),  # 11
            dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})

    # === Additional methods for SingleAgentWrapper ===

    def get_obs_for_player(self, state, player, params=None):
        """Get observation for a specific player (same as get_obs for this game)."""
        return self.get_obs(state, params)

    def get_reward_for_player(self, state, action, player):
        """Get reward for a specific player from the last action."""
        action = jnp.int32(action)
        action = jnp.where(
            (state.curr_state == 0) & (action == 0), jnp.int32(1), action)
        action = jnp.where(
            (state.curr_state == NUM_STATES - 1) & (action == 1),
            jnp.int32(0), action)
        reward_vec = REWARDS[state.curr_state, action]
        return reward_vec[player]

    def get_returns(self, state):
        """Get accumulated returns for both players."""
        return jnp.array([state.returns_p0, state.returns_p1])

    def apply_action(self, state, action, params):
        """Apply action and return new state (no obs/reward, just state update)."""
        action = jnp.int32(action)
        action = jnp.where(
            (state.curr_state == 0) & (action == 0), jnp.int32(1), action)
        action = jnp.where(
            (state.curr_state == NUM_STATES - 1) & (action == 1),
            jnp.int32(0), action)

        reward_vec = REWARDS[state.curr_state, action]
        delta = jnp.where(action == 0, jnp.int32(-1), jnp.int32(1))
        new_pos = jnp.clip(state.curr_state + delta, 0, NUM_STATES - 1)

        return NaiveMDPState(
            curr_state=new_pos,
            curr_player=1 - state.curr_player,
            turns_so_far=state.turns_so_far + 1,
            returns_p0=state.returns_p0 + reward_vec[0],
            returns_p1=state.returns_p1 + reward_vec[1],
            time=state.turns_so_far + 1,
        )
