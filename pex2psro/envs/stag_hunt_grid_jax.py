"""JAX-native Asymmetric Stag Hunt Gridworld (gymnax-compatible).

5x5 grid, 2 players, 14 steps (7 per player, alternating turns).

Layout:
    STAG(0,0) .       .       .       .
      .       .       .       .       .
      .     P0(2,1)   .       .     P0hare(2,4)
      .       .       .     P1(3,3)   .
      .       .       .       .     P1hare(4,4)

Design rationale:
  - P0 (Leader): starts (2,1), 3 moves to stag OR hare. Full visibility.
  - P1 (Follower): starts (3,3), 6 moves to stag, 2 to hare. Partial visibility.
  - P1 must commit to stag early (6 of 7 moves) without seeing P0.
  - P0 can reach stag quickly and wait, but needs P1 to cooperate.
  - PSRO finds hare first (easy, safe) and gets stuck.
  - Ex²PSRO identifies rare stag trajectories and steers toward them.

Two Nash equilibria:
  - Stag (both at (0,0)): P0=10, P1=6, welfare=16
  - Hare (each at own zone): P0=3, P1=3, welfare=6
"""

import jax
import jax.numpy as jnp
from flax import struct

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


# ============================================================================
# Constants
# ============================================================================

GRID_SIZE = 5
NUM_ACTIONS = 5   # up, down, left, right, stay
MAX_STEPS = 14    # 7 per player (alternating)
OBS_DIM = 34      # 5+5+5+5+14 (my_pos + opp_pos + timestep)

# Positions
STAG_ROW, STAG_COL = 0, 0

P0_START_ROW, P0_START_COL = 2, 1  # dist 3 to stag, 3 to hare
P1_START_ROW, P1_START_COL = 3, 3  # dist 6 to stag, 2 to hare

P0_HARE_ROW, P0_HARE_COL = 2, 4   # P0's safe zone
P1_HARE_ROW, P1_HARE_COL = 4, 4   # P1's safe zone

# Rewards
STAG_REWARD_P0 = 10.0
STAG_REWARD_P1 = 6.0
HARE_REWARD = 3.0

# P1 visibility range (Manhattan distance)
VISIBILITY_RANGE = 2

# Movement deltas: up, down, left, right, stay
DR = jnp.array([-1, 1, 0, 0, 0], dtype=jnp.int32)
DC = jnp.array([0, 0, -1, 1, 0], dtype=jnp.int32)


# ============================================================================
# State and Params
# ============================================================================

@struct.dataclass
class StagHuntState:
    p0_row: jnp.int32
    p0_col: jnp.int32
    p1_row: jnp.int32
    p1_col: jnp.int32
    curr_player: jnp.int32
    step_count: jnp.int32
    done: jnp.bool_
    returns_p0: jnp.float32
    returns_p1: jnp.float32


@struct.dataclass
class StagHuntParams(EnvParams):
    max_steps_in_episode: int = MAX_STEPS
    max_game_length: int = MAX_STEPS


# ============================================================================
# Reward computation
# ============================================================================

def _compute_rewards(p0_row, p0_col, p1_row, p1_col):
    """Terminal rewards based on final positions."""
    both_at_stag = ((p0_row == STAG_ROW) & (p0_col == STAG_COL) &
                    (p1_row == STAG_ROW) & (p1_col == STAG_COL))
    p0_at_hare = (p0_row == P0_HARE_ROW) & (p0_col == P0_HARE_COL)
    p1_at_hare = (p1_row == P1_HARE_ROW) & (p1_col == P1_HARE_COL)

    r0 = jnp.where(both_at_stag, STAG_REWARD_P0,
         jnp.where(p0_at_hare, HARE_REWARD, 0.0))
    r1 = jnp.where(both_at_stag, STAG_REWARD_P1,
         jnp.where(p1_at_hare, HARE_REWARD, 0.0))
    return r0, r1


# ============================================================================
# Environment
# ============================================================================

class StagHuntGridEnv(Environment[StagHuntState, StagHuntParams]):
    """JAX-native 2-player asymmetric stag hunt on a 5x5 grid.

    P0 (Leader): full visibility, equal distance to stag and hare.
    P1 (Follower): partial visibility (distance 2), close to hare, far from stag.
    """

    @property
    def default_params(self) -> StagHuntParams:
        return StagHuntParams()

    def step_env(self, key, state, action, params):
        action = jnp.int32(action)
        new_state = self.apply_action(state, action, params)

        done = new_state.done
        reward = jnp.where(state.curr_player == 0,
                           new_state.returns_p0, new_state.returns_p1)
        reward = jnp.where(done, reward, 0.0)
        obs = self.get_obs(new_state, params)
        info = {"returns_p0": new_state.returns_p0,
                "returns_p1": new_state.returns_p1}
        return obs, new_state, reward, done, info

    def reset_env(self, key, params):
        state = StagHuntState(
            p0_row=jnp.int32(P0_START_ROW),
            p0_col=jnp.int32(P0_START_COL),
            p1_row=jnp.int32(P1_START_ROW),
            p1_col=jnp.int32(P1_START_COL),
            curr_player=jnp.int32(0),
            step_count=jnp.int32(0),
            done=jnp.bool_(False),
            returns_p0=jnp.float32(0.0),
            returns_p1=jnp.float32(0.0),
        )
        obs = self.get_obs(state, params)
        return obs, state

    def apply_action(self, state, action, params):
        """Pure state transition for SA wrapper."""
        action = jnp.int32(action)
        is_p0 = state.curr_player == 0

        # Move active player, clip to grid bounds
        new_p0_row = jnp.where(is_p0,
            jnp.clip(state.p0_row + DR[action], 0, GRID_SIZE - 1),
            state.p0_row)
        new_p0_col = jnp.where(is_p0,
            jnp.clip(state.p0_col + DC[action], 0, GRID_SIZE - 1),
            state.p0_col)
        new_p1_row = jnp.where(~is_p0,
            jnp.clip(state.p1_row + DR[action], 0, GRID_SIZE - 1),
            state.p1_row)
        new_p1_col = jnp.where(~is_p0,
            jnp.clip(state.p1_col + DC[action], 0, GRID_SIZE - 1),
            state.p1_col)

        new_step = state.step_count + 1
        new_done = state.done | (new_step >= MAX_STEPS)

        # Compute terminal rewards
        r0, r1 = _compute_rewards(new_p0_row, new_p0_col,
                                   new_p1_row, new_p1_col)
        # Only set returns at terminal, preserve if already done
        final_r0 = jnp.where(state.done, state.returns_p0,
                   jnp.where(new_done, r0, 0.0))
        final_r1 = jnp.where(state.done, state.returns_p1,
                   jnp.where(new_done, r1, 0.0))

        return StagHuntState(
            p0_row=new_p0_row,
            p0_col=new_p0_col,
            p1_row=new_p1_row,
            p1_col=new_p1_col,
            curr_player=1 - state.curr_player,
            step_count=new_step,
            done=new_done,
            returns_p0=final_r0,
            returns_p1=final_r1,
        )

    def get_obs(self, state, params=None, key=None):
        """34-dim observation with asymmetric visibility.

        P0 always sees P1's position.
        P1 sees P0 only if Manhattan distance <= 2.
        """
        is_p0 = state.curr_player == 0
        my_row = jnp.where(is_p0, state.p0_row, state.p1_row)
        my_col = jnp.where(is_p0, state.p0_col, state.p1_col)
        opp_row = jnp.where(is_p0, state.p1_row, state.p0_row)
        opp_col = jnp.where(is_p0, state.p1_col, state.p0_col)

        # P0 always sees opponent. P1 only within VISIBILITY_RANGE.
        dist = jnp.abs(my_row - opp_row) + jnp.abs(my_col - opp_col)
        can_see = jnp.where(is_p0, jnp.bool_(True), dist <= VISIBILITY_RANGE)

        obs_my_row = jax.nn.one_hot(my_row, GRID_SIZE)
        obs_my_col = jax.nn.one_hot(my_col, GRID_SIZE)
        obs_opp_row = jnp.where(can_see,
            jax.nn.one_hot(opp_row, GRID_SIZE), jnp.zeros(GRID_SIZE))
        obs_opp_col = jnp.where(can_see,
            jax.nn.one_hot(opp_col, GRID_SIZE), jnp.zeros(GRID_SIZE))
        obs_time = jax.nn.one_hot(
            jnp.minimum(state.step_count, MAX_STEPS - 1), MAX_STEPS)

        return jnp.concatenate([
            obs_my_row, obs_my_col,
            obs_opp_row, obs_opp_col,
            obs_time,
        ]).astype(jnp.float32)

    def is_terminal(self, state, params):
        return state.done

    def legal_action_mask(self, state):
        return jnp.ones(NUM_ACTIONS, dtype=jnp.float32)

    def get_returns(self, state):
        return jnp.array([state.returns_p0, state.returns_p1])

    def get_obs_for_player(self, state, player, params=None):
        modified = state.replace(curr_player=jnp.int32(player))
        return self.get_obs(modified, params)

    @property
    def name(self):
        return "StagHuntGrid"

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
