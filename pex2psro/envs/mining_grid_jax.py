"""JAX-native Cooperative Mining Grid (gymnax-compatible).

8x8 grid, 2 players, 30 steps (15 per player, alternating turns).
Terminal rewards based on final positions.

Layout:
    .  GOLD(1,1) .       .       .       .  P0cop(1,6) .
    .       .       .       .       .       .       .       .
    .       .       .       .       .       .       .       .
    .  P0(3,1)  .       .       .       .       .       .
    .       .       .       .       .       .  P1(4,6)  .
    .       .       .       .       .       .       .       .
    .  P1cop(6,1) .     .       .       .  SILVER(6,6) .
    .       .       .       .       .       .       .       .

Three Nash equilibria:
  - Gold  (both at (1,1)): P0=10, P1=8,  welfare=18
  - Silver(both at (6,6)): P0=6,  P1=8,  welfare=14
  - Copper(each at own):   P0=4,  P1=4,  welfare=8

P0 starts (3,1): dist 3 to gold, 8 to silver, 7 to P0 copper
P1 starts (4,6): dist 8 to gold, 2 to silver, 7 to P1 copper
P0 has full visibility. P1 sees P0 only within Manhattan distance 3.
"""

import jax
import jax.numpy as jnp
from flax import struct

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


GRID_SIZE = 8
NUM_ACTIONS = 5   # up, down, left, right, stay
MAX_STEPS = 30    # 15 per player (alternating)
OBS_DIM = 62      # 8+8+8+8+30 (my_pos + opp_pos + timestep)

# Resource positions
GOLD_ROW, GOLD_COL = 1, 1
SILVER_ROW, SILVER_COL = 6, 6
P0_COPPER_ROW, P0_COPPER_COL = 1, 6
P1_COPPER_ROW, P1_COPPER_COL = 6, 1

# Starting positions
P0_START_ROW, P0_START_COL = 3, 1
P1_START_ROW, P1_START_COL = 4, 6

# Rewards (terminal only, require both players for gold/silver)
GOLD_REWARD_P0 = 10.0
GOLD_REWARD_P1 = 8.0
SILVER_REWARD_P0 = 6.0
SILVER_REWARD_P1 = 8.0
P0_COPPER_REWARD = 4.0
P1_COPPER_REWARD = 4.0

# P1 visibility (Manhattan distance)
VISIBILITY_RANGE = 3

# Movement deltas: up, down, left, right, stay
DR = jnp.array([-1, 1, 0, 0, 0], dtype=jnp.int32)
DC = jnp.array([0, 0, -1, 1, 0], dtype=jnp.int32)


@struct.dataclass
class MiningGridState:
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
class MiningGridParams(EnvParams):
    max_steps_in_episode: int = MAX_STEPS
    max_game_length: int = MAX_STEPS


def _compute_rewards(p0_row, p0_col, p1_row, p1_col):
    """Terminal rewards based on final positions."""
    both_at_gold = ((p0_row == GOLD_ROW) & (p0_col == GOLD_COL) &
                    (p1_row == GOLD_ROW) & (p1_col == GOLD_COL))
    both_at_silver = ((p0_row == SILVER_ROW) & (p0_col == SILVER_COL) &
                      (p1_row == SILVER_ROW) & (p1_col == SILVER_COL))
    p0_at_copper = (p0_row == P0_COPPER_ROW) & (p0_col == P0_COPPER_COL)
    p1_at_copper = (p1_row == P1_COPPER_ROW) & (p1_col == P1_COPPER_COL)

    r0 = jnp.where(both_at_gold, GOLD_REWARD_P0,
         jnp.where(both_at_silver, SILVER_REWARD_P0,
         jnp.where(p0_at_copper, P0_COPPER_REWARD, 0.0)))
    r1 = jnp.where(both_at_gold, GOLD_REWARD_P1,
         jnp.where(both_at_silver, SILVER_REWARD_P1,
         jnp.where(p1_at_copper, P1_COPPER_REWARD, 0.0)))
    return r0, r1


class MiningGridEnv(Environment[MiningGridState, MiningGridParams]):
    """JAX-native 2-player Cooperative Mining Grid.

    Observation: [my_pos(16), opp_pos(16), time(30)] = 62 floats
    """

    @property
    def default_params(self) -> MiningGridParams:
        return MiningGridParams()

    def step_env(self, key, state, action, params):
        """Apply one action. Returns obs for the NEXT player to act."""
        new_state = self.apply_action(state, action, params)
        done = self.is_terminal(new_state, params)
        obs = self.get_obs(new_state, params)

        # Reward only at terminal step
        reward = jnp.where(
            done & ~state.done,
            jnp.where(state.curr_player == 0,
                      new_state.returns_p0, new_state.returns_p1),
            0.0)

        info = {
            "returns_p0": new_state.returns_p0,
            "returns_p1": new_state.returns_p1,
        }
        return obs, new_state, reward, done, info

    def reset_env(self, key, params):
        """Reset to initial state. P0 always goes first."""
        state = MiningGridState(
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

    def get_obs(self, state, params=None, key=None):
        """62-dim observation with asymmetric visibility.

        P0 always sees P1's position.
        P1 sees P0 only if Manhattan distance <= VISIBILITY_RANGE.
        """
        is_p0 = state.curr_player == 0
        my_row = jnp.where(is_p0, state.p0_row, state.p1_row)
        my_col = jnp.where(is_p0, state.p0_col, state.p1_col)
        opp_row = jnp.where(is_p0, state.p1_row, state.p0_row)
        opp_col = jnp.where(is_p0, state.p1_col, state.p0_col)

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

    def apply_action(self, state, action, params):
        """Apply action and return new state."""
        action = jnp.int32(action)

        # Move active player
        is_p0 = state.curr_player == 0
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
        final_r0 = jnp.where(state.done, state.returns_p0,
                   jnp.where(new_done, r0, 0.0))
        final_r1 = jnp.where(state.done, state.returns_p1,
                   jnp.where(new_done, r1, 0.0))

        return MiningGridState(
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

    def get_obs_for_player(self, state, player, params=None):
        modified = state.replace(curr_player=jnp.int32(player))
        return self.get_obs(modified, params)

    @property
    def name(self):
        return "MiningGrid"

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
