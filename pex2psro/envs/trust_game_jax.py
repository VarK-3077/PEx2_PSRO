"""JAX-native Trust Game environment (gymnax-compatible).

A 2-player sequential trust/investment game:
  - Player 0 (Investor): chooses investment level from endowment
  - Player 1 (Trustee): receives tripled investment, chooses return fraction

Nash equilibrium: invest 0, return 0% → welfare = endowment (10)
Cooperative optimum: invest max, return fairly → welfare = endowment + 2*max_invest (26)

Different payoff scales per player → tests normalization for asymmetric Ex²PSRO.
"""

import jax
import jax.numpy as jnp
from flax import struct

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


# ============================================================================
# Constants
# ============================================================================

ENDOWMENT = 10
MULTIPLIER = 3
INVEST_LEVELS = jnp.array([0, 2, 4, 6, 8], dtype=jnp.float32)  # 5 actions
RETURN_FRACS = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float32)  # 5 actions
NUM_ACTIONS = 5
OBS_DIM = NUM_ACTIONS  # one-hot of investment choice (or zeros for P0)


# ============================================================================
# State and Params
# ============================================================================

@struct.dataclass
class TrustState:
    invest_action: jnp.int32      # P0's chosen action (0-4), -1 if not yet
    return_action: jnp.int32      # P1's chosen action (0-4), -1 if not yet
    curr_player: jnp.int32        # 0 or 1
    done: jnp.bool_
    returns_p0: jnp.float32
    returns_p1: jnp.float32


@struct.dataclass
class TrustParams(EnvParams):
    max_steps_in_episode: int = 2
    max_game_length: int = 2


# ============================================================================
# Environment
# ============================================================================

class TrustGameEnv(Environment[TrustState, TrustParams]):
    """JAX-native 2-player Trust Game.

    Turn 1: Player 0 chooses investment (5 levels).
    Turn 2: Player 1 sees investment, chooses return fraction (5 levels).
    Game ends. Payoffs computed.
    """

    @property
    def default_params(self) -> TrustParams:
        return TrustParams()

    def step_env(self, key, state, action, params):
        action = jnp.int32(action)

        # Player 0's turn: record investment
        new_invest = jnp.where(state.curr_player == 0, action, state.invest_action)
        # Player 1's turn: record return fraction
        new_return = jnp.where(state.curr_player == 1, action, state.return_action)

        # Check if game ends (P1 just acted)
        new_done = state.curr_player == 1

        # Compute payoffs (only meaningful when done)
        invest_amount = INVEST_LEVELS[new_invest]
        return_frac = RETURN_FRACS[new_return]
        received = MULTIPLIER * invest_amount
        returned = return_frac * received

        p0_payoff = (ENDOWMENT - invest_amount) + returned
        p1_payoff = received - returned

        # Only set returns when actually done
        new_r0 = jnp.where(new_done, p0_payoff, jnp.float32(0.0))
        new_r1 = jnp.where(new_done, p1_payoff, jnp.float32(0.0))

        new_state = TrustState(
            invest_action=new_invest,
            return_action=new_return,
            curr_player=jnp.where(new_done, jnp.int32(1), jnp.int32(1)),
            done=new_done,
            returns_p0=new_r0,
            returns_p1=new_r1,
        )

        # Reward for current player
        reward = jnp.where(state.curr_player == 0,
                           jnp.where(new_done, new_r0, jnp.float32(0.0)),
                           jnp.where(new_done, new_r1, jnp.float32(0.0)))

        obs = self.get_obs(new_state, params)
        info = {"returns_p0": new_r0, "returns_p1": new_r1}
        return obs, new_state, reward, new_done, info

    def reset_env(self, key, params):
        state = TrustState(
            invest_action=jnp.int32(0),
            return_action=jnp.int32(0),
            curr_player=jnp.int32(0),  # P0 (investor) goes first
            done=jnp.bool_(False),
            returns_p0=jnp.float32(0.0),
            returns_p1=jnp.float32(0.0),
        )
        obs = self.get_obs(state, params)
        return obs, state

    def get_obs(self, state, params=None, key=None):
        """Observation: one-hot of investment choice.
        P0 (before acting): all zeros.
        P1 (after P0 acts): one-hot of P0's investment.
        """
        # P1 sees investment; P0 sees zeros (no info yet)
        invest_onehot = jax.nn.one_hot(state.invest_action, NUM_ACTIONS)
        obs = jnp.where(state.curr_player == 1, invest_onehot,
                        jnp.zeros(NUM_ACTIONS))
        return obs.astype(jnp.float32)

    def is_terminal(self, state, params):
        return state.done

    def legal_action_mask(self, state):
        return jnp.ones(NUM_ACTIONS, dtype=jnp.float32)

    def get_returns(self, state):
        return jnp.array([state.returns_p0, state.returns_p1])

    def apply_action(self, state, action, params):
        """For SingleAgentWrapper compatibility."""
        action = jnp.int32(action)
        new_invest = jnp.where(state.curr_player == 0, action, state.invest_action)
        new_return = jnp.where(state.curr_player == 1, action, state.return_action)
        new_done = state.curr_player == 1

        invest_amount = INVEST_LEVELS[new_invest]
        return_frac = RETURN_FRACS[new_return]
        received = MULTIPLIER * invest_amount
        returned = return_frac * received

        return TrustState(
            invest_action=new_invest,
            return_action=new_return,
            curr_player=jnp.where(new_done, jnp.int32(1), jnp.int32(1)),
            done=new_done,
            returns_p0=jnp.where(new_done,
                                 (ENDOWMENT - invest_amount) + returned,
                                 jnp.float32(0.0)),
            returns_p1=jnp.where(new_done,
                                 received - returned,
                                 jnp.float32(0.0)),
        )

    def get_obs_for_player(self, state, player, params=None):
        modified = state.replace(curr_player=jnp.int32(player))
        return self.get_obs(modified, params)

    @property
    def name(self):
        return "TrustGame"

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
