"""JAX-native matrix game environment (gymnax-compatible).

Supports any 2-player simultaneous normal-form game.
One-shot: reset samples opponent action, step resolves payoffs.

The opponent's action is pre-sampled during reset (from opponent network
params embedded in env params, like SingleAgentWrapper).
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


@struct.dataclass
class MatrixState:
    opp_action: jnp.int32
    curr_player: jnp.int32    # always 0 (training player acts once)
    done: jnp.bool_
    returns_p0: jnp.float32
    returns_p1: jnp.float32


@struct.dataclass
class MatrixParams(EnvParams):
    max_steps_in_episode: int = 1


class MatrixGameEnv(Environment[MatrixState, MatrixParams]):
    """JAX-native 2-player one-shot matrix game.

    Payoff matrices baked in from OpenSpiel at construction.
    Obs = [1.0] (trivial — no state). All actions always legal.
    """

    def __init__(self, game_name="matrix_pd"):
        super().__init__()
        import pyspiel
        game = pyspiel.load_game(game_name)
        assert game.num_players() == 2

        n = game.num_distinct_actions()
        p0 = np.zeros((n, n), dtype=np.float32)
        p1 = np.zeros((n, n), dtype=np.float32)
        for a0 in range(n):
            for a1 in range(n):
                state = game.new_initial_state()
                state.apply_actions([a0, a1])
                r = state.returns()
                p0[a0, a1] = r[0]
                p1[a0, a1] = r[1]

        self._p0 = jnp.array(p0)
        self._p1 = jnp.array(p1)
        self._n = n

    def step_env(self, key, state, action, params):
        action = jnp.int32(action)
        opp = state.opp_action
        r0 = self._p0[action, opp]
        r1 = self._p1[action, opp]

        new_state = MatrixState(
            opp_action=opp, curr_player=jnp.int32(0),
            done=jnp.bool_(True), returns_p0=r0, returns_p1=r1)
        obs = jnp.ones(1, dtype=jnp.float32)
        reward = r0  # training player reward (overridden by SA wrapper)
        return obs, new_state, reward, jnp.bool_(True), {
            "returns_p0": r0, "returns_p1": r1}

    def reset_env(self, key, params):
        opp = jax.random.randint(key, (), 0, self._n)
        state = MatrixState(
            opp_action=opp, curr_player=jnp.int32(0),
            done=jnp.bool_(False),
            returns_p0=jnp.float32(0.0), returns_p1=jnp.float32(0.0))
        return jnp.ones(1, dtype=jnp.float32), state

    def get_obs(self, state, params=None, key=None):
        return jnp.ones(1, dtype=jnp.float32)

    def is_terminal(self, state, params):
        return state.done

    def legal_action_mask(self, state):
        return jnp.ones(self._n, dtype=jnp.float32)

    def get_returns(self, state):
        return jnp.array([state.returns_p0, state.returns_p1])

    def apply_action(self, state, action, params):
        action = jnp.int32(action)
        opp = state.opp_action
        return MatrixState(
            opp_action=opp, curr_player=jnp.int32(0),
            done=jnp.bool_(True),
            returns_p0=self._p0[action, opp],
            returns_p1=self._p1[action, opp])

    @property
    def name(self):
        return "MatrixGame"

    @property
    def num_actions(self):
        return self._n

    def action_space(self, params=None):
        return spaces.Discrete(self._n)

    def observation_space(self, params=None):
        return spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})

    @property
    def default_params(self):
        return MatrixParams()

    def get_obs_for_player(self, state, player, params=None):
        return jnp.ones(1, dtype=jnp.float32)
