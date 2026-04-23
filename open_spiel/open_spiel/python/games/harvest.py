"""OpenSpiel Python implementation of Harvest (Gathering).

Wraps the JAX-native HarvestEnv (pex2psro.envs.harvest_jax) so a single
mechanics implementation serves both PSRO meta-game simulations (pyspiel
rollouts) and vectorized SAC training (JAX).

Registers two variants: `harvest_dense` and `harvest_sparse`.
"""

import enum

import numpy as np
import pyspiel

# Import JAX env for mechanics (single source of truth).
from pex2psro.envs.harvest_jax import (
    HarvestEnv,
    H as _H, W as _W, VIEW_W as _VIEW_W, VIEW_L as _VIEW_L,
    NUM_ACTIONS as _NUM_ACTIONS, NO_OP as _NO_OP,
    LEFT, FORWARD, RIGHT, BACKWARD, TURN_C, TURN_CC, LASER, NO_OP,
    MAX_GAME_LEN as _MAX_GAME_LEN,
)
import jax
import jax.numpy as jnp

_NUM_PLAYERS = 2
_OBS_DIM = 4 * _VIEW_W * _VIEW_L   # 84
_INFO_STATE_DIM = _H * _W * 4      # 252


# ============================================================================
# Per-variant game registration
# ============================================================================

def _make_game_type(short_name, long_name):
    return pyspiel.GameType(
        short_name=short_name,
        long_name=long_name,
        dynamics=pyspiel.GameType.Dynamics.SIMULTANEOUS,
        chance_mode=pyspiel.GameType.ChanceMode.SAMPLED_STOCHASTIC,
        information=pyspiel.GameType.Information.PERFECT_INFORMATION,
        utility=pyspiel.GameType.Utility.GENERAL_SUM,
        reward_model=pyspiel.GameType.RewardModel.REWARDS,
        max_num_players=_NUM_PLAYERS,
        min_num_players=_NUM_PLAYERS,
        provides_information_state_string=False,
        provides_information_state_tensor=True,
        provides_observation_string=False,
        provides_observation_tensor=True,
        provides_factored_observation_string=False,
        parameter_specification={"rng_seed": -1})


_GAME_TYPE_DENSE = _make_game_type("harvest_dense", "Harvest (Dense map)")
_GAME_TYPE_SPARSE = _make_game_type("harvest_sparse", "Harvest (Sparse map)")


_ACTION_NAMES = {
    LEFT: "LEFT", FORWARD: "FORWARD", RIGHT: "RIGHT", BACKWARD: "BACKWARD",
    TURN_C: "CLOCKWISE", TURN_CC: "COUNTER-CLOCKWISE",
    LASER: "LASER", NO_OP: "NO_OP",
}


class _HarvestGameBase(pyspiel.Game):
    """Shared base for dense/sparse variants."""

    _map_variant = "dense"
    _game_type = _GAME_TYPE_DENSE

    def __init__(self, params=None):
        super().__init__(
            self._game_type,
            pyspiel.GameInfo(
                num_distinct_actions=_NUM_ACTIONS,
                max_chance_outcomes=0,
                num_players=_NUM_PLAYERS,
                min_utility=0.0,
                max_utility=float(_MAX_GAME_LEN),
                utility_sum=None,
                max_game_length=_MAX_GAME_LEN),
            params or {})
        self._jax_env = HarvestEnv(map_variant=self._map_variant)
        self._jax_default_params = self._jax_env.default_params
        # RNG state for new_initial_state — np.random.Generator seeded from
        # `rng_seed` param (-1 = nondeterministic).
        rng_seed = int((params or {}).get("rng_seed", -1))
        if rng_seed == -1:
            self._np_rng = np.random.default_rng()
        else:
            self._np_rng = np.random.default_rng(rng_seed)

    def new_initial_state(self):
        return _HarvestState(self)

    def make_py_observer(self, iig_obs_type=None, params=None):
        return _HarvestObserver(
            iig_obs_type or pyspiel.IIGObservationType(perfect_recall=False),
            params)

    def observation_tensor_shape(self):
        return [_OBS_DIM]

    def information_state_tensor_shape(self):
        return [_INFO_STATE_DIM]


class HarvestDenseGame(_HarvestGameBase):
    _map_variant = "dense"
    _game_type = _GAME_TYPE_DENSE


class HarvestSparseGame(_HarvestGameBase):
    _map_variant = "sparse"
    _game_type = _GAME_TYPE_SPARSE


# ============================================================================
# State — wraps JAX HarvestState
# ============================================================================

class _HarvestState(pyspiel.State):
    """Wraps a JAX HarvestState. apply_actions delegates to JAX transition."""

    def __init__(self, game):
        super().__init__(game)
        self._game = game
        self._jax_env = game._jax_env
        self._jax_params = game._jax_default_params
        self._game_over = False
        self._rewards = np.zeros(_NUM_PLAYERS, dtype=np.float64)
        self._returns = np.zeros(_NUM_PLAYERS, dtype=np.float64)

        # Seed PRNGKey from game's np_rng (draw a 32-bit seed).
        key_seed = int(game._np_rng.integers(0, 2**31 - 1))
        key = jax.random.PRNGKey(key_seed)
        _, self._jax_state = self._jax_env._reset_jit(key, self._jax_params)

    def current_player(self):
        if self._game_over:
            return pyspiel.PlayerId.TERMINAL
        return pyspiel.PlayerId.SIMULTANEOUS

    def _legal_actions(self, player):
        assert 0 <= player < _NUM_PLAYERS
        lasered = bool(self._jax_state.agent_lasered[player] > 0)
        if lasered:
            return [NO_OP]
        return list(range(_NUM_ACTIONS))

    def _apply_action(self, action):
        # Should not be called for simultaneous-move states; kept for safety.
        raise RuntimeError("Harvest is simultaneous; use _apply_actions.")

    def _apply_actions(self, actions):
        assert not self._game_over
        a = jnp.asarray(actions, dtype=jnp.int32)
        new_state = self._jax_env._apply_joint_jit(
            self._jax_state, a, self._jax_params)
        # Per-step rewards = delta of returns
        r0 = float(new_state.returns_p0) - float(self._jax_state.returns_p0)
        r1 = float(new_state.returns_p1) - float(self._jax_state.returns_p1)
        self._rewards[0] = r0
        self._rewards[1] = r1
        self._returns[0] = float(new_state.returns_p0)
        self._returns[1] = float(new_state.returns_p1)
        self._game_over = bool(new_state.game_over)
        self._jax_state = new_state

    def _action_to_string(self, player, action):
        return _ACTION_NAMES.get(int(action), f"?{action}")

    def is_terminal(self):
        return self._game_over

    def rewards(self):
        return self._rewards.tolist()

    def returns(self):
        return self._returns.tolist()

    def __str__(self):
        agent_r = self._jax_state.agent_r.tolist()
        agent_c = self._jax_state.agent_c.tolist()
        locs = list(zip(agent_r, agent_c))
        return (f"step={int(self._jax_state.step_count)} "
                f"agent_locs={locs} returns={self._returns.tolist()}")


# ============================================================================
# Observer
# ============================================================================

class _HarvestObserver:
    """Returns 84-dim (observation) or 252-dim (information_state) tensors."""

    def __init__(self, iig_obs_type, params):
        assert not bool(params)
        self.iig_obs_type = iig_obs_type
        self._perfect_recall = bool(iig_obs_type.perfect_recall)
        dim = _INFO_STATE_DIM if self._perfect_recall else _OBS_DIM
        self.tensor = np.zeros(dim, dtype=np.float32)
        self.dict = {"observation": self.tensor}

    def set_from(self, state, player):
        env = state._jax_env
        jax_state = state._jax_state
        if self._perfect_recall:
            obs = env._info_state_jit(jax_state, int(player))
        else:
            obs = env._obs_for_player_jit(jax_state, int(player))
        np.copyto(self.tensor, np.asarray(obs, dtype=np.float32))

    def string_from(self, state, player):
        return (f"p{player} at ({int(state._jax_state.agent_r[player])},"
                f"{int(state._jax_state.agent_c[player])}) "
                f"dir={int(state._jax_state.agent_dir[player])} "
                f"lasered={int(state._jax_state.agent_lasered[player])}")


# Register both variants
pyspiel.register_game(_GAME_TYPE_DENSE, HarvestDenseGame)
pyspiel.register_game(_GAME_TYPE_SPARSE, HarvestSparseGame)
