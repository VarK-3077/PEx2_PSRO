"""Generic OpenSpiel → gymnax wrapper via jax.pure_callback.

Wraps ANY OpenSpiel game as a gymnax-compatible environment by using
jax.pure_callback to call OpenSpiel's Python/C++ game logic from within
JIT'd code.

Limitations:
  - vmap runs callbacks sequentially (no GPU env parallelism)
  - Serialization overhead per step
  - ~2-3x faster than raw Python loop (JIT removes per-step dispatch overhead)

Benefit: Any OpenSpiel game works immediately without writing JAX code.

Usage:
    env = OpenSpielCallbackEnv("kuhn_poker", {})
    obs, state = env.reset(key, env.default_params)
    obs, state, reward, done, info = env.step(key, state, action, env.default_params)
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from functools import partial

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams

import pyspiel


# Max serialized state size in bytes (padded)
MAX_STATE_BYTES = 4096


@struct.dataclass
class CallbackState:
    serialized: jnp.int32        # shape (MAX_STATE_BYTES,) — encoded state bytes
    serial_len: jnp.int32        # actual length of serialized state
    curr_player: jnp.int32
    returns: jnp.float32         # shape (num_players,)
    done: jnp.bool_
    time: jnp.int32


@struct.dataclass
class CallbackParams(EnvParams):
    max_steps_in_episode: int = 100


def _str_to_ints(s, max_len=MAX_STATE_BYTES):
    """Convert string to fixed-size int32 array (ASCII encoding)."""
    encoded = np.array([ord(c) for c in s], dtype=np.int32)
    padded = np.zeros(max_len, dtype=np.int32)
    padded[:min(len(encoded), max_len)] = encoded[:max_len]
    return padded, len(encoded)


def _ints_to_str(arr, length):
    """Convert int32 array back to string."""
    return ''.join(chr(int(c)) for c in arr[:int(length)])


class OpenSpielCallbackEnv(Environment[CallbackState, CallbackParams]):
    """Generic wrapper for any OpenSpiel game via pure_callback.

    State is serialized as a fixed-size int array. Each step deserializes,
    applies the action via OpenSpiel, and re-serializes.
    """

    def __init__(self, game_name, game_params=None, use_observation=True):
        super().__init__()
        self._game_name = game_name
        self._game_params = game_params or {}
        self._use_observation = use_observation

        # Create a temporary game to get dimensions
        game = pyspiel.load_game(game_name, self._game_params)
        self._num_players = game.num_players()
        self._num_actions = game.num_distinct_actions()

        if use_observation:
            self._obs_size = game.observation_tensor_size()
        else:
            self._obs_size = game.information_state_tensor_size()

        self._obs_dim = self._obs_size + self._num_actions  # mask + state
        self._max_game_length = game.max_game_length() if game.max_game_length() > 0 else 100

    @property
    def default_params(self) -> CallbackParams:
        return CallbackParams(max_steps_in_episode=self._max_game_length)

    def _python_reset(self):
        """Python callback for reset. Returns (serialized, serial_len, curr_player, obs, legal_mask)."""
        game = pyspiel.load_game(self._game_name, self._game_params)
        state = game.new_initial_state()

        # Handle chance nodes
        while state.is_chance_node():
            outcomes, probs = zip(*state.chance_outcomes())
            action = np.random.choice(outcomes, p=probs)
            state.apply_action(int(action))

        serialized, serial_len = _str_to_ints(state.serialize())

        if state.is_terminal():
            cp = -1
            obs = np.zeros(self._obs_size, dtype=np.float32)
            mask = np.zeros(self._num_actions, dtype=np.float32)
        else:
            cp = state.current_player()
            if self._use_observation:
                obs = np.array(state.observation_tensor(cp), dtype=np.float32)
            else:
                obs = np.array(state.information_state_tensor(cp), dtype=np.float32)
            legal = state.legal_actions(cp)
            mask = np.zeros(self._num_actions, dtype=np.float32)
            mask[legal] = 1.0

        returns = np.array(state.returns(), dtype=np.float32)

        return (np.array(serialized, dtype=np.int32),
                np.int32(serial_len),
                np.int32(cp),
                np.concatenate([mask, obs]).astype(np.float32),
                returns,
                np.bool_(state.is_terminal()))

    def _python_step(self, serialized, serial_len, action):
        """Python callback for step. Deserialize → apply action → re-serialize."""
        game = pyspiel.load_game(self._game_name, self._game_params)
        state_str = _ints_to_str(serialized, serial_len)
        state = game.deserialize_state(state_str)

        state.apply_action(int(action))

        # Handle chance nodes after action
        while not state.is_terminal() and state.is_chance_node():
            outcomes, probs = zip(*state.chance_outcomes())
            a = np.random.choice(outcomes, p=probs)
            state.apply_action(int(a))

        new_serialized, new_serial_len = _str_to_ints(state.serialize())

        if state.is_terminal():
            cp = -1
            obs = np.zeros(self._obs_size, dtype=np.float32)
            mask = np.zeros(self._num_actions, dtype=np.float32)
        else:
            cp = state.current_player()
            if self._use_observation:
                obs = np.array(state.observation_tensor(cp), dtype=np.float32)
            else:
                obs = np.array(state.information_state_tensor(cp), dtype=np.float32)
            legal = state.legal_actions(cp)
            mask = np.zeros(self._num_actions, dtype=np.float32)
            mask[legal] = 1.0

        returns = np.array(state.returns(), dtype=np.float32)
        rewards = np.array(state.rewards(), dtype=np.float32) if not state.is_terminal() else returns

        return (np.array(new_serialized, dtype=np.int32),
                np.int32(new_serial_len),
                np.int32(cp),
                np.concatenate([mask, obs]).astype(np.float32),
                returns,
                np.bool_(state.is_terminal()),
                rewards.astype(np.float32))

    def step_env(self, key, state, action, params):
        """Step via pure_callback to OpenSpiel."""
        result_shapes = (
            jax.ShapeDtypeStruct((MAX_STATE_BYTES,), jnp.int32),   # serialized
            jax.ShapeDtypeStruct((), jnp.int32),                    # serial_len
            jax.ShapeDtypeStruct((), jnp.int32),                    # curr_player
            jax.ShapeDtypeStruct((self._obs_dim,), jnp.float32),   # obs
            jax.ShapeDtypeStruct((self._num_players,), jnp.float32),# returns
            jax.ShapeDtypeStruct((), jnp.bool_),                    # done
            jax.ShapeDtypeStruct((self._num_players,), jnp.float32),# rewards
        )

        new_ser, new_len, cp, obs, returns, done, rewards = jax.pure_callback(
            self._python_step,
            result_shapes,
            state.serialized, state.serial_len, action,
            vmap_method="sequential",
        )

        new_state = CallbackState(
            serialized=new_ser,
            serial_len=new_len,
            curr_player=cp,
            returns=returns,
            done=done,
            time=state.time + 1,
        )

        # Reward for current player
        reward = rewards[state.curr_player]

        info = {
            "returns_p0": returns[0],
            "returns_p1": returns[1] if self._num_players > 1 else jnp.float32(0.0),
        }

        return obs, new_state, reward, done, info

    def reset_env(self, key, params):
        """Reset via pure_callback."""
        result_shapes = (
            jax.ShapeDtypeStruct((MAX_STATE_BYTES,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((self._obs_dim,), jnp.float32),
            jax.ShapeDtypeStruct((self._num_players,), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.bool_),
        )

        ser, slen, cp, obs, returns, done = jax.pure_callback(
            self._python_reset,
            result_shapes,
            vmap_method="sequential",
        )

        state = CallbackState(
            serialized=ser,
            serial_len=slen,
            curr_player=cp,
            returns=returns,
            done=done,
            time=jnp.int32(0),
        )

        return obs, state

    def get_obs(self, state, params=None, key=None):
        # Can't easily reconstruct obs from serialized state without callback
        # This is only called by SA wrapper which already has obs from step/reset
        return jnp.zeros(self._obs_dim, dtype=jnp.float32)

    def is_terminal(self, state, params):
        return state.done

    def legal_action_mask(self, state):
        """Extract mask from the last observation (stored externally by wrapper)."""
        # The mask is embedded in the observation [mask, info_state]
        # but we don't store obs in state. Return all-ones as fallback.
        return jnp.ones(self._num_actions, dtype=jnp.float32)

    @property
    def name(self):
        return f"Callback_{self._game_name}"

    @property
    def num_actions(self):
        return self._num_actions

    def action_space(self, params=None):
        return spaces.Discrete(self._num_actions)

    def observation_space(self, params=None):
        return spaces.Box(
            low=-jnp.inf, high=jnp.inf,
            shape=(self._obs_dim,),
            dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})

    # === Methods for SA wrapper compatibility ===

    def get_returns(self, state):
        return state.returns

    def apply_action(self, state, action, params):
        """Can't apply without callback — use step_env instead."""
        raise NotImplementedError(
            "CallbackEnv requires step_env with key for pure_callback")
