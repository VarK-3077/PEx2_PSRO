"""Single-Agent Wrapper: makes a 2-player JAX game env look like a 1-player gymnax env.

Embeds opponent network params in env params. Auto-plays opponent turns
via jax.lax.while_loop. Returns obs/reward only for the training player.

Works with any 2-player game env that implements:
  - step_env(key, state, action, params) → (obs, state, reward, done, info)
  - reset_env(key, params) → (obs, state)
  - get_obs(state, params) → obs
  - is_terminal(state, params) → bool
  - legal_action_mask(state) → mask
  - apply_action(state, action, params) → new_state
  - get_returns(state) → jnp.array([ret_p0, ret_p1])
"""

import jax
import jax.numpy as jnp
from flax import struct
from functools import partial
from typing import Any

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams

from rejax.networks import DiscretePolicy


@struct.dataclass
class SAWrapperState:
    game_state: Any
    training_player: jnp.int32
    time: jnp.int32


@struct.dataclass
class SAWrapperParams(EnvParams):
    game_params: Any = None
    training_player: jnp.int32 = 0
    opponent_params_stack: Any = None  # stacked pytree: each leaf (num_policies, ...)
    meta_probs: Any = None             # shape (num_policies,)
    max_steps_in_episode: int = 100
    opponent_epsilon: float = 0.0      # Probability of opponent taking random action
    gro_alpha: float = 1.0             # GRO: 1.0 = own payoff, <1.0 = blend with opponent's


class SingleAgentWrapper(Environment[SAWrapperState, SAWrapperParams]):
    """Wraps a 2-player JAX game as a single-agent gymnax env.

    The opponent is played by a mixture of frozen policies (meta-strategy).
    Opponent network params are embedded in env params for JIT compatibility.
    """

    def __init__(self, game_env, opponent_network, obs_dim, num_actions,
                 role_onehot=None):
        """
        Args:
            game_env: A 2-player JAX game env (e.g. NaiveMDPEnv)
            opponent_network: rejax DiscretePolicy instance (defines architecture)
            obs_dim: observation dimension (for the game)
            num_actions: number of discrete actions
            role_onehot: If not None, jnp array of shape (num_players,) appended to obs
                for role-conditioned BC mode.
        """
        super().__init__()
        self.game_env = game_env
        self.opponent_network = opponent_network
        self._obs_dim = obs_dim
        self._num_actions = num_actions
        self._role_onehot = role_onehot

    @property
    def default_params(self) -> SAWrapperParams:
        return SAWrapperParams(
            game_params=self.game_env.default_params,
        )

    def _make_masked_obs(self, game_state, params):
        """Return [legal_action_mask, (role_onehot,) game_obs] concatenation."""
        game_obs = self.game_env.get_obs(game_state, params.game_params)
        legal_mask = self.game_env.legal_action_mask(game_state)
        if self._role_onehot is not None:
            return jnp.concatenate([legal_mask, self._role_onehot, game_obs])
        return jnp.concatenate([legal_mask, game_obs])

    def step_env(self, key, state, action, params):
        """Step: apply training player's action, then auto-play opponent turns."""
        action = jnp.int32(action)
        game_state = state.game_state
        tp = params.training_player

        # 1. Mask training player's action to legal actions
        legal_mask = self.game_env.legal_action_mask(game_state)
        key, mask_key = jax.random.split(key)
        # If action is illegal, resample from legal actions
        fallback_logits = jnp.where(legal_mask > 0, 0.0, -1e9)
        fallback_action = jax.random.categorical(mask_key, fallback_logits)
        action = jnp.where(legal_mask[action] > 0, action, fallback_action)

        # 2. Apply training player's action
        game_state = self.game_env.apply_action(
            game_state, action, params.game_params)

        # Reward from this action (GRO blends own + opponent payoff)
        returns_before = self.game_env.get_returns(state.game_state)
        returns_after_action = self.game_env.get_returns(game_state)
        opp = 1 - tp
        tp_delta = returns_after_action[tp] - returns_before[tp]
        opp_delta = returns_after_action[opp] - returns_before[opp]
        tp_reward = params.gro_alpha * tp_delta + (1 - params.gro_alpha) * opp_delta

        # 3. Auto-play opponent turns until training player's turn or terminal
        def opponent_body(carry):
            gs, key, acc_reward = carry
            key, k1, k2, k3, k4 = jax.random.split(key, 5)

            # Get obs for opponent with mask prefix [mask, game_obs]
            game_obs = self.game_env.get_obs(gs, params.game_params)
            legal_mask = self.game_env.legal_action_mask(gs)
            obs = jnp.concatenate([legal_mask, game_obs])

            # Sample opponent policy from meta-strategy
            idx = jax.random.categorical(
                k1, jnp.log(params.meta_probs + 1e-8))
            sel_params = jax.tree.map(
                lambda p: p[idx], params.opponent_params_stack)

            # Forward pass through opponent network
            dist = self.opponent_network.apply(
                sel_params, obs[None], method="_action_dist")
            logits = jnp.log(dist.probs[0] + 1e-8)

            # Legal action masking
            masked_logits = jnp.where(legal_mask > 0, logits, -1e9)
            policy_action = jax.random.categorical(k2, masked_logits)

            # Opponent epsilon-greedy: with prob ε, take random legal action
            random_logits = jnp.where(legal_mask > 0, 0.0, -1e9)
            random_action = jax.random.categorical(k3, random_logits)
            use_random = jax.random.uniform(k4) < params.opponent_epsilon
            opp_action = jnp.where(use_random, random_action, policy_action)

            # Apply opponent action
            returns_before_opp = self.game_env.get_returns(gs)
            gs = self.game_env.apply_action(gs, opp_action, params.game_params)
            returns_after_opp = self.game_env.get_returns(gs)

            # Accumulate GRO-blended reward from opponent's actions
            tp_delta_opp = returns_after_opp[tp] - returns_before_opp[tp]
            opp_delta_opp = returns_after_opp[1 - tp] - returns_before_opp[1 - tp]
            blended = params.gro_alpha * tp_delta_opp + (1 - params.gro_alpha) * opp_delta_opp
            acc_reward = acc_reward + blended

            return (gs, key, acc_reward)

        def opponent_cond(carry):
            gs, _, _ = carry
            not_terminal = ~self.game_env.is_terminal(gs, params.game_params)
            not_our_turn = gs.curr_player != tp
            return jnp.logical_and(not_terminal, not_our_turn)

        init_carry = (game_state, key, jnp.float32(0.0))
        game_state, _, opp_reward = jax.lax.while_loop(
            opponent_cond, opponent_body, init_carry)

        # Total reward = training player's action reward + rewards during opponent turns
        total_reward = tp_reward + opp_reward

        # 4. Build output
        done = self.game_env.is_terminal(game_state, params.game_params)
        obs = self._make_masked_obs(game_state, params)
        all_returns = self.game_env.get_returns(game_state)

        new_state = SAWrapperState(
            game_state=game_state,
            training_player=tp,
            time=state.time + 1,
        )

        info = {
            "returns_p0": all_returns[0],
            "returns_p1": all_returns[1],
        }

        return obs, new_state, total_reward, done, info

    def reset_env(self, key, params):
        """Reset game and auto-play opponent turns if opponent goes first."""
        key, k1 = jax.random.split(key)
        _, game_state = self.game_env.reset_env(k1, params.game_params)

        tp = params.training_player

        # If opponent goes first, play their turns
        def opponent_body(carry):
            gs, key, _ = carry
            key, k1, k2, k3, k4 = jax.random.split(key, 5)
            game_obs = self.game_env.get_obs(gs, params.game_params)
            legal_mask = self.game_env.legal_action_mask(gs)
            obs = jnp.concatenate([legal_mask, game_obs])

            idx = jax.random.categorical(
                k1, jnp.log(params.meta_probs + 1e-8))
            sel_params = jax.tree.map(
                lambda p: p[idx], params.opponent_params_stack)

            dist = self.opponent_network.apply(
                sel_params, obs[None], method="_action_dist")
            logits = jnp.log(dist.probs[0] + 1e-8)
            masked_logits = jnp.where(legal_mask > 0, logits, -1e9)
            policy_action = jax.random.categorical(k2, masked_logits)

            random_logits = jnp.where(legal_mask > 0, 0.0, -1e9)
            random_action = jax.random.categorical(k3, random_logits)
            use_random = jax.random.uniform(k4) < params.opponent_epsilon
            opp_action = jnp.where(use_random, random_action, policy_action)

            gs = self.game_env.apply_action(gs, opp_action, params.game_params)
            return (gs, key, jnp.float32(0.0))

        def opponent_cond(carry):
            gs, _, _ = carry
            not_terminal = ~self.game_env.is_terminal(gs, params.game_params)
            not_our_turn = gs.curr_player != tp
            return jnp.logical_and(not_terminal, not_our_turn)

        init_carry = (game_state, key, jnp.float32(0.0))
        game_state, key, _ = jax.lax.while_loop(
            opponent_cond, opponent_body, init_carry)

        # HACK: For one-shot simultaneous games (e.g. matrix games),
        # the opponent loop above is a no-op because curr_player == tp.
        # Sample opponent action from meta-strategy network and inject
        # it into the game state's opp_action field (if it exists).
        if hasattr(self.game_env, '_p0'):  # MatrixGameEnv marker
            key, k1, k2 = jax.random.split(key, 3)
            game_obs = self.game_env.get_obs(game_state, params.game_params)
            legal_mask = self.game_env.legal_action_mask(game_state)
            obs_full = jnp.concatenate([legal_mask, game_obs])
            idx = jax.random.categorical(
                k1, jnp.log(params.meta_probs + 1e-8))
            sel_params = jax.tree.map(
                lambda p: p[idx], params.opponent_params_stack)
            dist = self.opponent_network.apply(
                sel_params, obs_full[None], method="_action_dist")
            logits = jnp.log(dist.probs[0] + 1e-8)
            masked_logits = jnp.where(legal_mask > 0, logits, -1e9)
            opp_action = jax.random.categorical(k2, masked_logits)
            game_state = game_state.replace(opp_action=opp_action)

        obs = self._make_masked_obs(game_state, params)

        state = SAWrapperState(
            game_state=game_state,
            training_player=tp,
            time=jnp.int32(0),
        )

        return obs, state

    def get_obs(self, state, params=None, key=None):
        if params is not None:
            return self._make_masked_obs(state.game_state, params)
        game_obs = self.game_env.get_obs(state.game_state, None)
        mask = self.game_env.legal_action_mask(state.game_state)
        return jnp.concatenate([mask, game_obs])

    def is_terminal(self, state, params):
        return self.game_env.is_terminal(state.game_state, params.game_params)

    @property
    def name(self):
        return f"SA_{self.game_env.name}"

    @property
    def num_actions(self):
        return self._num_actions

    def action_space(self, params=None):
        return spaces.Discrete(self._num_actions)

    def observation_space(self, params=None):
        role_dim = len(self._role_onehot) if self._role_onehot is not None else 0
        return spaces.Box(
            low=-jnp.inf, high=jnp.inf,
            shape=(self._num_actions + role_dim + self._obs_dim,),
            dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})


def make_random_opponent_params(network, obs_dim, num_policies=1, seed=0):
    """Create random opponent params for testing (before any policies are trained)."""
    rng = jax.random.PRNGKey(seed)
    dummy = jnp.zeros((1, obs_dim))
    keys = jax.random.split(rng, num_policies)

    def init_one(k):
        return network.init(k, dummy, k)

    # vmap over keys to get stacked params
    stacked = jax.vmap(init_one)(keys)
    meta_probs = jnp.ones(num_policies) / num_policies
    return stacked, meta_probs
