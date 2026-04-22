"""Standalone discrete SAC+KL trainer using rejax's networks and update logic.

Uses native OpenSpiel rl_environment — no MALib dependency.
Only the actor loss is modified (KL term added per Ex²PSRO Eq. 5-7).

Usage:
    from pex2psro.trainers.sac_kl_jax import train_sac_kl
    result = train_sac_kl(env_id, scenario_configs, num_players, ...)
"""

from typing import Optional
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from rejax.networks import DiscretePolicy, DiscreteQNetwork
from rejax.buffers import Minibatch, ReplayBuffer
import gymnax.environments.spaces as spaces

import pyspiel
from open_spiel.python import rl_environment


# ============================================================================
# Native OpenSpiel env wrapper for standalone SAC training
# ============================================================================

class OpenSpielSACEnv:
    """Single-agent MDP wrapper around native OpenSpiel rl_environment.

    The training player acts; opponents are part of the environment.
    Tracks ALL players' cumulative rewards for welfare buffer.
    """

    def __init__(self, env_id, scenario_configs, num_players,
                 training_player=0, opponent_policy_fn=None,
                 obs_type="observation"):
        # Load game natively via pyspiel
        game_params = scenario_configs or {}
        self._game = pyspiel.load_game(env_id, game_params)

        if obs_type == "observation":
            ot = rl_environment.ObservationType.OBSERVATION
        else:
            ot = rl_environment.ObservationType.INFORMATION_STATE
        self._env = rl_environment.Environment(self._game, observation_type=ot)

        self.num_players = num_players
        self.training_player = training_player
        self.opponent_policy_fn = opponent_policy_fn

        # Get observation and action dimensions from the environment spec
        self._info_state_size = self._env.observation_spec()["info_state"][0]
        self._num_actions = self._env.action_spec()["num_actions"]
        self.obs_dim = self._info_state_size + self._num_actions  # mask + info_state

        self._ep_returns = np.zeros(num_players)
        self._time_step = None
        self._is_turn_based = self._game.get_type().dynamics == \
            pyspiel.GameType.Dynamics.SEQUENTIAL

    @property
    def action_dim(self):
        return self._num_actions

    def _flatten_obs(self, time_step, player):
        """Extract flat observation = [action_mask, info_state] for a player."""
        info_state = np.array(
            time_step.observations["info_state"][player], dtype=np.float32)
        legal_actions = time_step.observations["legal_actions"][player]
        mask = np.zeros(self._num_actions, dtype=np.float32)
        mask[legal_actions] = 1.0
        return np.concatenate([mask, info_state])

    def reset(self):
        self._time_step = self._env.reset()
        self._ep_returns = np.zeros(self.num_players)
        obs = self._play_until_our_turn()
        if obs is None:
            return self.reset()
        return obs

    def _play_until_our_turn(self):
        """Advance through opponent turns, return obs when it's our turn."""
        while not self._time_step.last():
            if self._time_step.is_simultaneous_move():
                # For simultaneous games, it's always "our turn"
                return self._flatten_obs(self._time_step, self.training_player)

            current_player = self._time_step.observations["current_player"]
            if current_player == self.training_player:
                return self._flatten_obs(self._time_step, current_player)

            # Opponent's turn
            flat_obs = self._flatten_obs(self._time_step, current_player)
            if self.opponent_policy_fn is not None:
                action = self.opponent_policy_fn(flat_obs)
            else:
                legal = self._time_step.observations["legal_actions"][current_player]
                action = np.random.choice(legal) if len(legal) > 0 else 0

            self._time_step = self._env.step([int(action)])
            if self._time_step.rewards is not None:
                self._ep_returns += np.array(self._time_step.rewards)

        return None  # game ended during opponent turns

    def step(self, action):
        """Take action for training player, return (obs, reward, done)."""
        if self._time_step.last():
            obs = self.reset()
            return obs, 0.0, False

        if self._is_turn_based:
            self._time_step = self._env.step([int(action)])
        else:
            # Simultaneous: need actions for all players
            actions = []
            for p in range(self.num_players):
                if p == self.training_player:
                    actions.append(int(action))
                elif self.opponent_policy_fn is not None:
                    flat_obs = self._flatten_obs(self._time_step, p)
                    actions.append(int(self.opponent_policy_fn(flat_obs)))
                else:
                    legal = self._time_step.observations["legal_actions"][p]
                    actions.append(int(np.random.choice(legal)))
            self._time_step = self._env.step(actions)

        if self._time_step.rewards is not None:
            self._ep_returns += np.array(self._time_step.rewards)

        reward = self._time_step.rewards[self.training_player] \
            if self._time_step.rewards is not None else 0.0

        if self._time_step.last():
            return np.zeros(self.obs_dim, dtype=np.float32), reward, True

        next_obs = self._play_until_our_turn()
        if next_obs is None:
            return np.zeros(self.obs_dim, dtype=np.float32), reward, True
        return next_obs, reward, False

    def get_episode_returns(self):
        """Get cumulative returns for ALL players. Call after episode ends."""
        return self._ep_returns.copy()


# ============================================================================
# JIT'd update functions (adapted from rejax SAC, + KL term)
# ============================================================================

@partial(jax.jit, static_argnames=("actor", "num_critics"))
def _update_critic(
    critic_ts, actor, actor_params, target_params,
    obs, act, rew, next_obs, done,
    gamma, alpha, num_critics,
):
    """Twin critic update with averaged Q-targets (Ex²PSRO paper)."""
    next_dist = actor.apply(actor_params, next_obs, method="_action_dist")
    next_logprob = jnp.log(next_dist.probs + 1e-8)

    # Averaged Q-targets (Ex²PSRO uses avg, not min)
    next_qs = jax.vmap(lambda p: critic_ts.apply_fn(p, next_obs))(target_params)
    next_q_avg = jnp.mean(next_qs, axis=0)

    # Soft V-target
    next_v = jnp.sum(next_dist.probs * (next_q_avg - alpha * next_logprob), axis=-1)
    target = rew + gamma * (1.0 - done) * next_v

    def loss_fn(params):
        qs = jax.vmap(
            lambda p: jnp.take_along_axis(
                critic_ts.apply_fn(p, obs), act[:, None].astype(jnp.int32), axis=1
            ).squeeze(1)
        )(params)
        return jnp.mean(jnp.sum((qs - target[None]) ** 2, axis=0))

    loss, grads = jax.value_and_grad(loss_fn)(critic_ts.params)
    critic_ts = critic_ts.apply_gradients(grads=grads)
    return critic_ts, loss


@partial(jax.jit, static_argnames=("actor", "critic", "exploration_actor"))
def _update_actor(
    actor_ts, critic_params, ex_params,
    actor, critic, exploration_actor,
    obs, alpha, beta,
):
    """Actor update: SAC entropy + β·KL(π_ex ‖ π_θ)."""

    def loss_fn(params):
        dist = actor.apply(params, obs, method="_action_dist")
        logprob = jnp.log(dist.probs + 1e-8)

        # Q-values (detached)
        qs = jax.vmap(lambda p: critic.apply(p, obs))(critic_params)
        min_q = jnp.min(qs, axis=0)

        # SAC loss: E_π[α log π - Q]
        sac_loss = jnp.sum(dist.probs * (alpha * logprob - min_q), axis=-1).mean()

        # KL(π_ex ‖ π_θ)
        ex_dist = exploration_actor.apply(ex_params, obs, method="_action_dist")
        ex_logprob = jnp.log(ex_dist.probs + 1e-8)
        kl = jnp.sum(ex_dist.probs * (ex_logprob - logprob), axis=-1).mean()

        return sac_loss + beta * kl, (sac_loss, kl)

    grads, (sac_loss, kl) = jax.grad(loss_fn, has_aux=True)(actor_ts.params)
    actor_ts = actor_ts.apply_gradients(grads=grads)
    return actor_ts, sac_loss, kl, actor.apply(
        actor_ts.params, obs, method="_action_dist"
    )


@jax.jit
def _update_alpha(alpha_ts, action_dist, target_entropy):
    logprob = jnp.log(action_dist.probs + 1e-8)

    def loss_fn(params):
        alpha = jnp.exp(params["log_alpha"])
        loss = -alpha * (logprob + target_entropy)
        return jnp.sum(action_dist.probs * loss, axis=-1).mean()

    grads = jax.grad(loss_fn)(alpha_ts.params)
    return alpha_ts.apply_gradients(grads=grads)


@jax.jit
def _polyak_update(params, target_params, polyak):
    return jax.tree.map(
        lambda p, tp: tp * polyak + p * (1 - polyak), params, target_params
    )


# ============================================================================
# Weight conversion: PyTorch state_dict <-> Flax params
# ============================================================================

def pytorch_to_jax(state_dict: dict) -> dict:
    """Convert PyTorch MLP state_dict to rejax DiscretePolicy params.

    Handles naming patterns:
      - net.N.weight / net.N.bias  (imitation_deep.MLP: self.net = nn.Sequential)
      - model.N.weight             (MALib Net)
      - N.weight                   (flat)
    Flax DiscretePolicy: params.features.Dense_0.kernel (in,out), ...
                         params.action_logits.kernel, ...
    """
    layers = {}
    for key, val in state_dict.items():
        if hasattr(val, 'numpy'):
            val = val.cpu().numpy()
        parts = key.split(".")
        for i, p in enumerate(parts):
            try:
                idx = int(p)
                ptype = parts[i + 1]  # "weight" or "bias"
                layers.setdefault(idx, {})[ptype] = val
                break
            except (ValueError, IndexError):
                continue

    sorted_idxs = sorted(layers.keys())
    hidden_layers = sorted_idxs[:-1]
    output_idx = sorted_idxs[-1]

    features = {}
    for i, idx in enumerate(hidden_layers):
        features[f"Dense_{i}"] = {
            "kernel": jnp.array(layers[idx]["weight"].T),
            "bias": jnp.array(layers[idx]["bias"]),
        }

    action_logits = {
        "kernel": jnp.array(layers[output_idx]["weight"].T),
        "bias": jnp.array(layers[output_idx]["bias"]),
    }

    return {"params": {"features": features, "action_logits": action_logits}}


def jax_to_pytorch(params: dict, device="cpu") -> dict:
    """Convert rejax DiscretePolicy params to PyTorch state_dict.

    Output uses 'net.N.weight' naming to match imitation_deep.MLP
    (self.net = nn.Sequential(...)).
    """
    import torch
    state_dict = {}
    features = params["params"]["features"]
    action_logits = params["params"]["action_logits"]

    dense_keys = sorted(
        [k for k in features if k.startswith("Dense_")],
        key=lambda x: int(x.split("_")[1])
    )

    for i, dk in enumerate(dense_keys):
        pt_idx = i * 2  # 0, 2, 4, ... (ReLU layers at 1, 3, 5, ...)
        state_dict[f"net.{pt_idx}.weight"] = torch.tensor(
            np.array(features[dk]["kernel"].T), device=device
        )
        state_dict[f"net.{pt_idx}.bias"] = torch.tensor(
            np.array(features[dk]["bias"]), device=device
        )

    # Output layer
    pt_idx = len(dense_keys) * 2
    state_dict[f"net.{pt_idx}.weight"] = torch.tensor(
        np.array(action_logits["kernel"].T), device=device
    )
    state_dict[f"net.{pt_idx}.bias"] = torch.tensor(
        np.array(action_logits["bias"]), device=device
    )

    return state_dict


# ============================================================================
# Main training function
# ============================================================================

def train_sac_kl(
    env_id: str,
    scenario_configs: dict,
    num_players: int,
    training_player: int,
    opponent_policy_fn,
    exploration_weights: Optional[dict],
    beta: float,
    config: dict,
    obs_type: str = "observation",
) -> dict:
    """Train discrete SAC+KL using rejax networks. Returns trained weights + trajectories.

    Args:
        env_id: OpenSpiel game name (e.g. "naive_mdp")
        scenario_configs: Game parameters (e.g. {"max_game_length": 10})
        num_players: Number of players
        training_player: Which player to train (0-indexed)
        opponent_policy_fn: Callable(flat_obs) -> action for opponents
        exploration_weights: PyTorch state_dict of BC exploration policy, or None
        beta: KL regularization weight (β in paper)
        config: Dict with SAC hyperparameters (hidden_sizes, actor_lr, etc.)
        obs_type: "observation" or "information_state"

    Returns:
        dict with:
            "weights": PyTorch state_dict of trained actor
            "trajectories": list of {"obs": np.array, "actions": np.array}
            "returns": list of np.array(num_players,) per episode
    """
    hidden_sizes = tuple(config.get("hidden_sizes", [50, 50]))
    actor_lr = config.get("actor_lr", 3e-5)
    critic_lr = config.get("critic_lr", 3e-4)
    alpha_lr = config.get("lr", 3e-4)
    gamma = config.get("gamma", 0.99)
    polyak = 1.0 - config.get("tau", 0.005)
    alpha_init = config.get("alpha", 0.01)
    batch_size = config.get("batch_size", 256)
    buffer_size = config.get("buffer_size", 100000)
    total_steps = config.get("total_steps", 100000)
    warmup_steps = config.get("warmup_steps", 1000)
    num_critics = config.get("num_critics", 2)
    target_entropy_ratio = config.get("target_entropy_ratio", 0.98)
    seed = config.get("seed", 42)
    update_every = config.get("update_every", 1)
    log_interval = config.get("log_interval", 10000)

    # Environment (native OpenSpiel)
    env = OpenSpielSACEnv(
        env_id, scenario_configs, num_players,
        training_player=training_player,
        opponent_policy_fn=opponent_policy_fn,
        obs_type=obs_type,
    )
    obs_dim = env.obs_dim
    action_dim = env.action_dim
    target_entropy = -target_entropy_ratio * np.log(1.0 / action_dim)

    # Networks (rejax's JIT-optimized)
    actor = DiscretePolicy(
        action_dim=action_dim,
        hidden_layer_sizes=hidden_sizes,
        activation=jax.nn.elu,
    )
    critic = DiscreteQNetwork(
        action_dim=action_dim,
        hidden_layer_sizes=hidden_sizes,
        activation=jax.nn.elu,
    )
    exploration_actor = DiscretePolicy(
        action_dim=action_dim,
        hidden_layer_sizes=hidden_sizes,
        activation=jax.nn.elu,
    )

    # Init params
    rng = jax.random.PRNGKey(seed)
    rng, rng_a, rng_c, rng_ex = jax.random.split(rng, 4)
    dummy = jnp.zeros((1, obs_dim))

    actor_params = actor.init(rng_a, dummy, rng_a)
    rng_critics = jax.random.split(rng_c, num_critics)
    critic_params = jax.vmap(critic.init, in_axes=(0, None))(rng_critics, dummy)
    target_critic_params = critic_params

    # Exploration policy (from BC weights or random init)
    if exploration_weights is not None:
        ex_params = pytorch_to_jax(exploration_weights)
        # BC network input is info_state only (no action mask prefix).
        # Pad the first layer kernel to match obs_dim = mask_dim + info_state_dim.
        first_kernel = ex_params["params"]["features"]["Dense_0"]["kernel"]
        bc_input_dim = first_kernel.shape[0]
        if bc_input_dim < obs_dim:
            pad_rows = obs_dim - bc_input_dim
            # Prepend zero rows for the action mask dimensions
            padded_kernel = jnp.concatenate(
                [jnp.zeros((pad_rows, first_kernel.shape[1])), first_kernel],
                axis=0)
            ex_params["params"]["features"]["Dense_0"]["kernel"] = padded_kernel
    else:
        ex_params = actor.init(rng_ex, dummy, rng_ex)

    # Optimizers
    actor_ts = TrainState.create(
        apply_fn=actor.apply, params=actor_params,
        tx=optax.adam(learning_rate=actor_lr),
    )
    critic_ts = TrainState.create(
        apply_fn=critic.apply, params=critic_params,
        tx=optax.adam(learning_rate=critic_lr),
    )
    alpha_ts = TrainState.create(
        apply_fn=lambda p, x: None,
        params={"log_alpha": jnp.log(jnp.float32(alpha_init))},
        tx=optax.adam(learning_rate=alpha_lr),
    )

    # Replay buffer (rejax's)
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,))
    act_space = spaces.Discrete(action_dim)
    replay_buffer = ReplayBuffer.empty(buffer_size, obs_space, act_space)

    # Training loop
    obs = env.reset()
    total_reward = 0.0
    ep_reward = 0.0
    ep_count = 0

    # Trajectory collection for welfare buffer
    ep_obs_list = []
    ep_act_list = []
    all_trajectories = []
    all_returns = []

    from pex2psro import ex2_debug as _dbg
    _dbg.dprint(
        "SAC-MODE",
        "mode=sequential env_id={} training_player={} beta={} total_steps={} "
        "warmup={} batch={} update_every={} buffer_size={} num_critics={} "
        "gamma={} alpha_init={} actor_lr={} critic_lr={} ex_from_BC={}".format(
            env_id, training_player, beta, total_steps, warmup_steps,
            batch_size, update_every, buffer_size, num_critics, gamma,
            alpha_init, actor_lr, critic_lr,
            exploration_weights is not None))
    _dbg_window = _dbg.WindowTimer()
    _dbg_update_count = 0
    for step in range(total_steps):
        rng, rng_act = jax.random.split(rng)

        # Extract legal action mask from obs = [mask, info_state]
        legal_mask = obs[:action_dim]
        legal_actions = np.where(legal_mask > 0)[0]

        if step < warmup_steps:
            action = int(np.random.choice(legal_actions)) if len(legal_actions) > 0 else 0
        else:
            # Get action distribution, mask illegal actions, sample
            dist = actor.apply(actor_ts.params, jnp.array(obs)[None], method="_action_dist")
            logits = jnp.log(dist.probs[0] + 1e-8)
            # Mask illegal actions with large negative
            masked_logits = jnp.where(
                jnp.array(legal_mask, dtype=jnp.bool_),
                logits,
                jnp.float32(-1e9))
            probs = jax.nn.softmax(masked_logits)
            action = int(jax.random.categorical(rng_act, jnp.log(probs + 1e-8)))

        ep_obs_list.append(np.array(obs, dtype=np.float32))
        ep_act_list.append(action)

        next_obs, reward, done = env.step(action)

        mb = Minibatch(
            obs=jnp.array(obs),
            action=jnp.int32(action),
            reward=jnp.float32(reward),
            next_obs=jnp.array(next_obs),
            done=jnp.bool_(done),
        )
        replay_buffer = replay_buffer.append(mb)

        ep_reward += reward
        if done:
            total_reward += ep_reward
            ep_count += 1
            all_trajectories.append({
                "obs": np.array(ep_obs_list),
                "actions": np.array(ep_act_list, dtype=np.int64),
            })
            all_returns.append(env.get_episode_returns())
            ep_obs_list = []
            ep_act_list = []
            ep_reward = 0.0
            obs = env.reset()
        else:
            obs = next_obs

        # Gradient updates after warmup, every update_every steps
        if (step >= warmup_steps and
                replay_buffer.num_entries >= batch_size and
                step % update_every == 0):
            rng, rng_sample = jax.random.split(rng)
            batch = replay_buffer.sample(batch_size, rng_sample)
            alpha = jnp.exp(alpha_ts.params["log_alpha"])

            critic_ts, c_loss = _update_critic(
                critic_ts, actor, actor_ts.params, target_critic_params,
                batch.obs, batch.action, batch.reward, batch.next_obs,
                batch.done.astype(jnp.float32),
                gamma, alpha, num_critics,
            )

            actor_ts, a_loss, kl, action_dist = _update_actor(
                actor_ts, critic_ts.params, ex_params,
                actor, critic, exploration_actor,
                batch.obs, alpha, jnp.float32(beta),
            )

            # Alpha auto-tuning disabled — paper uses fixed entropy temperature
            # alpha_ts = _update_alpha(alpha_ts, action_dist, target_entropy)

            target_critic_params = _polyak_update(
                critic_ts.params, target_critic_params, polyak
            )

            # EX2DBG — per-update stats.
            _kl_f = float(kl)
            _sac_f = float(a_loss)
            _c_f = float(c_loss)
            _probs = np.asarray(action_dist.probs)
            _entropy = float(-(_probs * np.log(_probs + 1e-12)).sum(axis=-1).mean())
            _max_prob = float(_probs.max(axis=-1).mean())
            _ex_dist = exploration_actor.apply(
                ex_params, batch.obs, method="_action_dist")
            _ex_probs = np.asarray(_ex_dist.probs)
            _ex_entropy = float(
                -(_ex_probs * np.log(_ex_probs + 1e-12)).sum(axis=-1).mean())
            _dbg_window.add("critic_loss", _c_f)
            _dbg_window.add("sac_actor_loss", _sac_f)
            _dbg_window.add("kl(pi_ex||pi_theta)", _kl_f)
            _dbg_window.add("beta*kl", float(beta) * _kl_f)
            _dbg_window.add("entropy_pi_theta", _entropy)
            _dbg_window.add("entropy_pi_ex", _ex_entropy)
            _dbg_window.add("max_prob_pi_theta", _max_prob)
            _dbg_window.add("alpha", float(alpha))
            _dbg_update_count += 1
            if _dbg_update_count % _dbg.SAC_PRINT_EVERY == 0:
                _dbg_window.dump(
                    "SAC",
                    "env_id={} player={} step={}/{} updates={} beta={} "
                    "buffer_entries={} WINDOW-STATS".format(
                        env_id, training_player, step, total_steps,
                        _dbg_update_count, beta,
                        replay_buffer.num_entries))

        if log_interval > 0 and step > 0 and step % log_interval == 0:
            avg_rew = total_reward / max(ep_count, 1)
            alpha_val = float(jnp.exp(alpha_ts.params["log_alpha"]))
            print(
                f"  SAC step {step}/{total_steps}: "
                f"avg_reward={avg_rew:.2f}, episodes={ep_count}, "
                f"α={alpha_val:.4f}, β={beta:.4f}"
            )

    _dbg.dprint(
        "SAC-END",
        "mode=sequential env_id={} player={} total_updates={} "
        "final_buffer_entries={} final_env_steps={} episodes={} beta={} "
        "avg_reward={:.4f}".format(
            env_id, training_player, _dbg_update_count,
            replay_buffer.num_entries, total_steps, ep_count, beta,
            total_reward / max(ep_count, 1)))
    if _dbg_update_count == 0:
        _dbg.dprint(
            "SAC-END",
            "WARNING: 0 SAC updates — total_steps={} warmup_steps={} "
            "batch={} buffer_entries={} (SAC never updated actor/critic)".format(
                total_steps, warmup_steps, batch_size,
                replay_buffer.num_entries))
    _dbg_window.dump("SAC-END", "final-window flush")

    return {
        "weights": jax_to_pytorch(actor_ts.params),
        "trajectories": all_trajectories,
        "returns": all_returns,
    }


# ============================================================================
# Fully vectorized SAC+KL training (JAX-native envs only)
# ============================================================================

def train_sac_kl_vectorized(
    game_env,
    game_params,
    training_player: int,
    opponent_network,
    opponent_params_stack,
    meta_probs,
    exploration_weights: Optional[dict],
    beta: float,
    config: dict,
) -> dict:
    """Fully vectorized SAC+KL training using JAX-native game env.

    All env stepping + gradient updates run inside JIT on GPU.
    num_envs parallel games run simultaneously via vmap.

    Args:
        game_env: JAX-native game env (e.g. NaiveMDPEnv)
        game_params: Game-specific params dataclass
        training_player: Which player SAC controls (0-indexed)
        opponent_network: rejax DiscretePolicy (architecture for opponent)
        opponent_params_stack: Stacked pytree of opponent params
        meta_probs: jnp.array of meta-strategy probabilities
        exploration_weights: PyTorch state_dict for KL term, or None
        beta: KL regularization weight
        config: SAC hyperparameters dict

    Returns:
        dict with "weights", "trajectories", "returns"
    """
    from pex2psro.envs.sa_wrapper import SingleAgentWrapper, SAWrapperParams

    hidden_sizes = tuple(config.get("hidden_sizes", [50, 50]))
    actor_lr = config.get("actor_lr", 3e-5)
    critic_lr = config.get("critic_lr", 3e-4)
    gamma = config.get("gamma", 0.99)
    polyak = 1.0 - config.get("tau", 0.005)
    alpha_init = config.get("alpha", 0.01)
    batch_size = config.get("batch_size", 256)
    buffer_size = config.get("buffer_size", 100000)
    total_steps = config.get("total_steps", 100000)
    warmup_steps = config.get("warmup_steps", 1000)
    num_critics = config.get("num_critics", 2)
    seed = config.get("seed", 42)
    update_every = config.get("update_every", 1)
    num_envs = config.get("num_envs", 64)
    log_interval = config.get("log_interval", 10000)

    obs_dim = game_env.observation_space().shape[0]
    action_dim = game_env.num_actions

    # Create SA wrapper
    sa_env = SingleAgentWrapper(game_env, opponent_network, obs_dim, action_dim)
    sa_params = SAWrapperParams(
        game_params=game_params,
        training_player=jnp.int32(training_player),
        opponent_params_stack=opponent_params_stack,
        meta_probs=jnp.array(meta_probs),
        max_steps_in_episode=game_params.max_game_length * 2 if hasattr(
            game_params, 'max_game_length') else 100,
    )

    # Vectorized env operations
    vmap_reset = jax.vmap(sa_env.reset, in_axes=(0, None))
    vmap_step = jax.vmap(sa_env.step, in_axes=(0, 0, 0, None))

    # Networks (same as non-vectorized)
    actor = DiscretePolicy(
        action_dim=action_dim,
        hidden_layer_sizes=hidden_sizes,
        activation=jax.nn.elu)
    critic = DiscreteQNetwork(
        action_dim=action_dim,
        hidden_layer_sizes=hidden_sizes,
        activation=jax.nn.elu)
    exploration_actor = DiscretePolicy(
        action_dim=action_dim,
        hidden_layer_sizes=hidden_sizes,
        activation=jax.nn.elu)

    rng = jax.random.PRNGKey(seed)
    rng, rng_a, rng_c, rng_ex = jax.random.split(rng, 4)
    dummy = jnp.zeros((1, obs_dim))

    actor_params = actor.init(rng_a, dummy, rng_a)
    rng_critics = jax.random.split(rng_c, num_critics)
    critic_params = jax.vmap(critic.init, in_axes=(0, None))(rng_critics, dummy)
    target_critic_params = critic_params

    if exploration_weights is not None:
        ex_params = pytorch_to_jax(exploration_weights)
        first_kernel = ex_params["params"]["features"]["Dense_0"]["kernel"]
        bc_input_dim = first_kernel.shape[0]
        if bc_input_dim < obs_dim:
            pad_rows = obs_dim - bc_input_dim
            padded_kernel = jnp.concatenate(
                [jnp.zeros((pad_rows, first_kernel.shape[1])), first_kernel],
                axis=0)
            ex_params["params"]["features"]["Dense_0"]["kernel"] = padded_kernel
    else:
        ex_params = actor.init(rng_ex, dummy, rng_ex)

    actor_ts = TrainState.create(
        apply_fn=actor.apply, params=actor_params,
        tx=optax.adam(learning_rate=actor_lr))
    critic_ts = TrainState.create(
        apply_fn=critic.apply, params=critic_params,
        tx=optax.adam(learning_rate=critic_lr))

    alpha = jnp.float32(alpha_init)

    # Replay buffer
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,))
    act_space = spaces.Discrete(action_dim)
    replay_buffer = ReplayBuffer.empty(buffer_size, obs_space, act_space)

    # Initialize environments
    rng, rng_env = jax.random.split(rng)
    env_keys = jax.random.split(rng_env, num_envs)
    obs_batch, state_batch = vmap_reset(env_keys, sa_params)

    # Simplified trajectory collection — just store all obs/actions/returns
    # per step across all envs, then extract completed episodes at the end
    all_obs_steps = []     # list of (num_envs, obs_dim) arrays
    all_act_steps = []     # list of (num_envs,) arrays
    all_done_steps = []    # list of (num_envs,) bool arrays
    all_ret_p0_steps = []  # list of (num_envs,) arrays
    all_ret_p1_steps = []

    total_reward = 0.0
    ep_count = 0

    print(f"  Vectorized SAC: {num_envs} parallel envs, {total_steps} steps")

    from pex2psro import ex2_debug as _dbg
    _dbg.dprint(
        "SAC-MODE",
        "mode=vectorized training_player={} beta={} total_steps={} "
        "num_envs={} batch={} warmup={} update_every={} buffer_size={} "
        "num_critics={} gamma={} alpha={} actor_lr={} critic_lr={} "
        "ex_from_BC={}".format(
            training_player, beta, total_steps, num_envs, batch_size,
            warmup_steps, update_every, buffer_size, num_critics, gamma,
            alpha_init, actor_lr, critic_lr,
            exploration_weights is not None))
    _dbg_window = _dbg.WindowTimer()
    _dbg_update_count = 0
    for step in range(total_steps):
        rng, rng_act, rng_step = jax.random.split(rng, 3)

        if step < warmup_steps:
            rng_warmup = jax.random.split(rng_act, num_envs)
            def random_legal(key_obs):
                k, obs = key_obs
                mask = obs[:action_dim]
                logits = jnp.where(mask > 0, 0.0, -1e9)
                return jax.random.categorical(k, logits)
            actions = jax.vmap(random_legal)((rng_warmup, obs_batch))
        else:
            dists = actor.apply(
                actor_ts.params, obs_batch, method="_action_dist")
            logits = jnp.log(dists.probs + 1e-8)
            masks = obs_batch[:, :action_dim]
            masked_logits = jnp.where(masks > 0, logits, -1e9)
            act_keys = jax.random.split(rng_act, num_envs)
            actions = jax.vmap(
                lambda k, l: jax.random.categorical(k, l))(
                act_keys, masked_logits)

        # Step all envs (single vmapped call)
        step_keys = jax.random.split(rng_step, num_envs)
        next_obs_batch, next_state_batch, rewards, dones, infos = vmap_step(
            step_keys, state_batch, actions, sa_params)

        # Add ALL transitions to replay buffer at once (one per env)
        # Use the first env's transition as template, append sequentially
        for i in range(num_envs):
            mb = Minibatch(
                obs=obs_batch[i], action=actions[i],
                reward=rewards[i], next_obs=next_obs_batch[i],
                done=dones[i])
            replay_buffer = replay_buffer.append(mb)

        # Track episode completions (batched, no per-env Python)
        n_done = int(jnp.sum(dones))
        ep_count += n_done
        total_reward += float(jnp.sum(rewards * dones))

        # Store for trajectory extraction (only every N steps to reduce overhead)
        if step % 50 == 0 or step == total_steps - 1:
            all_obs_steps.append(np.array(obs_batch))
            all_act_steps.append(np.array(actions))
            all_done_steps.append(np.array(dones))
            all_ret_p0_steps.append(np.array(infos["returns_p0"]))
            all_ret_p1_steps.append(np.array(infos["returns_p1"]))

        obs_batch = next_obs_batch
        state_batch = next_state_batch

        # Gradient updates
        if (step >= warmup_steps and
                replay_buffer.num_entries >= batch_size and
                step % update_every == 0):
            rng, rng_sample = jax.random.split(rng)
            batch = replay_buffer.sample(batch_size, rng_sample)

            critic_ts, c_loss = _update_critic(
                critic_ts, actor, actor_ts.params, target_critic_params,
                batch.obs, batch.action, batch.reward, batch.next_obs,
                batch.done.astype(jnp.float32),
                gamma, alpha, num_critics)

            actor_ts, a_loss, kl, action_dist = _update_actor(
                actor_ts, critic_ts.params, ex_params,
                actor, critic, exploration_actor,
                batch.obs, alpha, jnp.float32(beta))

            target_critic_params = _polyak_update(
                critic_ts.params, target_critic_params, polyak)

            # EX2DBG — per-update stats.
            _kl_f = float(kl)
            _sac_f = float(a_loss)
            _c_f = float(c_loss)
            _probs = np.asarray(action_dist.probs)
            _entropy = float(
                -(_probs * np.log(_probs + 1e-12)).sum(axis=-1).mean())
            _max_prob = float(_probs.max(axis=-1).mean())
            _dbg_window.add("critic_loss", _c_f)
            _dbg_window.add("sac_actor_loss", _sac_f)
            _dbg_window.add("kl(pi_ex||pi_theta)", _kl_f)
            _dbg_window.add("beta*kl", float(beta) * _kl_f)
            _dbg_window.add("entropy_pi_theta", _entropy)
            _dbg_window.add("max_prob_pi_theta", _max_prob)
            _dbg_window.add("alpha", float(alpha))
            _dbg_update_count += 1
            if _dbg_update_count % _dbg.SAC_PRINT_EVERY == 0:
                _dbg_window.dump(
                    "SAC",
                    "mode=vec player={} step={}/{} updates={} beta={} "
                    "buffer_entries={} WINDOW-STATS".format(
                        training_player, step, total_steps,
                        _dbg_update_count, beta,
                        replay_buffer.num_entries))

        if log_interval > 0 and step > 0 and step % log_interval == 0:
            avg_rew = total_reward / max(ep_count, 1)
            print(f"  SAC step {step}/{total_steps}: "
                  f"avg_reward={avg_rew:.2f}, episodes={ep_count}, "
                  f"β={beta:.4f}, envs={num_envs}")

    # Build trajectory output from stored snapshots
    # Extract completed episodes' returns from done-step snapshots
    all_ep_returns = []
    trajectories = []
    for obs_s, act_s, done_s, r0_s, r1_s in zip(
            all_obs_steps, all_act_steps, all_done_steps,
            all_ret_p0_steps, all_ret_p1_steps):
        for i in range(num_envs):
            if done_s[i]:
                all_ep_returns.append(np.array([r0_s[i], r1_s[i]]))
                trajectories.append({
                    "obs": obs_s[i:i+1],  # single step snapshot
                    "actions": act_s[i:i+1].astype(np.int64),
                })

    print(f"  Vectorized SAC done: {ep_count} episodes, "
          f"avg_reward={total_reward/max(ep_count,1):.2f}")

    _dbg.dprint(
        "SAC-END",
        "mode=vec player={} total_updates={} final_buffer_entries={} "
        "episodes={} beta={} avg_reward={:.4f}".format(
            training_player, _dbg_update_count, replay_buffer.num_entries,
            ep_count, beta, total_reward / max(ep_count, 1)))
    if _dbg_update_count == 0:
        _dbg.dprint(
            "SAC-END",
            "WARNING: 0 SAC updates — total_steps={} warmup={} "
            "buffer_entries={} batch={}".format(
                total_steps, warmup_steps, replay_buffer.num_entries,
                batch_size))
    _dbg_window.dump("SAC-END", "final-window flush (vec)")

    return {
        "weights": jax_to_pytorch(actor_ts.params),
        "trajectories": trajectories,
        "returns": all_ep_returns,
    }
