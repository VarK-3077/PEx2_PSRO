"""SAC+KL trainer using rejax's fully JIT'd training pipeline.

Subclasses rejax's SAC to add KL regularization toward an exploration policy
(π_ex) per Ex²PSRO Eq. 5-7. Everything else — vectorized envs, replay buffer,
critic updates, target networks — comes from rejax.

Collects training trajectories in-loop for the welfare buffer (no separate eval).

Usage:
    algo = SACKL.create(env=sa_env, env_params=sa_params, ...)
    ts, eval_data = algo.train(rng)
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from functools import partial
from typing import Any

from rejax.algos.sac import SAC
from rejax.algos.algorithm import register_init
from rejax.networks import DiscretePolicy
from rejax.evaluate import evaluate as rejax_evaluate
import distrax


class SACKL(SAC):
    """SAC with KL divergence regularization toward exploration policy.

    Adds β · D_KL(π_ex ‖ π_θ) to the actor loss.
    Disables alpha auto-tuning (uses fixed entropy temperature).
    Uses legal action masking from observation prefix.
    Stores training trajectories for welfare buffer (zero-copy from training).
    """
    beta: float = struct.field(pytree_node=False, default=0.0)
    fixed_alpha: float = struct.field(pytree_node=False, default=0.03)
    ex_params: Any = None
    mask_actions: bool = struct.field(pytree_node=False, default=False)
    num_actions: int = struct.field(pytree_node=False, default=0)

    def init(self, rng):
        """Override to initialize actor from BC weights (π_ex) when available.

        The reference code explicitly copies BC weights into the SAC policy
        before training (ImitationFineTune._create_policy_network). Without
        this, the SAC starts from random weights and never discovers high-
        welfare trajectories during early training.
        """
        ts = super().init(rng)
        if self.ex_params is not None and self.beta > 0:
            ts = ts.replace(actor_ts=ts.actor_ts.replace(params=self.ex_params))
        return ts

    @register_init
    def initialize_trajectory_store(self, rng):
        """Pre-allocate arrays to store training transitions for welfare buffer."""
        obs_dim = self.obs_space.shape[0]
        cap = self.total_timesteps  # one slot per timestep
        return {
            "traj_obs": jnp.zeros((cap, obs_dim), dtype=jnp.float32),
            "traj_act": jnp.zeros(cap, dtype=jnp.int32),
            "traj_done": jnp.zeros(cap, dtype=jnp.bool_),
            "traj_ret0": jnp.zeros(cap, dtype=jnp.float32),
            "traj_ret1": jnp.zeros(cap, dtype=jnp.float32),
            "traj_idx": jnp.int32(0),
        }

    def _get_masked_dist(self, params, obs):
        """Get action distribution with legal action masking applied."""
        dist = self.actor.apply(params, obs, method="_action_dist")
        if not self.mask_actions:
            return dist
        mask = obs[..., :self.num_actions]
        logits = jnp.log(dist.probs + 1e-8)
        masked_logits = jnp.where(mask > 0, logits, -1e9)
        return distrax.Categorical(logits=masked_logits)

    def update_actor(self, ts, mb):
        """Override SAC's actor update to add KL regularization + masking."""
        rng, action_rng = jax.random.split(ts.rng)
        ts = ts.replace(rng=rng)
        alpha = jnp.float32(self.fixed_alpha)

        def actor_loss_fn(params):
            dist = self._get_masked_dist(params, mb.obs)
            logprob = jnp.log(dist.probs + 1e-8)
            qs = self.vmap_critic(ts.critic_ts.params, mb.obs)
            loss_pi = alpha * logprob - qs.min(axis=0)
            sac_loss = jnp.sum(dist.probs * loss_pi, axis=1).mean()

            # KL(π_ex ‖ π_θ) regularization
            kl = jnp.float32(0.0)
            if self.beta > 0 and self.ex_params is not None:
                ex_dist = self._get_masked_dist(self.ex_params, mb.obs)
                ex_logprob = jnp.log(ex_dist.probs + 1e-8)
                kl = jnp.sum(
                    ex_dist.probs * (ex_logprob - logprob), axis=-1).mean()

            total_loss = sac_loss + self.beta * kl
            return total_loss, logprob

        grads, logprob = jax.grad(actor_loss_fn, has_aux=True)(
            ts.actor_ts.params)
        ts = ts.replace(actor_ts=ts.actor_ts.apply_gradients(grads=grads))
        return ts, logprob

    def update_critic(self, ts, mb):
        """Override to use masked distribution for V(s') targets."""
        import optax
        rng, action_rng = jax.random.split(ts.rng)
        ts = ts.replace(rng=rng)
        alpha = jnp.float32(self.fixed_alpha)

        def critic_loss_fn(params):
            action_dist = self._get_masked_dist(ts.actor_ts.params, mb.next_obs)
            logprob = jnp.log(action_dist.probs + 1e-8)
            qs = self.vmap_critic(ts.critic_target_params, mb.next_obs)
            q_target = jnp.min(qs, axis=0) - alpha * logprob
            q_target = jnp.sum(action_dist.probs * q_target, axis=1)
            qs = jax.vmap(
                lambda *args: self.critic.apply(*args, method="take"),
                in_axes=(0, None, None),
            )(params, mb.obs, mb.action)
            target = mb.reward + self.gamma * (1 - mb.done) * q_target
            losses = jax.vmap(lambda q: optax.l2_loss(q, target))(qs)
            return losses.sum(axis=0).mean()

        grads = jax.grad(critic_loss_fn)(ts.critic_ts.params)
        ts = ts.replace(critic_ts=ts.critic_ts.apply_gradients(grads=grads))
        return ts

    def update_alpha(self, ts, logprob):
        """No-op: use fixed alpha, no auto-tuning."""
        return ts

    def collect_transitions(self, ts):
        """Override to apply legal action masking and store trajectories."""
        from rejax.buffers import Minibatch

        rng, rng_action = jax.random.split(ts.rng)
        ts = ts.replace(rng=rng)

        last_obs = ts.last_obs

        if self.mask_actions:
            dist = self.actor.apply(
                ts.actor_ts.params, last_obs, method="_action_dist")
            logits = jnp.log(dist.probs + 1e-8)
            mask = last_obs[..., :self.num_actions]
            masked_logits = jnp.where(mask > 0, logits, -1e9)
            rng_keys = jax.random.split(rng_action, self.num_envs)
            actions = jax.vmap(
                lambda k, ml: jax.random.categorical(k, ml)
            )(rng_keys, masked_logits)
        else:
            actions = self.actor.apply(
                ts.actor_ts.params, last_obs, rng_action, method="act")

        rng, rng_steps = jax.random.split(ts.rng)
        ts = ts.replace(rng=rng)
        rng_steps = jax.random.split(rng_steps, self.num_envs)
        next_obs, env_state, rewards, dones, info = self.vmap_step(
            rng_steps, ts.env_state, actions, self.env_params
        )

        # Store transitions in trajectory buffer (just array index writes)
        n = self.num_envs
        idx = ts.traj_idx
        cap = self.total_timesteps
        # Wrap-safe indices (in case of overshoot)
        write_idx = (idx + jnp.arange(n)) % cap
        ts = ts.replace(
            traj_obs=ts.traj_obs.at[write_idx].set(last_obs),
            traj_act=ts.traj_act.at[write_idx].set(actions),
            traj_done=ts.traj_done.at[write_idx].set(dones),
            traj_ret0=ts.traj_ret0.at[write_idx].set(
                info.get("returns_p0", jnp.zeros(n))),
            traj_ret1=ts.traj_ret1.at[write_idx].set(
                info.get("returns_p1", jnp.zeros(n))),
            traj_idx=idx + n,
        )

        minibatch = Minibatch(
            obs=ts.last_obs,
            action=actions,
            reward=rewards,
            next_obs=next_obs,
            done=dones,
        )
        ts = ts.replace(
            last_obs=next_obs,
            env_state=env_state,
            global_step=ts.global_step + self.num_envs,
        )
        return ts, minibatch


def _extract_trajectories(ts, num_envs, obs_dim, max_steps_per_ep=20,
                          training_player=None):
    """Reconstruct per-episode trajectories from stored training transitions.

    Returns list of (obs_array, action_array, ret0, ret1) per completed episode.
    """
    total = min(int(ts.traj_idx), int(ts.traj_obs.shape[0]))
    obs_np = np.array(ts.traj_obs[:total])
    act_np = np.array(ts.traj_act[:total])
    done_np = np.array(ts.traj_done[:total])
    ret0_np = np.array(ts.traj_ret0[:total])
    ret1_np = np.array(ts.traj_ret1[:total])

    num_steps = total // num_envs
    if num_steps == 0:
        return [], []

    # Reshape to (num_steps, num_envs, ...)
    obs_np = obs_np[:num_steps * num_envs].reshape(num_steps, num_envs, obs_dim)
    act_np = act_np[:num_steps * num_envs].reshape(num_steps, num_envs)
    done_np = done_np[:num_steps * num_envs].reshape(num_steps, num_envs)
    ret0_np = ret0_np[:num_steps * num_envs].reshape(num_steps, num_envs)
    ret1_np = ret1_np[:num_steps * num_envs].reshape(num_steps, num_envs)

    trajectories = []
    returns = []

    # For each env, find episode boundaries and extract
    for env_j in range(num_envs):
        env_obs = obs_np[:, env_j]       # (num_steps, obs_dim)
        env_act = act_np[:, env_j]       # (num_steps,)
        env_done = done_np[:, env_j]     # (num_steps,)
        env_ret0 = ret0_np[:, env_j]
        env_ret1 = ret1_np[:, env_j]

        done_indices = np.where(env_done)[0]
        ep_start = 0
        for di in done_indices:
            ep_end = di + 1
            if ep_end - ep_start < 1:
                ep_start = ep_end
                continue
            ep_len = ep_end - ep_start
            traj_dict = {
                "obs": env_obs[ep_start:ep_end],
                "actions": env_act[ep_start:ep_end].astype(np.int64),
            }
            if training_player is not None:
                traj_dict["player_ids"] = np.full(
                    ep_len, training_player, dtype=np.int32)
            trajectories.append(traj_dict)
            returns.append(np.array([env_ret0[di], env_ret1[di]]))
            ep_start = ep_end

    return trajectories, returns


def train_sac_kl_rejax(
    sa_env,
    sa_params,
    exploration_weights=None,
    beta=0.0,
    config=None,
    seed=42,
):
    """Train SAC+KL using rejax's fully JIT'd pipeline.

    Collects training trajectories in-loop for welfare buffer.

    Returns:
        dict with "weights" (PyTorch state_dict), "trajectories", "returns"
    """
    config = config or {}
    hidden_sizes = tuple(config.get("hidden_sizes", [50, 50]))
    num_envs = config.get("num_envs", 64)
    total_steps = config.get("total_steps", 5000)
    batch_size = config.get("batch_size", 64)
    buffer_size = config.get("buffer_size", 50000)
    fill_buffer = min(config.get("warmup_steps", 1000), buffer_size)
    gamma = config.get("gamma", 0.99)
    lr = config.get("critic_lr", 3e-4)
    polyak = 1.0 - config.get("tau", 0.005)

    obs_dim = sa_env.observation_space().shape[0]

    # Prepare exploration params (for KL)
    ex_params = None
    if exploration_weights is not None and beta > 0:
        from pex2psro.trainers.sac_kl_jax import pytorch_to_jax
        ex_params = pytorch_to_jax(exploration_weights)
        first_kernel = ex_params["params"]["features"]["Dense_0"]["kernel"]
        if first_kernel.shape[0] < obs_dim:
            pad = obs_dim - first_kernel.shape[0]
            padded = jnp.concatenate(
                [jnp.zeros((pad, first_kernel.shape[1])), first_kernel], axis=0)
            ex_params["params"]["features"]["Dense_0"]["kernel"] = padded

    fixed_alpha = config.get("alpha", 0.03)
    update_every = config.get("update_every", 1)
    num_epochs = max(1, num_envs // update_every)

    num_game_actions = sa_env.num_actions

    algo = SACKL.create(
        env=sa_env,
        env_params=sa_params,
        hidden_layer_sizes=list(hidden_sizes),
        agent_kwargs={"activation": "elu"},
        total_timesteps=total_steps,
        num_envs=num_envs,
        batch_size=batch_size,
        buffer_size=buffer_size,
        fill_buffer=fill_buffer,
        gamma=gamma,
        learning_rate=lr,
        polyak=polyak,
        num_epochs=num_epochs,
        eval_freq=max(total_steps // 4, 1),
        skip_initial_evaluation=True,
        beta=beta,
        fixed_alpha=fixed_alpha,
        ex_params=ex_params,
        mask_actions=True,
        num_actions=num_game_actions,
    )

    rng = jax.random.PRNGKey(seed)
    print(f"  rejax SAC+KL: {num_envs} envs, {total_steps} steps, β={beta:.4f}")

    import time
    t = time.time()
    ts, eval_data = algo.train(rng)
    jax.block_until_ready(ts.traj_idx)
    dt = time.time() - t

    # eval_data is (lengths, returns) from rejax's default eval callback
    if isinstance(eval_data, tuple):
        eval_returns = eval_data[1]
        mean_ret = float(eval_returns[-1].mean())
    else:
        mean_ret = 0.0
    print(f"  rejax SAC+KL done in {dt:.1f}s, final eval return: {mean_ret:.2f}")

    # Extract trained weights as PyTorch state_dict
    from pex2psro.trainers.sac_kl_jax import jax_to_pytorch
    weights = jax_to_pytorch(ts.actor_ts.params)

    # Extract training trajectories from stored data (no separate eval needed)
    tp = int(sa_params.training_player)
    trajectories, returns = _extract_trajectories(
        ts, num_envs, obs_dim, training_player=tp)
    print(f"  Extracted {len(trajectories)} training episodes for welfare buffer")

    return {
        "weights": weights,
        "trajectories": trajectories,
        "returns": returns,
    }
