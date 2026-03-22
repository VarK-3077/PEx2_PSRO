"""SAC+KL trainer using rejax's fully JIT'd training pipeline.

Subclasses rejax's SAC to add KL regularization toward an exploration policy
(π_ex) per Ex²PSRO Eq. 5-7. Everything else — vectorized envs, replay buffer,
critic updates, target networks — comes from rejax.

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
from rejax.networks import DiscretePolicy
from rejax.evaluate import evaluate as rejax_evaluate
import distrax


class SACKL(SAC):
    """SAC with KL divergence regularization toward exploration policy.

    Adds β · D_KL(π_ex ‖ π_θ) to the actor loss.
    Disables alpha auto-tuning (uses fixed entropy temperature).
    Uses legal action masking from observation prefix.
    """
    beta: float = struct.field(pytree_node=False, default=0.0)
    fixed_alpha: float = struct.field(pytree_node=False, default=0.03)
    ex_params: Any = None
    mask_actions: bool = struct.field(pytree_node=False, default=False)
    num_actions: int = struct.field(pytree_node=False, default=0)

    def _get_masked_dist(self, params, obs):
        """Get action distribution with legal action masking applied.

        Obs format: [legal_mask (num_actions), game_obs (obs_dim)].
        """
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
            # Use masked distribution for next-state value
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
        """Override to apply legal action masking during data collection."""
        from rejax.buffers import Minibatch

        rng, rng_action = jax.random.split(ts.rng)
        ts = ts.replace(rng=rng)

        last_obs = ts.last_obs

        if self.mask_actions:
            # Apply legal action mask from observation prefix
            dist = self.actor.apply(
                ts.actor_ts.params, last_obs, method="_action_dist")
            logits = jnp.log(dist.probs + 1e-8)
            mask = last_obs[..., :self.num_actions]
            masked_logits = jnp.where(mask > 0, logits, -1e9)
            # Sample per-env actions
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
        next_obs, env_state, rewards, dones, _ = self.vmap_step(
            rng_steps, ts.env_state, actions, self.env_params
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


def train_sac_kl_rejax(
    sa_env,
    sa_params,
    exploration_weights=None,
    beta=0.0,
    config=None,
    seed=42,
):
    """Train SAC+KL using rejax's fully JIT'd pipeline.

    Args:
        sa_env: SingleAgentWrapper (gymnax-compatible)
        sa_params: SAWrapperParams with opponent params embedded
        exploration_weights: PyTorch state_dict for KL, or None
        beta: KL regularization weight
        config: dict with SAC hyperparameters
        seed: random seed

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
    lr = config.get("critic_lr", 3e-4)  # rejax uses single LR; use critic_lr (higher)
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
    # num_epochs = gradient updates per collection step.
    # Each rejax iteration collects num_envs transitions, then does
    # num_epochs gradient updates (sampling from replay buffer each time).
    # Paper: 1 update per env step → num_epochs = num_envs (64 updates
    # per batch of 64 transitions, but each update samples a fresh batch
    # from the replay buffer, so no overfitting).
    update_every = config.get("update_every", 1)
    num_epochs = max(1, num_envs // update_every)

    # How many eval episodes to collect for welfare buffer
    # (rejax's JIT'd training loop doesn't expose training trajectories,
    # so we collect more eval episodes to compensate)
    num_eval_trajs = config.get("num_eval_trajs", 1000)

    # Determine number of game actions for legal action masking
    num_game_actions = sa_env.num_actions

    # rejax's create() handles env, agent creation, eval callback
    algo = SACKL.create(
        env=sa_env,
        env_params=sa_params,
        hidden_layer_sizes=list(hidden_sizes),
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
    jax.block_until_ready(eval_data)
    dt = time.time() - t

    # eval_data is (lengths, returns) from rejax's default eval callback
    if isinstance(eval_data, tuple):
        eval_returns = eval_data[1]  # (num_evals, num_seeds)
        mean_ret = float(eval_returns[-1].mean())
    else:
        mean_ret = 0.0
    print(f"  rejax SAC+KL done in {dt:.1f}s, final eval return: {mean_ret:.2f}")

    # Extract trained weights as PyTorch state_dict
    from pex2psro.trainers.sac_kl_jax import jax_to_pytorch
    weights = jax_to_pytorch(ts.actor_ts.params)

    # Collect trajectories for welfare buffer by running evaluation episodes.
    # rejax's JIT'd training loop doesn't expose training trajectories,
    # so we run many eval episodes with the trained policy to fill the buffer.
    rng, rng_eval = jax.random.split(rng)
    eval_keys = jax.random.split(rng_eval, num_eval_trajs)

    def run_eval_ep(key):
        obs, state = sa_env.reset(key, sa_params)
        def step_fn(carry, _):
            state, key, obs, ret0, ret1, done_flag = carry
            key, k1, k2 = jax.random.split(key, 3)
            # Apply legal action masking during eval
            dist = algo.actor.apply(
                ts.actor_ts.params, obs[None], method="_action_dist")
            logits = jnp.log(dist.probs[0] + 1e-8)
            mask = obs[:num_game_actions]
            masked_logits = jnp.where(mask > 0, logits, -1e9)
            action = jax.random.categorical(k1, masked_logits)
            obs, state, reward, done, info = sa_env.step(k2, state, action, sa_params)
            ret0 = jnp.where(done & ~done_flag, info["returns_p0"], ret0)
            ret1 = jnp.where(done & ~done_flag, info["returns_p1"], ret1)
            done_flag = done_flag | done
            return (state, key, obs, ret0, ret1, done_flag), (obs, action)
        init = (state, key, obs, 0.0, 0.0, False)
        (_, _, _, r0, r1, _), (all_obs, all_acts) = jax.lax.scan(
            step_fn, init, None, length=sa_params.max_steps_in_episode)
        return r0, r1, all_obs, all_acts

    # Batch eval to avoid OOM from vmapping all episodes at once
    eval_batch_size = min(64, num_eval_trajs)
    vmap_eval = jax.jit(jax.vmap(run_eval_ep))
    r0_chunks, r1_chunks, obs_chunks, act_chunks = [], [], [], []
    for start in range(0, num_eval_trajs, eval_batch_size):
        end = min(start + eval_batch_size, num_eval_trajs)
        chunk_keys = eval_keys[start:end]
        r0, r1, o, a = vmap_eval(chunk_keys)
        r0_chunks.append(r0)
        r1_chunks.append(r1)
        obs_chunks.append(o)
        act_chunks.append(a)
    r0s = jnp.concatenate(r0_chunks)
    r1s = jnp.concatenate(r1_chunks)
    all_obs = jnp.concatenate(obs_chunks)
    all_acts = jnp.concatenate(act_chunks)

    # Convert to welfare buffer format
    r0s_np = np.array(r0s)
    r1s_np = np.array(r1s)
    all_obs_np = np.array(all_obs)
    all_acts_np = np.array(all_acts)

    # Determine the info_state size (obs without any mask prefix).
    # The game table adapter stores raw info_state, so SAC eval obs
    # must match. If JAX obs has a mask prefix, strip it.
    game_obs_dim = all_obs_np.shape[-1]  # JAX env obs dim
    # info_state_size is passed via config or inferred from BC network
    info_state_size = config.get("state_representation_size", game_obs_dim)

    trajectories = []
    returns = []
    for i in range(len(r0s_np)):
        obs_i = all_obs_np[i]
        # Strip mask prefix if JAX obs is larger than info_state
        if game_obs_dim > info_state_size:
            obs_i = obs_i[:, -info_state_size:]  # take last info_state_size dims
        trajectories.append({
            "obs": obs_i,
            "actions": all_acts_np[i].astype(np.int64),
        })
        returns.append(np.array([r0s_np[i], r1s_np[i]]))

    return {
        "weights": weights,
        "trajectories": trajectories,
        "returns": returns,
    }
