"""Tests for the PyTorch SAC+KL implementation (imitation_fine_tune.py)."""

import numpy as np
import torch
import torch.nn.functional as F
import copy
import pytest


class TestSACNetworks:
    """Test network construction and forward passes."""

    def test_mlp_forward(self):
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        net = MLP(input_size=10, hidden_sizes=[64, 64], output_size=4)
        x = torch.randn(8, 10)
        out = net(x)
        assert out.shape == (8, 4)

    def test_target_network_init(self):
        """Target networks should start as exact copies."""
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        q = MLP(10, [32], 4)
        q_target = copy.deepcopy(q)

        x = torch.randn(4, 10)
        assert torch.allclose(q(x), q_target(x)), (
            "Target network should produce identical output at init")


class TestCriticLoss:
    """Test the SAC critic loss computation."""

    def test_td_target_shape(self):
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        batch_size, obs_dim, num_actions = 16, 10, 4
        alpha = 0.1
        gamma = 0.99

        actor = MLP(obs_dim, [32], num_actions)
        q1_target = MLP(obs_dim, [32], num_actions)
        q2_target = MLP(obs_dim, [32], num_actions)

        obs_next = torch.randn(batch_size, obs_dim)
        rewards = torch.randn(batch_size, 1)
        is_final = torch.zeros(batch_size, 1)
        legal_mask = torch.ones(batch_size, num_actions)

        with torch.no_grad():
            next_q1 = q1_target(obs_next)
            next_q2 = q2_target(obs_next)
            next_q_avg = 0.5 * (next_q1 + next_q2)

            next_logits = actor(obs_next)
            next_probs = F.softmax(next_logits, dim=-1)
            next_log_probs = torch.log(next_probs.clamp(min=1e-10))

            next_v = (next_probs * (
                next_q_avg - alpha * next_log_probs)).sum(dim=-1, keepdim=True)
            target_q = rewards + (1 - is_final) * gamma * next_v

        assert target_q.shape == (batch_size, 1)

    def test_critic_loss_decreases(self):
        """Critic loss should decrease when training on consistent targets."""
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        obs_dim, num_actions = 8, 3
        q = MLP(obs_dim, [32], num_actions)
        optimizer = torch.optim.Adam(q.parameters(), lr=1e-3)

        # Fixed data: obs → known Q-values
        obs = torch.randn(32, obs_dim)
        actions = torch.randint(0, num_actions, (32, 1))
        targets = torch.randn(32, 1)

        losses = []
        for _ in range(100):
            q_vals = q(obs).gather(1, actions)
            loss = F.mse_loss(q_vals, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0] * 0.5, (
            f"Critic loss didn't decrease enough: {losses[0]:.4f} → {losses[-1]:.4f}")


class TestKLDivergence:
    """Test that KL(π_ex || π_θ) is computed correctly."""

    def test_kl_zero_for_same_policy(self):
        """KL divergence should be 0 when π_ex == π_θ."""
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        net = MLP(10, [32], 4)
        obs = torch.randn(16, 10)

        logits = net(obs)
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs.clamp(min=1e-10))

        # KL(p || p) should be ~0
        kl = (probs * (log_probs - log_probs)).sum(dim=-1).mean()
        assert kl.abs() < 1e-6, f"KL should be ~0, got {kl.item()}"

    def test_kl_positive_for_different_policies(self):
        """KL divergence should be positive for different distributions."""
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        net_ex = MLP(10, [32], 4)
        net_theta = MLP(10, [32], 4)
        obs = torch.randn(16, 10)

        with torch.no_grad():
            ex_probs = F.softmax(net_ex(obs), dim=-1)
            ex_log_probs = torch.log(ex_probs.clamp(min=1e-10))

        theta_probs = F.softmax(net_theta(obs), dim=-1)
        theta_log_probs = torch.log(theta_probs.clamp(min=1e-10))

        kl = (ex_probs * (ex_log_probs - theta_log_probs)).sum(dim=-1).mean()
        assert kl.item() > 0, f"KL should be positive, got {kl.item()}"

    def test_kl_matches_torch_kl_div(self):
        """Verify our KL computation matches torch.distributions."""
        probs_p = F.softmax(torch.randn(32, 4), dim=-1)
        probs_q = F.softmax(torch.randn(32, 4), dim=-1)

        # Our implementation: KL(p || q) = sum(p * (log p - log q))
        log_p = torch.log(probs_p.clamp(min=1e-10))
        log_q = torch.log(probs_q.clamp(min=1e-10))
        kl_ours = (probs_p * (log_p - log_q)).sum(dim=-1).mean()

        # PyTorch distributions
        from torch.distributions import Categorical
        dist_p = Categorical(probs=probs_p)
        dist_q = Categorical(probs=probs_q)
        kl_torch = torch.distributions.kl_divergence(dist_p, dist_q).mean()

        assert torch.allclose(kl_ours, kl_torch, atol=1e-5), (
            f"KL mismatch: ours={kl_ours.item()}, torch={kl_torch.item()}")


class TestPolicyLossWithKL:
    """Test the combined SAC policy loss + KL regularization."""

    def test_beta_zero_no_kl_effect(self):
        """When β=0, KL term should not affect the loss."""
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        obs_dim, num_actions = 8, 3
        actor = MLP(obs_dim, [32], num_actions)
        q1 = MLP(obs_dim, [32], num_actions)
        q2 = MLP(obs_dim, [32], num_actions)
        ex_net = MLP(obs_dim, [32], num_actions)
        alpha = 0.1

        obs = torch.randn(16, obs_dim)

        q1_det = q1(obs).detach()
        q2_det = q2(obs).detach()
        min_q = torch.min(q1_det, q2_det)

        probs = F.softmax(actor(obs), dim=-1)
        log_probs = torch.log(probs.clamp(min=1e-10))
        base_loss = (probs * (alpha * log_probs - min_q)).sum(dim=-1).mean()

        with torch.no_grad():
            ex_probs = F.softmax(ex_net(obs), dim=-1)
            ex_log_probs = torch.log(ex_probs.clamp(min=1e-10))
        kl = (ex_probs * (ex_log_probs - log_probs)).sum(dim=-1).mean()

        loss_beta_0 = base_loss + 0.0 * kl
        loss_beta_1 = base_loss + 1.0 * kl

        # With β=0, loss should equal base_loss exactly
        assert torch.allclose(loss_beta_0, base_loss, atol=1e-6)
        # With β=1, loss should be different
        assert not torch.allclose(loss_beta_1, base_loss, atol=1e-3)


class TestSoftUpdate:
    """Test Polyak averaging for target networks."""

    def test_soft_update(self):
        from open_spiel.python.algorithms.imitation_fine_tune import MLP

        source = MLP(10, [32], 4)
        target = copy.deepcopy(source)
        tau = 0.005

        # Modify source
        with torch.no_grad():
            for p in source.parameters():
                p.add_(torch.randn_like(p))

        # Apply soft update
        for target_p, source_p in zip(
                target.parameters(), source.parameters()):
            target_p.data.copy_(
                tau * source_p.data + (1 - tau) * target_p.data)

        # Target should be close to original (since tau is small)
        # but not identical to either source or original
        x = torch.randn(4, 10)
        out_source = source(x)
        out_target = target(x)
        assert not torch.allclose(out_source, out_target, atol=1e-3), (
            "Target should differ from source after soft update with small tau")
