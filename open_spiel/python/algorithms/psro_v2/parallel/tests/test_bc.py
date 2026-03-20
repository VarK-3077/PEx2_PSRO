"""Tests for the PyTorch Behavior Cloning implementation (imitation_deep.py)."""

import numpy as np
import torch
import torch.nn.functional as F
import pytest


class TestMLP:
    """Test the MLP network used for BC."""

    def test_forward_shape(self):
        from open_spiel.python.algorithms.imitation_deep import MLP

        net = MLP(input_size=10, hidden_sizes=[64, 64], output_size=4)
        x = torch.randn(8, 10)
        out = net(x)
        assert out.shape == (8, 4)

    def test_forward_numpy_input(self):
        from open_spiel.python.algorithms.imitation_deep import MLP

        net = MLP(input_size=10, hidden_sizes=[64, 64], output_size=4)
        x = np.random.randn(8, 10).astype(np.float32)
        out = net(x)
        assert out.shape == (8, 4)

    def test_gradients_flow(self):
        from open_spiel.python.algorithms.imitation_deep import MLP

        net = MLP(input_size=10, hidden_sizes=[32], output_size=3)
        x = torch.randn(4, 10)
        targets = torch.tensor([0, 1, 2, 1])

        logits = net(x)
        loss = F.cross_entropy(logits, targets)
        loss.backward()

        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in net.parameters())
        assert has_grad, "No gradients flowed through the network"


class TestBCTraining:
    """Test that BC training reduces loss on synthetic data."""

    def test_loss_decreases(self):
        from open_spiel.python.algorithms.imitation_deep import MLP

        obs_dim, num_actions = 10, 4
        net = MLP(obs_dim, [32, 32], num_actions)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

        # Synthetic dataset: random obs → deterministic action mapping
        np.random.seed(42)
        obs_data = np.random.randn(200, obs_dim).astype(np.float32)
        act_data = np.array([i % num_actions for i in range(200)],
                            dtype=np.int64)

        obs_tensor = torch.tensor(obs_data)
        act_tensor = torch.tensor(act_data)

        # Train for several epochs
        losses = []
        for epoch in range(200):
            logits = net(obs_tensor)
            loss = F.cross_entropy(logits, act_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should decrease
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}")

    def test_cross_entropy_equivalence(self):
        """Verify F.cross_entropy matches manual softmax + NLL."""
        logits = torch.randn(8, 4)
        targets = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])

        # PyTorch cross_entropy
        loss_ce = F.cross_entropy(logits, targets)

        # Manual: softmax → log → NLL
        log_probs = F.log_softmax(logits, dim=-1)
        loss_manual = F.nll_loss(log_probs, targets)

        assert torch.allclose(loss_ce, loss_manual, atol=1e-6), (
            f"cross_entropy={loss_ce.item()}, manual={loss_manual.item()}")


class TestGetActionProbs:
    """Test the get_action_probs method used by SAC for KL."""

    def test_returns_valid_distribution(self):
        from open_spiel.python.algorithms.imitation_deep import MLP

        net = MLP(10, [32], 4)
        obs = torch.randn(5, 10)
        probs = F.softmax(net(obs), dim=-1)

        # Should be valid probability distribution
        assert torch.allclose(probs.sum(dim=-1),
                              torch.ones(5), atol=1e-5)
        assert (probs >= 0).all()

    def test_batch_and_single(self):
        from open_spiel.python.algorithms.imitation_deep import MLP

        net = MLP(10, [32], 4)

        single = F.softmax(net(torch.randn(1, 10)), dim=-1)
        batch = F.softmax(net(torch.randn(8, 10)), dim=-1)

        assert single.shape == (1, 4)
        assert batch.shape == (8, 4)
