"""Tests for the WelfareBuffer Ray actor."""

import numpy as np
import ray
import pytest


@pytest.fixture(scope="module", autouse=True)
def ray_init():
    ray.init(ignore_reinit_error=True, num_cpus=2)
    yield
    ray.shutdown()


def _make_fake_trajectory(num_steps=5, num_players=2):
    """Create a fake trajectory for testing."""
    from collections import namedtuple
    TimeStep = namedtuple("TimeStep", "observations rewards step_type")

    traj = []
    actions = []
    for t in range(num_steps):
        obs = {
            "info_state": [
                np.random.randn(4).astype(np.float32).tolist()
                for _ in range(num_players)
            ],
            "legal_actions": [list(range(3)) for _ in range(num_players)],
            "current_player": t % num_players,
        }
        rewards = [float(t) for _ in range(num_players)]
        traj.append(TimeStep(observations=obs, rewards=rewards, step_type=0))
        actions.append([np.random.randint(3) for _ in range(num_players)])

    return traj, actions


class TestWelfareBuffer:

    def test_add_and_get_size(self):
        from open_spiel.python.algorithms.psro_v2.parallel.welfare_buffer import WelfareBuffer

        buf = WelfareBuffer.remote(num_players=2, top_n=10)
        traj, acts = _make_fake_trajectory()
        returns = np.array([5.0, 3.0])

        ray.get(buf.add_trajectories.remote([traj], [acts], [returns]))
        size = ray.get(buf.get_size.remote())
        assert size == 1

    def test_top_n_filtering(self):
        from open_spiel.python.algorithms.psro_v2.parallel.welfare_buffer import WelfareBuffer

        buf = WelfareBuffer.remote(num_players=2, top_n=3)

        # Add 5 trajectories with different welfare scores
        for i in range(5):
            traj, acts = _make_fake_trajectory()
            returns = np.array([float(i), float(i + 1)])
            ray.get(buf.add_trajectories.remote([traj], [acts], [returns]))

        size = ray.get(buf.get_size.remote())
        assert size == 3, f"Expected 3, got {size}"

        # Check that the top-3 by min-player return are kept
        stored_returns = ray.get(buf.get_returns.remote())
        min_returns = [min(r) for r in stored_returns]
        # Should have kept trajectories with min returns 2.0, 3.0, 4.0
        assert sorted(min_returns) == [2.0, 3.0, 4.0], f"Got {min_returns}"

    def test_get_obs_action_pairs(self):
        from open_spiel.python.algorithms.psro_v2.parallel.welfare_buffer import WelfareBuffer

        buf = WelfareBuffer.remote(num_players=2, top_n=10)
        traj, acts = _make_fake_trajectory(num_steps=5, num_players=2)
        returns = np.array([5.0, 3.0])

        ray.get(buf.add_trajectories.remote([traj], [acts], [returns]))
        pairs = ray.get(buf.get_obs_action_pairs.remote())

        assert "obs" in pairs
        assert "act" in pairs
        assert len(pairs["obs"]) > 0
        assert len(pairs["obs"]) == len(pairs["act"])
        assert pairs["obs"].shape[1] == 4  # obs dim

    def test_sample_batch(self):
        from open_spiel.python.algorithms.psro_v2.parallel.welfare_buffer import WelfareBuffer

        buf = WelfareBuffer.remote(num_players=2, top_n=10)
        for _ in range(5):
            traj, acts = _make_fake_trajectory(num_steps=10, num_players=2)
            returns = np.array([5.0, 3.0])
            ray.get(buf.add_trajectories.remote([traj], [acts], [returns]))

        batch = ray.get(buf.sample_batch.remote(8))
        assert len(batch["obs"]) <= 8
        assert len(batch["obs"]) == len(batch["act"])

    def test_clear(self):
        from open_spiel.python.algorithms.psro_v2.parallel.welfare_buffer import WelfareBuffer

        buf = WelfareBuffer.remote(num_players=2, top_n=10)
        traj, acts = _make_fake_trajectory()
        ray.get(buf.add_trajectories.remote(
            [traj], [acts], [np.array([1.0, 1.0])]))
        assert ray.get(buf.get_size.remote()) == 1

        ray.get(buf.clear.remote())
        assert ray.get(buf.get_size.remote()) == 0

    def test_ex2psro_criterion(self):
        """Verify that ex2psro criterion uses min-player return."""
        from open_spiel.python.algorithms.psro_v2.parallel.welfare_buffer import WelfareBuffer

        buf = WelfareBuffer.remote(num_players=2, top_n=2, criterion="ex2psro")

        # Trajectory A: returns [10.0, 1.0] → min = 1.0
        traj_a, acts_a = _make_fake_trajectory()
        # Trajectory B: returns [3.0, 3.0] → min = 3.0
        traj_b, acts_b = _make_fake_trajectory()
        # Trajectory C: returns [5.0, 2.0] → min = 2.0
        traj_c, acts_c = _make_fake_trajectory()

        ray.get(buf.add_trajectories.remote(
            [traj_a, traj_b, traj_c],
            [acts_a, acts_b, acts_c],
            [np.array([10.0, 1.0]), np.array([3.0, 3.0]), np.array([5.0, 2.0])]
        ))

        size = ray.get(buf.get_size.remote())
        assert size == 2

        stored_returns = ray.get(buf.get_returns.remote())
        min_returns = sorted([min(r) for r in stored_returns])
        # Should keep B (min=3.0) and C (min=2.0), drop A (min=1.0)
        assert min_returns == [2.0, 3.0], f"Got {min_returns}"
