"""Ray remote worker for parallel game simulations."""

import numpy as np
import ray

from open_spiel.python.algorithms.psro_v2.abstract_meta_trainer import sample_episode


@ray.remote
class SimulationWorker:
    """Runs sample_episodes for a single matchup (index tuple + policies)."""

    def simulate_matchup(self, game, policies, sims_per_entry, use_observation):
        """Run sims_per_entry episodes for one strategy profile.

        Args:
            game: OpenSpiel game object.
            policies: List of policies, one per player.
            sims_per_entry: Number of episodes to average over.
            use_observation: Whether to use observation_tensor.

        Returns:
            Tuple of:
                utility_averages: np.ndarray of shape (num_players,)
                all_trajectories: List of trajectory lists
                all_actions: List of action lists
                all_returns: List of per-episode return arrays
        """
        num_players = game.num_players()
        totals = np.zeros(num_players)
        all_trajectories = []
        all_actions = []
        all_returns = []

        for pol in policies:
            if hasattr(pol, '_policy') and hasattr(pol._policy, 'clear_state_tracking'):
                pol._policy.clear_state_tracking()

        for _ in range(sims_per_entry):
            rets, trajectory, actions = sample_episode(
                game.new_initial_state(), policies, use_observation)
            totals += rets.reshape(-1)
            all_returns.append(rets.reshape(-1))
            all_trajectories.append(trajectory)
            all_actions.append(actions)

        utility_averages = totals / sims_per_entry
        return utility_averages, all_trajectories, all_actions, all_returns
