"""Ray actor for shared top-N welfare trajectory buffer."""

import numpy as np
import ray


@ray.remote
class WelfareBuffer:
    """Shared buffer storing top-N welfare trajectories across PSRO iterations.

    Used by:
        - Game table update (writes trajectories from simulations)
        - BC trainer (reads (obs, action) pairs for training π_ex)

    The welfare criterion is C(τ_j) = min_p V_j^p (Ex²PSRO Eq. 2).
    """

    def __init__(self, num_players, top_n, criterion="ex2psro"):
        """Initialize the welfare buffer.

        Args:
            num_players: Number of players in the game.
            top_n: Maximum number of trajectories to keep.
            criterion: Welfare criterion. "ex2psro" uses min-player return.
        """
        self._num_players = num_players
        self._top_n = top_n
        self._trajectories = []    # List of trajectory lists (one per episode)
        self._actions = []         # List of action lists (one per episode)
        self._returns = []         # List of np.ndarray (per-player returns per episode)

        if criterion == "ex2psro":
            self._criterion = lambda rets: min(rets)
        elif criterion == "max_welfare":
            self._criterion = lambda rets: sum(rets)
        elif criterion == "min_welfare":
            self._criterion = lambda rets: -sum(rets)
        else:
            self._criterion = lambda rets: min(rets)

    def add_trajectories(self, trajectories, actions, returns):
        """Add trajectories and keep only top-N by welfare criterion.

        Args:
            trajectories: List of trajectory lists (each a list of TimeSteps).
            actions: List of action lists (each a list of per-step actions).
            returns: List of np.ndarray, each shape (num_players,).
        """
        for traj, acts, rets in zip(trajectories, actions, returns):
            self._trajectories.append(traj)
            self._actions.append(acts)
            self._returns.append(np.array(rets).reshape(-1))

        if len(self._trajectories) > self._top_n:
            scores = [self._criterion(r) for r in self._returns]
            sorted_indices = np.argsort(scores)[::-1][:self._top_n]
            self._trajectories = [self._trajectories[i] for i in sorted_indices]
            self._actions = [self._actions[i] for i in sorted_indices]
            self._returns = [self._returns[i] for i in sorted_indices]

    def get_obs_action_pairs(self, use_observation=True):
        """Extract all (obs, action) pairs for BC training.

        Args:
            use_observation: Whether to use observation_tensor or
                information_state_tensor from TimeSteps.

        Returns:
            Dict with "obs": np.ndarray, "act": np.ndarray
        """
        all_obs = []
        all_acts = []

        for traj, acts in zip(self._trajectories, self._actions):
            for timestep, step_actions in zip(traj, acts):
                if timestep.observations is None:
                    continue
                obs_key = "info_state" if not use_observation else "info_state"
                for player_idx in range(self._num_players):
                    if obs_key in timestep.observations:
                        obs = timestep.observations[obs_key][player_idx]
                        if player_idx < len(step_actions):
                            act = step_actions[player_idx] if isinstance(
                                step_actions, list) else step_actions
                            all_obs.append(np.array(obs, dtype=np.float32))
                            all_acts.append(int(act))

        if not all_obs:
            return {"obs": np.array([]), "act": np.array([])}

        return {
            "obs": np.stack(all_obs),
            "act": np.array(all_acts, dtype=np.int64),
        }

    def sample_batch(self, batch_size):
        """Random sample of (obs, action) pairs for mini-batch BC training.

        Args:
            batch_size: Number of pairs to sample.

        Returns:
            Dict with "obs": np.ndarray, "act": np.ndarray
        """
        all_pairs = self.get_obs_action_pairs()
        if len(all_pairs["obs"]) == 0:
            return all_pairs

        n = len(all_pairs["obs"])
        indices = np.random.choice(n, size=min(batch_size, n), replace=False)
        return {
            "obs": all_pairs["obs"][indices],
            "act": all_pairs["act"][indices],
        }

    def get_size(self):
        """Return number of trajectories currently stored."""
        return len(self._trajectories)

    def get_returns(self):
        """Return all stored returns for inspection."""
        return list(self._returns)

    def clear(self):
        """Reset the buffer."""
        self._trajectories = []
        self._actions = []
        self._returns = []
