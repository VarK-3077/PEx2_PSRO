"""Welfare buffer: maintains a sorted buffer of trajectories by welfare criterion.

The buffer stores all ingested trajectories in sorted order (descending by
welfare score). When BC needs training data, the top-N are extracted.

New batches are sorted independently, then merged into the main buffer
using a merge step (like merge-sort). The buffer is capped at a configurable
max size to bound memory.

Welfare criterion C(τ) = min_p V_p (Ex²PSRO) or sum_p V_p (max welfare).
"""

import bisect
import numpy as np


class WelfareBuffer:
    def __init__(self, top_n, criterion="ex2psro", max_buffer_size=100000):
        """
        Args:
            top_n: Number of top trajectories to extract for BC training.
            criterion: "ex2psro" (min-player return) or "max_welfare" (sum).
            max_buffer_size: Hard cap on total stored trajectories.
        """
        self.top_n = top_n
        self.max_buffer_size = max_buffer_size

        if criterion == "ex2psro":
            self._criterion = lambda r: float(min(r))
        elif criterion == "max_welfare":
            self._criterion = lambda r: float(sum(r))
        else:
            self._criterion = lambda r: float(min(r))

        # Stored in descending order of welfare score
        self._scores = []        # sorted descending
        self._trajectories = []  # parallel to _scores
        self._returns = []       # parallel to _scores

    @property
    def size(self):
        return len(self._trajectories)

    def add(self, trajectories, returns):
        """Add trajectories via sorted merge into the buffer.

        The new batch is scored and sorted, then merged into the main
        sorted buffer. If the buffer exceeds max_buffer_size, the lowest-
        scoring entries are dropped.

        Args:
            trajectories: list of dicts with "obs" and "actions" arrays
            returns: list of per-player return arrays, shape (num_players,)
        """
        if not trajectories:
            return

        # Score and sort the new batch (descending)
        new_items = []
        for traj, ret in zip(trajectories, returns):
            ret = np.array(ret)
            score = self._criterion(ret)
            new_items.append((score, traj, ret))
        new_items.sort(key=lambda x: x[0], reverse=True)

        if not self._scores:
            # Buffer empty — just assign
            self._scores = [item[0] for item in new_items]
            self._trajectories = [item[1] for item in new_items]
            self._returns = [item[2] for item in new_items]
        else:
            # Merge: walk both sorted lists (both descending)
            merged_scores = []
            merged_trajs = []
            merged_rets = []

            i, j = 0, 0
            old_n = len(self._scores)
            new_n = len(new_items)

            while i < old_n and j < new_n:
                if self._scores[i] >= new_items[j][0]:
                    merged_scores.append(self._scores[i])
                    merged_trajs.append(self._trajectories[i])
                    merged_rets.append(self._returns[i])
                    i += 1
                else:
                    merged_scores.append(new_items[j][0])
                    merged_trajs.append(new_items[j][1])
                    merged_rets.append(new_items[j][2])
                    j += 1

            # Append remainder
            while i < old_n:
                merged_scores.append(self._scores[i])
                merged_trajs.append(self._trajectories[i])
                merged_rets.append(self._returns[i])
                i += 1
            while j < new_n:
                merged_scores.append(new_items[j][0])
                merged_trajs.append(new_items[j][1])
                merged_rets.append(new_items[j][2])
                j += 1

            self._scores = merged_scores
            self._trajectories = merged_trajs
            self._returns = merged_rets

        # Cap at max_buffer_size (drop lowest-scoring tail)
        if len(self._scores) > self.max_buffer_size:
            self._scores = self._scores[:self.max_buffer_size]
            self._trajectories = self._trajectories[:self.max_buffer_size]
            self._returns = self._returns[:self.max_buffer_size]

    def get_obs_action_pairs(self, n=None):
        """Extract (obs, action) pairs from the top-N trajectories for BC.

        Args:
            n: Number of top trajectories to use. Defaults to self.top_n.

        Returns:
            dict with "obs": np.array (M, obs_dim), "act": np.array (M,)
            where M is total transitions across top-N trajectories.
        """
        n = n or self.top_n
        n = min(n, len(self._trajectories))

        all_obs = []
        all_acts = []
        for traj in self._trajectories[:n]:
            if "obs" in traj and "actions" in traj:
                obs = traj["obs"]
                acts = traj["actions"]
                if len(obs) > 0:
                    all_obs.append(obs)
                    all_acts.append(acts)

        if not all_obs:
            return {"obs": np.array([]), "act": np.array([])}

        return {
            "obs": np.concatenate(all_obs, axis=0),
            "act": np.concatenate(all_acts, axis=0).astype(np.int64),
        }

    @property
    def welfare_scores(self):
        """Return scores list (descending) for inspection."""
        return self._scores

    @property
    def returns(self):
        """Return returns list (parallel to scores) for inspection."""
        return self._returns

    def get_returns(self):
        return list(self._returns)

    def clear(self):
        self._scores = []
        self._trajectories = []
        self._returns = []
