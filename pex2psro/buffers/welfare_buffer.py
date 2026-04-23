"""Welfare buffer: maintains a sorted buffer of trajectories by welfare criterion.

The buffer stores all ingested trajectories in sorted order (descending by
welfare score). When BC needs training data, the top-N are extracted.

New batches are sorted independently, then merged into the main buffer
using a merge step (like merge-sort). The buffer is capped at a configurable
max size to bound memory.

Welfare criterion C(τ) = min_p V_p (Ex²PSRO) or sum_p V_p (max welfare).

Supports three normalization modes for asymmetric games:
  - "none": raw returns (default, for symmetric games)
  - "percentile": per-player percentile normalization (robust to skewed distributions)
  - "zscore": per-player z-score normalization

Supports per-player extraction for role-split BC training.
Supports welfare-weighted BC via optional transition weights.
"""

import bisect
import math
import numpy as np

try:
    from pex2psro import ex2_debug as _dbg
except Exception:  # pragma: no cover — defensive import path
    _dbg = None


class WelfareBuffer:
    def __init__(self, top_n, criterion="ex2psro", max_buffer_size=100000,
                 normalize_method="none", num_players=2, welfare_weighted=False):
        """
        Args:
            top_n: Number of top trajectories to extract for BC training.
            criterion: "ex2psro" (min-player return) or "max_welfare" (sum).
            max_buffer_size: Hard cap on total stored trajectories.
            normalize_method: "none", "percentile", or "zscore".
            num_players: Number of players (for normalization stats).
            welfare_weighted: If True, return per-transition weights for BC.
        """
        self.top_n = top_n
        self.max_buffer_size = max_buffer_size
        self._criterion_name = criterion
        self._normalize_method = normalize_method
        self._num_players = num_players
        self._welfare_weighted = welfare_weighted

        if criterion == "ex2psro":
            self._raw_criterion = lambda r: float(min(r))
        elif criterion == "max_welfare":
            self._raw_criterion = lambda r: float(sum(r))
        else:
            self._raw_criterion = lambda r: float(min(r))

        # Stored in descending order of welfare score
        self._scores = []        # sorted descending
        self._trajectories = []  # parallel to _scores
        self._returns = []       # parallel to _scores
        self._needs_rescore = False

        # Percentile normalization: sorted return history per player
        self._return_history = [[] for _ in range(num_players)]

        # Z-score normalization: Welford online stats per player
        self._welford_n = np.zeros(num_players, dtype=np.int64)
        self._welford_mean = np.zeros(num_players, dtype=np.float64)
        self._welford_m2 = np.zeros(num_players, dtype=np.float64)

    # =================================================================
    # Normalization helpers
    # =================================================================

    def _update_stats(self, ret):
        """Update per-player normalization stats from a return vector."""
        for p in range(self._num_players):
            v = float(ret[p])
            if self._normalize_method == "percentile":
                bisect.insort(self._return_history[p], v)
            if self._normalize_method == "zscore":
                # Welford's online algorithm
                n = self._welford_n[p] + 1
                delta = v - self._welford_mean[p]
                mean = self._welford_mean[p] + delta / n
                delta2 = v - mean
                self._welford_n[p] = n
                self._welford_mean[p] = mean
                self._welford_m2[p] += delta * delta2

    def _normalize_return(self, player, value):
        """Normalize a single player's return value."""
        if self._normalize_method == "percentile":
            hist = self._return_history[player]
            if len(hist) < 2:
                return value
            rank = bisect.bisect_left(hist, value)
            return rank / len(hist)
        elif self._normalize_method == "zscore":
            n = self._welford_n[player]
            if n < 2:
                return value
            std = math.sqrt(self._welford_m2[player] / (n - 1))
            if std < 1e-8:
                return 0.0
            return (value - self._welford_mean[player]) / std
        else:
            return value

    def _compute_score(self, ret):
        """Compute welfare score, applying normalization if configured."""
        if self._normalize_method == "none":
            return self._raw_criterion(ret)
        normalized = [self._normalize_return(p, float(ret[p]))
                      for p in range(self._num_players)]
        return self._raw_criterion(normalized)

    def _rescore_if_needed(self):
        """Re-rank buffer using current normalization stats."""
        if not self._needs_rescore or self._normalize_method == "none":
            return
        self._needs_rescore = False
        if not self._scores:
            return
        # Recompute all scores
        new_scores = [self._compute_score(ret) for ret in self._returns]
        # Sort by score descending
        indices = sorted(range(len(new_scores)),
                         key=lambda i: new_scores[i], reverse=True)
        self._scores = [new_scores[i] for i in indices]
        self._trajectories = [self._trajectories[i] for i in indices]
        self._returns = [self._returns[i] for i in indices]

    # =================================================================
    # Core buffer operations
    # =================================================================

    @property
    def size(self):
        return len(self._trajectories)

    def add(self, trajectories, returns):
        """Add trajectories via sorted merge into the buffer.

        Args:
            trajectories: list of dicts with "obs", "actions", optional "player_ids"
            returns: list of per-player return arrays, shape (num_players,)
        """
        if not trajectories:
            if _dbg is not None:
                _dbg.dprint(
                    "BUF-MERGE",
                    "called with empty trajectory batch; buffer_size={}".format(
                        len(self._scores)))
            return

        # EX2DBG — incoming batch snapshot BEFORE merge.
        if _dbg is not None:
            _inc_rets = np.array([np.array(r) for r in returns])
            _inc_criteria = np.array(
                [self._raw_criterion(np.array(r)) for r in returns])
            _inc_welfare = _inc_rets.sum(axis=1)
            _dbg.dprint(
                "BUF-MERGE",
                "incoming_batch={} existing_buffer={} top_n={} "
                "max_buffer={} criterion={} normalize={}".format(
                    len(trajectories), len(self._scores), self.top_n,
                    self.max_buffer_size, self._criterion_name,
                    self._normalize_method))
            _dbg.dprint(
                "BUF-MERGE",
                "incoming_welfare_sum: {}".format(_dbg.stats(_inc_welfare)))
            for _p in range(self._num_players):
                _dbg.dprint(
                    "BUF-MERGE",
                    "incoming_p{}: {}".format(_p, _dbg.stats(_inc_rets[:, _p])))
            _dbg.dprint(
                "BUF-MERGE",
                "incoming_C(tau) raw: {}".format(_dbg.stats(_inc_criteria)))

        # Update normalization stats
        for ret in returns:
            self._update_stats(np.array(ret))

        # Score and sort the new batch (descending)
        new_items = []
        for traj, ret in zip(trajectories, returns):
            ret = np.array(ret)
            score = self._compute_score(ret)
            new_items.append((score, traj, ret))
        new_items.sort(key=lambda x: x[0], reverse=True)

        if not self._scores:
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

        # Cap at max_buffer_size
        _n_before_cap = len(self._scores)
        if len(self._scores) > self.max_buffer_size:
            self._scores = self._scores[:self.max_buffer_size]
            self._trajectories = self._trajectories[:self.max_buffer_size]
            self._returns = self._returns[:self.max_buffer_size]
        _dropped_to_cap = _n_before_cap - len(self._scores)

        # Normalization stats changed — scores may need recalculation
        if self._normalize_method != "none":
            self._needs_rescore = True

        # EX2DBG — buffer snapshot AFTER merge+cap.
        if _dbg is not None and len(self._scores) > 0:
            _rets_np = np.array([np.array(r) for r in self._returns])
            _scores_np = np.array(self._scores)
            _welfare_np = _rets_np.sum(axis=1)
            _traj_lens = [
                len(t.get("obs", [])) if isinstance(t, dict) else 0
                for t in self._trajectories]
            _dbg.dprint(
                "BUF-AFTER",
                "buffer_size={} dropped_to_cap={} incoming_merged={}".format(
                    len(self._scores), _dropped_to_cap, len(trajectories)))
            _dbg.dprint(
                "BUF-AFTER",
                "score_stats: {}".format(_dbg.stats(_scores_np)))
            _dbg.dprint(
                "BUF-AFTER",
                "welfare_sum: {}".format(_dbg.stats(_welfare_np)))
            for _p in range(self._num_players):
                _dbg.dprint(
                    "BUF-AFTER",
                    "player{}_payoffs: {}".format(
                        _p, _dbg.stats(_rets_np[:, _p])))
            # Top-K & bottom-K (buffer is descending, so first=top, last=bottom).
            _k = min(_dbg.BUFFER_TOP_K, len(self._scores))
            for _i in range(_k):
                _rr = [round(float(_rets_np[_i, _p]), 4)
                       for _p in range(self._num_players)]
                _dbg.dprint(
                    "BUF-AFTER",
                    "  TOP rank={} score={:.4f} per_player={} len={}".format(
                        _i, float(_scores_np[_i]), _rr, _traj_lens[_i]))
            for _i in range(max(0, len(self._scores) - _k), len(self._scores)):
                _rr = [round(float(_rets_np[_i, _p]), 4)
                       for _p in range(self._num_players)]
                _dbg.dprint(
                    "BUF-AFTER",
                    "  BOT rank={} score={:.4f} per_player={} len={}".format(
                        _i, float(_scores_np[_i]), _rr, _traj_lens[_i]))
            if _traj_lens:
                _dbg.dprint(
                    "BUF-AFTER",
                    "traj_lengths: {}".format(_dbg.stats(_traj_lens, prec=2)))

    def get_obs_action_pairs(self, n=None, player_id=None):
        """Extract (obs, action) pairs from the top-N trajectories for BC.

        Args:
            n: Number of top trajectories to use. Defaults to self.top_n.
            player_id: If not None, only return transitions from this player.
                Requires "player_ids" in trajectory dicts.

        Returns:
            dict with "obs": np.array, "act": np.array, and optionally
            "weights": np.array (when welfare_weighted=True).
        """
        self._rescore_if_needed()

        n = n or self.top_n
        n = min(n, len(self._trajectories))

        all_obs = []
        all_acts = []
        all_weights = []

        for idx in range(n):
            traj = self._trajectories[idx]
            if "obs" not in traj or "actions" not in traj:
                continue
            obs = traj["obs"]
            acts = traj["actions"]
            if len(obs) == 0:
                continue

            # Per-player filtering
            if player_id is not None and "player_ids" in traj:
                mask = traj["player_ids"] == player_id
                obs = obs[mask]
                acts = acts[mask]
                if len(obs) == 0:
                    continue

            all_obs.append(obs)
            all_acts.append(acts)

            # Welfare-weighted: each transition gets the trajectory's score
            if self._welfare_weighted:
                all_weights.append(
                    np.full(len(obs), self._scores[idx], dtype=np.float32))

        if not all_obs:
            result = {"obs": np.array([]), "act": np.array([])}
            if self._welfare_weighted:
                result["weights"] = np.array([])
            return result

        # Handle mixed obs dimensions (e.g., game table 10-dim vs SAC 12-dim)
        # by right-aligning: pad shorter obs with leading zeros
        max_dim = max(o.shape[-1] for o in all_obs)
        padded_obs = []
        for o in all_obs:
            if o.shape[-1] < max_dim:
                pad_width = max_dim - o.shape[-1]
                o = np.pad(o, ((0, 0), (pad_width, 0)), constant_values=0.0)
            padded_obs.append(o)

        result = {
            "obs": np.concatenate(padded_obs, axis=0),
            "act": np.concatenate(all_acts, axis=0).astype(np.int64),
        }
        if self._welfare_weighted and all_weights:
            weights = np.concatenate(all_weights)
            # Normalize weights to mean=1 (so loss scale is unchanged)
            w_mean = weights.mean()
            if w_mean > 1e-8:
                weights = weights / w_mean
            result["weights"] = weights

        # EX2DBG — what BC gets.
        if _dbg is not None:
            _dbg.dprint(
                "BC-FEED",
                "requested_top_n={} extracted_trajectories={} "
                "total_obs={} total_actions={} player_id={} welfare_weighted={}".format(
                    n, len(all_obs), len(result["obs"]), len(result["act"]),
                    player_id, self._welfare_weighted))

        return result

    # =================================================================
    # Inspection
    # =================================================================

    @property
    def welfare_scores(self):
        return self._scores

    @property
    def returns(self):
        return self._returns

    def get_returns(self):
        return list(self._returns)

    def top_raw_welfare(self):
        """Return the highest raw social welfare (sum over players) in the buffer.

        NOTE: This is the sum of per-player returns, independent of the
        selection criterion. Use `top_raw_criterion()` to inspect the criterion
        score (e.g. min-welfare under 'ex2psro').
        """
        if not self._returns:
            return 0.0
        return max(float(sum(ret)) for ret in self._returns)

    def top_raw_criterion(self):
        """Highest criterion score (min-welfare / sum / whatever) in buffer."""
        if not self._returns:
            return 0.0
        return max(self._raw_criterion(ret) for ret in self._returns)

    def count_above_thresholds(self, thresholds):
        """Return dict of {threshold: count} for raw social welfare >= threshold.

        Uses sum(ret) across players, NOT the selection criterion.
        """
        if not self._returns:
            return {t: 0 for t in thresholds}
        welfares = [float(sum(ret)) for ret in self._returns]
        return {t: sum(1 for w in welfares if w >= t) for t in thresholds}

    def clear(self):
        self._scores = []
        self._trajectories = []
        self._returns = []
        self._needs_rescore = False
        self._return_history = [[] for _ in range(self._num_players)]
        self._welford_n[:] = 0
        self._welford_mean[:] = 0
        self._welford_m2[:] = 0
