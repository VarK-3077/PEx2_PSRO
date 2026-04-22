"""
Ex2PSRO instrumentation helpers.

All output lines are prefixed with [EX2DBG:<tag>] so they can be grepped.
Toggle with EX2_DEBUG env var (default ON). Set EX2_DEBUG=0 to disable.
Numeric print cadence controllable via EX2_SAC_PRINT_EVERY / EX2_BC_PRINT_EVERY.

Used by:
  - psro_v2/rl_oracle_cooperative.py      (PSRO loop, trajectory buffer)
  - imitation_deep.py                     (BC / exploration policy training)
  - imitation_fine_tune.py                (SAC + KL regularization)
  - examples/psro_v2_simultaneous.py      (per-iteration welfare)
"""

import os
import sys
import time
import numpy as np


def _envflag(name, default="1"):
    return os.environ.get(name, default) not in ("0", "false", "False", "")


EX2_DEBUG = _envflag("EX2_DEBUG", "1")
SAC_PRINT_EVERY = int(os.environ.get("EX2_SAC_PRINT_EVERY", "200"))
BC_PRINT_EVERY = int(os.environ.get("EX2_BC_PRINT_EVERY", "1"))
BUFFER_TOP_K = int(os.environ.get("EX2_BUFFER_TOP_K", "5"))


def dprint(tag, *args):
    if EX2_DEBUG:
        print("[EX2DBG:{}]".format(tag), *args, flush=True)


def stats(arr, prec=4):
    a = np.asarray(arr, dtype=float).ravel()
    if a.size == 0:
        return "EMPTY"
    fmt = "{:." + str(prec) + "f}"
    return ("n={} min=" + fmt + " max=" + fmt +
            " mean=" + fmt + " std=" + fmt + " med=" + fmt).format(
                a.size, a.min(), a.max(), a.mean(), a.std(),
                float(np.median(a)))


def top_bottom_idx(arr, k=None):
    """Return (top_k_indices_desc, bottom_k_indices_asc) of arr."""
    if k is None:
        k = BUFFER_TOP_K
    a = np.asarray(arr)
    if a.size == 0:
        return [], []
    order = np.argsort(a)
    return order[-k:][::-1].tolist(), order[:k].tolist()


def dprint_buffer(high_returns, trajectory_lengths, criteria_values,
                  rejected_count=None, accepted_count=None,
                  cutoff=None, num_players=2, tag="BUF"):
    """Print comprehensive trajectory-buffer snapshot."""
    if not EX2_DEBUG:
        return
    n = len(criteria_values) if criteria_values is not None else len(high_returns[0])
    dprint(tag, "buffer_size={} rejected={} accepted={}".format(
        n, rejected_count, accepted_count))
    if cutoff is not None:
        dprint(tag, "cutoff_returns={}".format(cutoff))
    for p in range(num_players):
        dprint(tag, "player{}_payoffs: {}".format(p, stats(high_returns[p])))
    if n > 0:
        welfare = np.sum([np.asarray(high_returns[p]) for p in range(num_players)], axis=0)
        dprint(tag, "welfare_sum:      {}".format(stats(welfare)))
        if criteria_values is not None:
            dprint(tag, "criterion_C(tau): {}".format(stats(criteria_values)))
            top, bot = top_bottom_idx(criteria_values)
            for label, idxs in (("TOP", top), ("BOT", bot)):
                for i in idxs:
                    per_player = [round(high_returns[p][i], 4) for p in range(num_players)]
                    dprint(tag, "  {} idx={} C={:.4f} per_player={} len={}".format(
                        label, i, float(criteria_values[i]), per_player,
                        trajectory_lengths[i] if trajectory_lengths is not None else "?"))
    if trajectory_lengths is not None and len(trajectory_lengths) > 0:
        dprint(tag, "traj_lengths:     {}".format(stats(trajectory_lengths, prec=2)))


class WindowTimer:
    """Accumulate numeric series across a window; dump stats on demand."""
    def __init__(self):
        self.data = {}
        self.t0 = time.time()

    def add(self, key, v):
        self.data.setdefault(key, []).append(float(v))

    def count(self, key):
        return len(self.data.get(key, []))

    def dump(self, tag, header=""):
        if not EX2_DEBUG:
            self.data = {}
            return
        if header:
            dprint(tag, header)
        for key in sorted(self.data.keys()):
            dprint(tag, "  {:<20s} {}".format(key, stats(self.data[key])))
        elapsed = time.time() - self.t0
        dprint(tag, "  window_wallclock_s={:.2f}".format(elapsed))
        self.data = {}
        self.t0 = time.time()

    def reset(self):
        self.data = {}
        self.t0 = time.time()
