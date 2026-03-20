"""Parallel simulator that dispatches matchups to Ray workers."""

import ray

from open_spiel.python.algorithms.psro_v2.parallel.rollout_worker import SimulationWorker


class ParallelSimulator:
    """Manages a pool of SimulationWorker actors for parallel game table updates.

    Usage:
        simulator = ParallelSimulator(num_workers=8)
        results = simulator.simulate_batch(game, matchups, sims_per_entry, use_observation)
        simulator.shutdown()
    """

    def __init__(self, num_workers=4):
        """Initialize the worker pool.

        Args:
            num_workers: Number of Ray SimulationWorker actors.
        """
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        self._workers = [SimulationWorker.remote() for _ in range(num_workers)]

    def simulate_batch(self, game, matchups, sims_per_entry, use_observation):
        """Run all matchups in parallel.

        Args:
            game: OpenSpiel game object.
            matchups: List of dicts, each with:
                "index": Tuple[int, ...] — the meta_games index
                "policies": List[Policy] — one policy per player for this matchup
            sims_per_entry: Number of episodes per matchup.
            use_observation: Whether to use observation_tensor.

        Returns:
            List of dicts, each with:
                "index": the meta_games index tuple
                "utilities": np.ndarray of averaged returns per player
                "trajectories": List of trajectory lists
                "actions": List of action lists
                "returns": List of per-episode return arrays
        """
        if not matchups:
            return []

        game_ref = ray.put(game)

        # Submit all matchups as individual Ray tasks (not using ActorPool
        # to avoid ordering issues with map_unordered). Each future carries
        # its index so results can be matched back.
        futures = {}
        available_workers = list(self._workers)
        pending = list(enumerate(matchups))
        results = []

        while pending or futures:
            # Submit work to available workers
            while available_workers and pending:
                idx, matchup = pending.pop(0)
                worker = available_workers.pop(0)
                future = worker.simulate_matchup.remote(
                    game_ref,
                    matchup["policies"],
                    sims_per_entry,
                    use_observation,
                )
                futures[future] = (idx, matchup["index"], worker)

            # Wait for any result
            if futures:
                ready, _ = ray.wait(list(futures.keys()), num_returns=1)
                for future in ready:
                    idx, index_tuple, worker = futures.pop(future)
                    utilities, trajectories, actions, returns = ray.get(future)
                    results.append({
                        "index": index_tuple,
                        "utilities": utilities,
                        "trajectories": trajectories,
                        "actions": actions,
                        "returns": returns,
                    })
                    available_workers.append(worker)

        return results

    def shutdown(self):
        """Kill all worker actors."""
        for worker in self._workers:
            ray.kill(worker)
        self._workers = []
