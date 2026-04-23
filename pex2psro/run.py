"""PEx2PSRO entry point.

Usage:
    python -m pex2psro.run --config configs/naive_mdp.yaml
    python -m pex2psro.run  # uses defaults (naive_mdp)
"""

import argparse
import time
import sys
import os

# Default JAX to GPU
os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
# Suppress XLA triton compilation noise
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_triton_gemm_any=false")

import numpy as np

# Ensure open_spiel is on the path
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_open_spiel_root = os.path.join(_project_root, "open_spiel")
if _open_spiel_root not in sys.path:
    sys.path.insert(0, _open_spiel_root)

import pyspiel
from open_spiel.python import rl_environment
from open_spiel.python import policy

from open_spiel.python.algorithms.psro_v2 import psro_v2
from open_spiel.python.algorithms.psro_v2 import rl_oracle_cooperative
from open_spiel.python.algorithms.psro_v2 import rl_policy
from open_spiel.python.algorithms.psro_v2 import strategy_selectors
from open_spiel.python.algorithms.psro_v2 import utils

from pex2psro.config import load_config, PEx2Config


def _seed_welfare_buffer(oracle, cfg, env, obs_type):
    """Seed welfare buffer with high-welfare trajectories from random play.

    Game-agnostic: runs many random rollouts and keeps the best by welfare
    criterion. No game-specific heuristics — works for any game.
    """
    from open_spiel.python.algorithms.psro_v2 import abstract_meta_trainer
    game = env.game
    num_seeds = getattr(cfg.buffer, 'seed_rollouts', 5000)

    use_obs = (obs_type == rl_environment.ObservationType.OBSERVATION)
    seed_trajs = []
    seed_returns = []

    for _ in range(num_seeds):
        state = game.new_initial_state()
        while state.is_chance_node():
            outcomes, probs = zip(*state.chance_outcomes())
            state.apply_action(np.random.choice(outcomes, p=probs))

        timesteps = [abstract_meta_trainer.get_time_step(state, use_obs)]
        actions = []

        while not state.is_terminal():
            player = state.current_player()
            if state.is_simultaneous_node():
                legal_0 = state.legal_actions(0)
                legal_1 = state.legal_actions(1)
                a0 = np.random.choice(legal_0)
                a1 = np.random.choice(legal_1)
                state.apply_actions([a0, a1])
                actions.append([a0, a1])
            else:
                legal = state.legal_actions(player)
                action = np.random.choice(legal)
                state.apply_action(action)
                actions.append([action])
            timesteps.append(abstract_meta_trainer.get_time_step(state, use_obs))

        rets = np.array(state.returns(), dtype=np.float64)
        if min(rets) > 0:
            from pex2psro.buffers.trajectory_adapter import openspiel_to_buffer_format
            num_actions = game.num_distinct_actions()
            buf_t, buf_r = openspiel_to_buffer_format(
                [timesteps], [actions], [rets],
                cfg.game.n_players, cfg.game.symmetric,
                num_actions=num_actions)
            seed_trajs.extend(buf_t)
            seed_returns.extend(buf_r)

    if seed_trajs:
        oracle.seed_welfare_buffer(seed_trajs, seed_returns)
    else:
        print("  Warning: no positive-welfare trajectories found in {} "
              "random rollouts.".format(num_seeds))


def run(cfg: PEx2Config, run_tag=""):
    np.random.seed(cfg.seed)

    # Register custom games by importing them
    try:
        import open_spiel.python.games.naive_mdp
    except ImportError:
        pass
    try:
        import open_spiel.python.games.bargaining_generalized
    except ImportError:
        pass
    try:
        import open_spiel.python.games.trust_game
    except ImportError:
        pass
    try:
        import open_spiel.python.games.stag_hunt_grid
    except ImportError:
        pass
    try:
        import open_spiel.python.games.mining_grid
    except ImportError:
        pass
    try:
        import open_spiel.python.games.harvest
    except ImportError:
        pass

    # Register JAX-native envs for vectorized training
    from functools import partial
    from pex2psro.envs.naive_mdp_jax import NaiveMDPEnv
    from pex2psro.envs.bargaining_jax import BargainingEnv
    from pex2psro.envs.matrix_game_jax import MatrixGameEnv
    use_info = cfg.game.obs_type == "information_state"
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "naive_mdp", NaiveMDPEnv)
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "bargaining_generalized", partial(BargainingEnv, use_info_state=use_info))
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "bargaining", partial(BargainingEnv, use_info_state=use_info))
    # Matrix games (one-shot simultaneous): register all supported variants
    for mg_name in ["matrix_pd", "matrix_sh", "matrix_cd", "matrix_bos",
                     "matrix_coordination", "matrix_shapleys_game"]:
        rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
            mg_name, partial(MatrixGameEnv, game_name=mg_name))
    # Trust game (asymmetric sequential)
    from pex2psro.envs.trust_game_jax import TrustGameEnv
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "trust_game", TrustGameEnv)
    # Stag hunt gridworld (asymmetric, multi-step, multi-equilibrium)
    from pex2psro.envs.stag_hunt_grid_jax import StagHuntGridEnv
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "stag_hunt_grid", StagHuntGridEnv)
    # Cooperative mining grid (asymmetric, 3 Nash equilibria)
    from pex2psro.envs.mining_grid_jax import MiningGridEnv
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "mining_grid", MiningGridEnv)
    # Negotiation (asymmetric, large action space, communication)
    from pex2psro.envs.negotiation_jax import NegotiationEnv
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "negotiation", NegotiationEnv)
    # Harvest (simultaneous 2-player grid-world social dilemma)
    from pex2psro.envs.harvest_jax import HarvestEnv
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "harvest_dense", partial(HarvestEnv, map_variant="dense"))
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "harvest_sparse", partial(HarvestEnv, map_variant="sparse"))
    # Back-compat alias: bare "harvest" uses dense map.
    rl_oracle_cooperative.RLOracleCooperative.register_jax_env(
        "harvest", partial(HarvestEnv, map_variant="dense"))

    # Load game natively via pyspiel
    game = pyspiel.load_game(cfg.game.name, cfg.game.params)

    if cfg.game.obs_type == "observation":
        obs_type = rl_environment.ObservationType.OBSERVATION
    else:
        obs_type = rl_environment.ObservationType.INFORMATION_STATE

    env = rl_environment.Environment(game, observation_type=obs_type)

    # Dimensions — use JAX env if available, else OpenSpiel
    jax_env_class = rl_oracle_cooperative.RLOracleCooperative._JAX_NATIVE_GAMES.get(
        cfg.game.name)
    if jax_env_class is not None:
        _jax_env = jax_env_class()
        game_obs_dim = _jax_env.observation_space().shape[0]
        num_actions = _jax_env.num_actions
        # BC/Imitation uses raw game obs; SAC adds mask prefix via SingleAgentWrapper
        # For role-conditioned BC, the oracle inflates the size internally
        state_representation_size = game_obs_dim
    else:
        state_representation_size = env.observation_spec()["info_state"][0]
        num_actions = env.action_spec()["num_actions"]

    print("\n" + "=" * 60)
    print("PEx2PSRO: {}".format(cfg.game.name))
    print("=" * 60)
    from dataclasses import asdict as _asdict
    _cfg_dict = _asdict(cfg)
    for section, values in _cfg_dict.items():
        if isinstance(values, dict):
            print("{}:".format(section))
            for k, v in values.items():
                print("  {}: {}".format(k, v))
        else:
            print("{}: {}".format(section, values))
    print("Obs dim: {}, Actions: {}".format(
        state_representation_size, num_actions))
    print("=" * 60 + "\n")

    from pex2psro import ex2_debug as _dbg
    _dbg.dprint(
        "RUN-BANNER",
        "game={} n_players={} symmetric={} iterations={} sims_per_entry={} "
        "training_steps={} consensus_enabled={} exp_policy_type={} "
        "policy_constraint(beta_init)={} policy_constraint_steps={} "
        "bc_epochs={} bc_min_entropy={} bc_mode={} bc_top_n={} "
        "welfare_top_n={} max_buffer_size={} criterion={} "
        "normalize={} welfare_weighted={} br_frequency={} "
        "sac_total_steps={} sac_alpha={} sac_batch={} sac_update_every={} "
        "sac_warmup={} sac_num_envs={} rrd_lambda_init={} rrd_lambda_final={} "
        "rrd_explore_init={} rrd_explore_final={} anneal_steps={} "
        "prd_gamma={} prd_iterations={} seed={}".format(
            cfg.game.name, cfg.game.n_players, cfg.game.symmetric,
            cfg.psro.iterations, cfg.psro.sims_per_entry,
            cfg.psro.training_steps, cfg.consensus.enabled,
            cfg.consensus.exploration_type, cfg.consensus.policy_constraint,
            cfg.consensus.policy_constraint_steps, cfg.consensus.bc_epochs,
            cfg.consensus.bc_min_entropy, cfg.buffer.bc_mode,
            cfg.buffer.bc_top_n, cfg.buffer.welfare_top_n,
            cfg.buffer.max_buffer_size, cfg.buffer.criterion,
            cfg.buffer.normalize_method, cfg.buffer.welfare_weighted_bc,
            cfg.psro.br_frequency, cfg.sac.total_steps, cfg.sac.alpha,
            cfg.sac.batch_size, cfg.sac.update_every, cfg.sac.warmup_steps,
            cfg.sac.num_envs, cfg.rrd.lambda_init, cfg.rrd.lambda_final,
            cfg.rrd.explore_init, cfg.rrd.explore_final,
            cfg.rrd.anneal_steps, cfg.psro.prd_gamma,
            cfg.psro.prd_iterations, cfg.seed))

    # Consensus kwargs (for the oracle)
    consensus_kwargs = {
        "consensus_oracle": "trajectory_deep",
        "consensus_imitation": cfg.consensus.enabled,
        "imitation_mode": "prob_action",
        "num_simulations_fit": cfg.buffer.welfare_top_n,
        "joint_action": False,
        "rewards_joint": False,
        "exploration_policy_type": cfg.consensus.exploration_type,
        "fine_tune": cfg.consensus.enabled,
        "clear_trajectories": cfg.consensus.clear_trajectories,
        "perturb_all": cfg.consensus.perturb_all,
        "policy_constraint": cfg.consensus.policy_constraint,
        "policy_constraint_steps": cfg.consensus.policy_constraint_steps,
        "state_representation_size": state_representation_size,
        "num_players": cfg.game.n_players,
        "symmetric": cfg.game.symmetric,
        "discount": cfg.sac.gamma,
        "hidden_layer_size": cfg.consensus.hidden_size,
        "n_hidden_layers": cfg.consensus.n_hidden,
        "deep_network_lr": cfg.consensus.bc_lr,
        "batch_size": cfg.consensus.bc_batch_size,
        "training_epochs": cfg.consensus.bc_epochs,
        "minimum_entropy": cfg.consensus.bc_min_entropy,
        "obs_type": cfg.game.obs_type,
        "num_iterations_load_only": 0,
        "sims_per_entry": cfg.psro.sims_per_entry,
    }

    # SAC config dict
    from dataclasses import asdict
    sac_config = asdict(cfg.sac)
    sac_config["state_representation_size"] = state_representation_size

    # best_response_kwargs: passed to Imitation.__init__ when creating policy shells
    best_response_kwargs = {
        "num_actions": num_actions,
        "consensus_kwargs": consensus_kwargs,
        "state_representation_size": state_representation_size,
        "num_players": cfg.game.n_players,
        "turn_based": game.get_type().dynamics == pyspiel.GameType.Dynamics.SEQUENTIAL,
        "prev_policy": None,
        "policy_constraint": cfg.consensus.policy_constraint,
        "exploration_policy_type": cfg.consensus.exploration_type,
    }

    # Create oracle
    oracle = rl_oracle_cooperative.RLOracleCooperative(
        env,
        rl_policy.SACKLPolicy,
        best_response_kwargs,
        consensus_kwargs=consensus_kwargs,
        number_training_steps=cfg.psro.training_steps,
        env_id=cfg.game.name,
        scenario_configs=cfg.game.params,
        sac_config=sac_config,
        welfare_buffer_size=cfg.buffer.welfare_top_n,
        max_buffer_size=cfg.buffer.max_buffer_size,
        welfare_criterion=cfg.buffer.criterion,
        bc_top_n=cfg.buffer.bc_top_n,
        normalize_method=cfg.buffer.normalize_method,
        welfare_weighted_bc=cfg.buffer.welfare_weighted_bc,
        bc_mode=cfg.buffer.bc_mode,
        br_frequency=cfg.psro.br_frequency,
    )

    # Seed welfare buffer with demonstration trajectories (if available)
    _seed_welfare_buffer(oracle, cfg, env, obs_type)

    # Create initial agents (uniform random)
    agents = [
        rl_policy.SACKLPolicy(env, player_id, **best_response_kwargs)
        for player_id in range(cfg.game.n_players)
    ]
    for agent in agents:
        agent.freeze()

    # Create PSRO solver
    training_strategy_selector = strategy_selectors.probabilistic
    solver = psro_v2.PSROSolver(
        env.game,
        oracle,
        initial_policies=agents,
        training_strategy_selector=training_strategy_selector,
        sims_per_entry=cfg.psro.sims_per_entry,
        number_policies_selected=cfg.psro.number_policies_selected,
        meta_strategy_method="prd_collab",
        prd_iterations=cfg.psro.prd_iterations,
        prd_gamma=cfg.psro.prd_gamma,
        use_observation=(obs_type == rl_environment.ObservationType.OBSERVATION),
        sample_from_marginals=True,
        regret_lambda=cfg.rrd.lambda_init,
        explore_mss=cfg.rrd.explore_init,
        consensus_imitation=cfg.consensus.enabled,
        symmetric_game=cfg.game.symmetric,
    )

    def _compute_eq_welfare(meta_game, meta_probabilities):
        welfare = sum(meta_game)
        if cfg.game.symmetric:
            sigma = np.array(meta_probabilities[0])
            return float(sigma @ welfare @ sigma)
        else:
            s0 = np.array(meta_probabilities[0])
            s1 = np.array(meta_probabilities[1])
            return float(s0 @ welfare @ s1)

    def _compute_nash_regret(meta_game, meta_probabilities):
        """Compute Nash regret per player (Equation 8).

        Regret_p = max_π u_p(π, σ_{-p}) - u_p(σ)
        """
        from open_spiel.python.algorithms.projected_replicator_dynamics import (
            _partial_multi_dot)
        num_p = len(meta_game)
        strategies = [np.array(meta_probabilities[p]) for p in range(num_p)]
        regrets = []
        for p in range(num_p):
            values_per_action = _partial_multi_dot(
                meta_game[p], strategies, p)
            current_value = np.dot(strategies[p], values_per_action)
            best_deviation = np.max(values_per_action)
            regrets.append(max(best_deviation - current_value, 0.0))
        return regrets

    def _compute_per_player_welfare(meta_game, meta_probabilities):
        """Expected payoff for each player under the meta-strategy."""
        per_player = []
        for p in range(len(meta_game)):
            if cfg.game.symmetric:
                sigma = np.array(meta_probabilities[0])
                per_player.append(float(sigma @ meta_game[p] @ sigma))
            else:
                s0 = np.array(meta_probabilities[0])
                s1 = np.array(meta_probabilities[1])
                per_player.append(float(s0 @ meta_game[p] @ s1))
        return per_player

    # Main PSRO loop
    start_time = time.time()
    utils.display_meta_game(solver.get_meta_game())

    best_eq_welfare = -np.inf
    best_eq_iteration = -1
    iteration_log = []  # per-iteration metrics for analysis

    for iteration in range(cfg.psro.iterations):
        print("\n" + "=" * 60)
        print("PSRO Iteration {}".format(iteration))
        print("Time elapsed: {:.1f}s".format(time.time() - start_time))
        print("=" * 60)

        # EX2DBG — per-iter β (annealed) and current RRD λ.
        _beta_now = cfg.consensus.policy_constraint * max(
            1 - (iteration - 0) / max(cfg.consensus.policy_constraint_steps, 1),
            0) if cfg.consensus.policy_constraint_steps > 0 else 0.0
        _dbg.dprint(
            "ITER-START",
            "psro_iter={} beta_init={} beta_now={} beta_decay_steps={} "
            "rrd_lambda_now={} rrd_explore_now={} consensus_enabled={} "
            "br_frequency={} elapsed_s={:.1f}".format(
                iteration, cfg.consensus.policy_constraint, _beta_now,
                cfg.consensus.policy_constraint_steps,
                getattr(solver, '_regret_lambda', cfg.rrd.lambda_init),
                getattr(solver, '_explore_mss', cfg.rrd.explore_init),
                cfg.consensus.enabled, cfg.psro.br_frequency,
                time.time() - start_time))

        solver.iteration()

        # Display results
        meta_game = solver.get_meta_game()
        meta_probabilities = solver.get_meta_strategies()

        utils.display_meta_game(meta_game)
        print("Meta-strategy probabilities:")
        for i, arr in enumerate(meta_probabilities):
            line = " ".join("{:.4f}".format(p) for p in arr)
            print("  Player {}: {}".format(i, line))

        # Compute metrics
        eq_w = _compute_eq_welfare(meta_game, meta_probabilities)
        regrets = _compute_nash_regret(meta_game, meta_probabilities)
        per_player = _compute_per_player_welfare(meta_game, meta_probabilities)
        total_regret = sum(regrets)

        print("Equilibrium Social Welfare: {:.2f}".format(eq_w))
        print("Per-player payoffs: {}".format(
            ", ".join("P{}={:.2f}".format(i, v) for i, v in enumerate(per_player))))
        print("Nash Regret: {} (total={:.4f})".format(
            ", ".join("P{}={:.4f}".format(i, r) for i, r in enumerate(regrets)),
            total_regret))

        if eq_w > best_eq_welfare:
            best_eq_welfare = eq_w
            best_eq_iteration = iteration

        # EX2DBG — structured per-iter welfare/empgame/MSS lines.
        _dbg.dprint(
            "ITER-WELFARE",
            "psro_iter={} num_policies_per_player={} "
            "per_player_welfare={} total_welfare={:.4f} total_regret={:.4f} "
            "per_player_regret={}".format(
                iteration, [len(a) for a in meta_probabilities],
                [round(v, 4) for v in per_player], eq_w, total_regret,
                [round(r, 4) for r in regrets]))
        try:
            for _pi, _mg in enumerate(meta_game):
                _mg_arr = np.asarray(_mg)
                _dbg.dprint(
                    "ITER-EMPGAME",
                    "psro_iter={} p{} payoff_matrix_stats: {}".format(
                        iteration, _pi, _dbg.stats(_mg_arr)))
            _welfare_cells = sum(np.asarray(_mg) for _mg in meta_game)
            _dbg.dprint(
                "ITER-EMPGAME",
                "psro_iter={} welfare_cell_distr: {}".format(
                    iteration, _dbg.stats(_welfare_cells)))
        except Exception as _e:
            _dbg.dprint("ITER-EMPGAME",
                        "compute_failed: {}".format(repr(_e)))
        for _i, _arr in enumerate(meta_probabilities):
            _arr_np = np.asarray(_arr)
            _ent = float(-np.sum(_arr_np * np.log(np.clip(_arr_np, 1e-12, 1.0))))
            _dbg.dprint(
                "ITER-MSS",
                "psro_iter={} p{} mss_entropy={:.4f} max_prob={:.4f} "
                "support_size={}".format(
                    iteration, _i, _ent, float(_arr_np.max()),
                    int(np.sum(_arr_np > 1e-6))))

        # EX2DBG — buffer snapshot after iter.
        try:
            _buf = oracle._get_active_buffer(0)
            if _buf is not None and _buf.size > 0:
                _rets = np.array(_buf.get_returns())
                _wel = _rets.sum(axis=1)
                _scores = np.array(_buf.welfare_scores)
                _dbg.dprint(
                    "BUF-ITER",
                    "psro_iter={} buffer_size={} "
                    "top_raw_welfare={:.4f} criterion_score_stats={} "
                    "welfare_stats={} per_player_p0_stats={} "
                    "per_player_p1_stats={}".format(
                        iteration, _buf.size, _buf.top_raw_welfare(),
                        _dbg.stats(_scores), _dbg.stats(_wel),
                        _dbg.stats(_rets[:, 0]),
                        _dbg.stats(_rets[:, 1]) if _rets.shape[1] > 1 else "n/a"))
        except Exception as _e:
            _dbg.dprint("BUF-ITER",
                        "buffer_read_failed: {}".format(repr(_e)))

        # Store per-iteration data
        iteration_log.append({
            "iteration": iteration,
            "eq_welfare": eq_w,
            "per_player_payoffs": per_player,
            "regrets": regrets,
            "total_regret": total_regret,
            "num_strategies": meta_game[0].shape[0],
            "time_elapsed": time.time() - start_time,
        })

        # Anneal thresholds
        remaining = cfg.rrd.anneal_steps - iteration - 1
        solver.update_regret_threshold(cfg.rrd.lambda_final, remaining)
        solver.update_explore_threshold(cfg.rrd.explore_final, remaining)

    total_time = time.time() - start_time
    final_welfare = _compute_eq_welfare(
        solver.get_meta_game(), solver.get_meta_strategies())
    final_regrets = _compute_nash_regret(
        solver.get_meta_game(), solver.get_meta_strategies())
    final_per_player = _compute_per_player_welfare(
        solver.get_meta_game(), solver.get_meta_strategies())

    print("\n" + "=" * 60)
    print("PEx2PSRO completed in {:.1f}s ({:.1f} min)".format(
        total_time, total_time / 60))
    print("Final Equilibrium Social Welfare: {:.2f}".format(final_welfare))
    print("Best Equilibrium Social Welfare: {:.2f} (iteration {})".format(
        best_eq_welfare, best_eq_iteration))
    print("Final Per-player payoffs: {}".format(
        ", ".join("P{}={:.2f}".format(i, v) for i, v in enumerate(final_per_player))))
    print("Final Nash Regret: {} (total={:.4f})".format(
        ", ".join("P{}={:.4f}".format(i, r) for i, r in enumerate(final_regrets)),
        sum(final_regrets)))

    # Welfare buffer statistics
    buf = oracle._get_active_buffer(0)
    if buf is not None:
        print("Buffer top raw welfare: {:.2f}".format(buf.top_raw_welfare()))
        thresholds = cfg.buffer.welfare_thresholds
        if thresholds:
            counts = buf.count_above_thresholds(thresholds)
            for t in sorted(thresholds):
                print("  Buffer entries with raw welfare >= {}: {}".format(t, counts[t]))

    # Save per-iteration metrics to NPY for plotting/analysis
    save_dir = cfg.save_path
    welfare_series = np.array([d["eq_welfare"] for d in iteration_log])
    regret_series = np.array([d["total_regret"] for d in iteration_log])
    per_player_series = np.array([d["per_player_payoffs"] for d in iteration_log])
    regret_per_player_series = np.array([d["regrets"] for d in iteration_log])

    from datetime import datetime
    tag_suffix = "_{}".format(run_tag) if run_tag else ""
    tag = "{}{}".format(datetime.now().strftime("%m%d_%H%M"), tag_suffix)
    np.savez(os.path.join(save_dir, "metrics_{}.npz".format(tag)),
             welfare=welfare_series,
             regret=regret_series,
             per_player_payoffs=per_player_series,
             regret_per_player=regret_per_player_series,
             final_welfare=final_welfare,
             best_welfare=best_eq_welfare,
             best_iteration=best_eq_iteration,
             final_regret=np.array(final_regrets))
    print("Metrics saved to {}/metrics_{}.npz".format(save_dir, tag))
    print("=" * 60)


class _Tee:
    """Write to both stdout and a file."""
    def __init__(self, file, stream):
        self.file = file
        self.stream = stream
    def write(self, data):
        self.stream.write(data)
        self.file.write(data)
    def flush(self):
        self.stream.flush()
        self.file.flush()


def main():
    parser = argparse.ArgumentParser("PEx2PSRO")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--tag", type=str, default="",
                        help="Tag appended to log/metrics filenames (e.g. variant name)")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # Tee all output to a log file
    save_dir = cfg.save_path
    os.makedirs(save_dir, exist_ok=True)
    from datetime import datetime
    suffix = "_{}".format(args.tag) if args.tag else ""
    log_name = "output_{}{}.log".format(datetime.now().strftime("%m%d_%H%M"), suffix)
    log_path = os.path.join(save_dir, log_name)
    with open(log_path, "w") as log_file:
        tee = _Tee(log_file, sys.stdout)
        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            run(cfg, run_tag=args.tag)
        finally:
            sys.stdout = old_stdout
    print("Log saved to {}".format(log_path))


if __name__ == "__main__":
    main()
