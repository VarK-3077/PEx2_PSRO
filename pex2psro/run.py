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


def run(cfg: PEx2Config):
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
        state_representation_size = game_obs_dim
    else:
        state_representation_size = env.observation_spec()["info_state"][0]
        num_actions = env.action_spec()["num_actions"]

    print("\n" + "=" * 60)
    print("PEx2PSRO: {}".format(cfg.game.name))
    print("  Players: {}, Symmetric: {}".format(
        cfg.game.n_players, cfg.game.symmetric))
    print("  Obs dim: {}, Actions: {}".format(
        state_representation_size, num_actions))
    print("  PSRO iterations: {}".format(cfg.psro.iterations))
    print("  SAC steps: {}, β_init: {}".format(
        cfg.sac.total_steps, cfg.consensus.policy_constraint))
    print("  Welfare buffer: top_n={}, criterion={}".format(
        cfg.buffer.welfare_top_n, cfg.buffer.criterion))
    print("=" * 60 + "\n")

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
        joint_buffer=cfg.buffer.joint_buffer,
    )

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

    # Main PSRO loop
    start_time = time.time()
    utils.display_meta_game(solver.get_meta_game())

    for iteration in range(cfg.psro.iterations):
        print("\n" + "=" * 60)
        print("PSRO Iteration {}".format(iteration))
        print("Time elapsed: {:.1f}s".format(time.time() - start_time))
        print("=" * 60)

        solver.iteration()

        # Display results
        meta_game = solver.get_meta_game()
        meta_probabilities = solver.get_meta_strategies()

        utils.display_meta_game(meta_game)
        print("Meta-strategy probabilities:")
        for i, arr in enumerate(meta_probabilities):
            line = " ".join("{:.4f}".format(p) for p in arr)
            print("  Player {}: {}".format(i, line))

        # Anneal thresholds
        remaining = cfg.rrd.anneal_steps - iteration - 1
        solver.update_regret_threshold(cfg.rrd.lambda_final, remaining)
        solver.update_explore_threshold(cfg.rrd.explore_final, remaining)

    total_time = time.time() - start_time
    print("\nPEx2PSRO completed in {:.1f}s ({:.1f} min)".format(
        total_time, total_time / 60))

    # Compute and display equilibrium welfare
    meta_game = solver.get_meta_game()
    meta_probabilities = solver.get_meta_strategies()
    welfare = sum(meta_game)
    if cfg.game.symmetric:
        sigma = np.array(meta_probabilities[0])
        eq_welfare = sigma @ welfare @ sigma
    else:
        sigma_0 = np.array(meta_probabilities[0])
        sigma_1 = np.array(meta_probabilities[1])
        eq_welfare = sigma_0 @ welfare @ sigma_1
    print("\nEquilibrium Social Welfare: {:.2f}".format(eq_welfare))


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
    args = parser.parse_args()
    cfg = load_config(args.config)

    # Tee all output to a log file
    save_dir = cfg.save_path
    os.makedirs(save_dir, exist_ok=True)
    from datetime import datetime
    log_name = "output_{}.log".format(datetime.now().strftime("%m%d_%H%M"))
    log_path = os.path.join(save_dir, log_name)
    with open(log_path, "w") as log_file:
        tee = _Tee(log_file, sys.stdout)
        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            run(cfg)
        finally:
            sys.stdout = old_stdout
    print("Log saved to {}".format(log_path))


if __name__ == "__main__":
    main()
