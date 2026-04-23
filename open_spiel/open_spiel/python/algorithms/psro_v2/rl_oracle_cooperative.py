"""Cooperative oracle for Ex²PSRO with JAX SAC+KL training and GPU welfare buffer.

Replaces the step-by-step RL training loop with batch JAX SAC+KL calls.
Welfare buffer uses GPU-accelerated sorting via JAX argsort.
"""

import numpy as np
import jax
import time

from open_spiel.python.algorithms.psro_v2 import rl_oracle
from open_spiel.python.algorithms.psro_v2 import utils
from open_spiel.python.algorithms import imitation_deep

from pex2psro.buffers.welfare_buffer import WelfareBuffer
from pex2psro.buffers.trajectory_adapter import openspiel_to_buffer_format
from pex2psro.trainers.sac_kl_jax import train_sac_kl
from pex2psro.trainers.sac_kl_rejax import train_sac_kl_rejax


class RLOracleCooperative(rl_oracle.RLOracle):

    def __init__(self,
                 env,
                 best_response_class,
                 best_response_kwargs,
                 consensus_kwargs,
                 number_training_steps=1e4,
                 self_play_proportion=0.0,
                 env_id="naive_mdp",
                 scenario_configs=None,
                 sac_config=None,
                 welfare_buffer_size=1000,
                 max_buffer_size=100000,
                 welfare_criterion="ex2psro",
                 bc_top_n=0,
                 normalize_method="none",
                 welfare_weighted_bc=False,
                 bc_mode="shared",
                 br_frequency=0,
                 **kwargs):
        self._env = env
        self._is_turn_based = env.is_turn_based
        self._br_frequency = br_frequency  # 0=first only, 1=every, N=every Nth

        self._best_response_class = best_response_class
        self._best_response_kwargs = best_response_kwargs
        self._self_play_proportion = self_play_proportion
        self.num_players = env.num_players

        self._consensus_kwargs = consensus_kwargs
        self._consensus_oracle = consensus_kwargs["consensus_oracle"]
        self._imitation_mode = consensus_kwargs["imitation_mode"]
        self._rewards_joint = consensus_kwargs["rewards_joint"]
        self._num_simulations_fit = consensus_kwargs["num_simulations_fit"]
        self._exploration_policy_type = consensus_kwargs["exploration_policy_type"]
        self._fine_tune_bool = consensus_kwargs["fine_tune"]

        # JAX SAC+KL config
        self._env_id = env_id
        self._scenario_configs = scenario_configs or {}
        self._sac_config = sac_config or {}
        self._obs_type = consensus_kwargs.get("obs_type", "observation")

        # BC mode: "shared" | "separate_buffer" | "role_conditioned"
        is_symmetric = consensus_kwargs.get("symmetric", True)
        self._bc_mode = bc_mode if not is_symmetric else "shared"
        num_players = consensus_kwargs.get("num_players", 2)

        if self._bc_mode != "separate_buffer":
            # Single shared buffer (symmetric default + our asymmetric approach)
            self._welfare_buffer = WelfareBuffer(
                top_n=welfare_buffer_size, criterion=welfare_criterion,
                max_buffer_size=max_buffer_size,
                normalize_method=normalize_method,
                num_players=num_players,
                welfare_weighted=welfare_weighted_bc)
            self._per_player_buffers = None
        else:
            # Author's baseline: separate buffer per player
            self._welfare_buffer = None
            self._per_player_buffers = [
                WelfareBuffer(
                    top_n=welfare_buffer_size,
                    criterion=welfare_criterion,
                    max_buffer_size=max_buffer_size // num_players)
                for _ in range(num_players)]

        # bc_top_n: how many top trajectories to use for BC training
        self._bc_top_n = bc_top_n if bc_top_n > 0 else welfare_buffer_size

        self._most_recent_br_policies = None
        self.pure_best_response_returns = []

        super(RLOracleCooperative, self).__init__(
            env, best_response_class, best_response_kwargs,
            number_training_steps, self_play_proportion, **kwargs)

        self._number_training_steps_if_training = number_training_steps
        self._number_training_steps = number_training_steps

    def seed_welfare_buffer(self, trajectories, returns):
        """Seed the welfare buffer with demonstration trajectories."""
        buf = self._welfare_buffer or (self._per_player_buffers[0]
                                        if self._per_player_buffers else None)
        if buf is not None:
            buf.add(trajectories, returns)
            top_norm = buf.welfare_scores[0] if buf.welfare_scores else 0
            top_raw = buf.top_raw_welfare()
            print("  Seeded welfare buffer with {} trajectories "
                  "(top score: {:.2f}, raw welfare: {:.2f})".format(
                      len(trajectories), top_norm, top_raw))

    def __call__(self,
                 game,
                 training_parameters,
                 strategy_sampler=utils.sample_strategy,
                 **oracle_specific_execution_kwargs):
        """Train new policies via JAX SAC+KL (BR) or PyTorch BC (consensus).

        Alternates between two policy types (matching the paper's scheme):
          - Odd iterations (1, 3, 5, ...): Pure best response (β=0)
          - Even iterations (2, 4, 6, ...): Consensus BC + SAC+KL (β>0)
        This creates diversity: BR policies exploit, consensus policies explore.
        Cross-play between types discovers high-welfare equilibria.
        """

        is_symmetric = (len(training_parameters) == 1 and
                        len(training_parameters) < self.num_players)
        num_policies_total = len(
            training_parameters[0][0]["total_policies"][0])

        # Determine iteration type using br_frequency:
        #  -2 = BR first, then alternate SAC+KL / pure BC
        #  -1 = BR first only, rest SAC+KL consensus (paper's algorithm)
        #   0 = BR first only, rest pure BC frozen (shortcut)
        #   1 = BR every iteration (vanilla PSRO)
        #   N = BR every Nth iteration, rest SAC+KL consensus
        beta = self.get_policy_constraint_weight(num_policies_total)
        if num_policies_total <= 1:
            train_best_response = True
            beta = 0.0  # first iteration: always pure BR
        elif self._br_frequency == -2:
            # Alternate SAC+KL and pure BC: even=SAC+KL, odd=pure BC
            if num_policies_total % 2 == 0:
                train_best_response = False  # SAC+KL consensus
                self._current_skip_sac = False
            else:
                train_best_response = False  # pure BC
                self._current_skip_sac = True
        elif self._br_frequency < 0:
            train_best_response = False  # -1 → first only, rest SAC+KL
        elif self._br_frequency == 0:
            train_best_response = False  # 0 → first only, rest pure BC
        elif self._br_frequency == 1:
            train_best_response = True   # every iteration is BR
            beta = 0.0
        elif num_policies_total % self._br_frequency == 1:
            train_best_response = True   # every Nth is BR
            beta = 0.0
        else:
            train_best_response = False  # SAC+KL consensus

        print("PSRO policy {}: β={:.4f} ({})".format(
            num_policies_total, beta,
            "BR" if train_best_response else "Consensus+KL"))

        # Create new policy shells
        new_policies = self.create_consensus_policies(
            training_parameters,
            beta,
            self._most_recent_br_policies,
            num_policies_total)

        # --- Step 1: Train BC exploration policy π_ex on welfare buffer ---
        # Only for consensus iterations (even) when buffer has data
        buf_size = self._get_buffer_size()
        if not train_best_response and buf_size > 0:
            print("\nStep 1: Training BC exploration policy on welfare buffer "
                  "({} trajectories, top-{} for BC)...".format(
                      buf_size, self._bc_top_n))
            start = time.time()
            new_policies = self.tune_consensus_policies(
                new_policies, is_symmetric)
            print("BC training done in {:.1f}s.".format(
                time.time() - start))

        self._most_recent_br_policies = [lst[0] for lst in new_policies]

        # --- Step 2: RL training (or freeze pure BC for consensus) ---
        # br_frequency <= 0: pure BC consensus (skip SAC, freeze BC directly)
        # br_frequency >= 2: full SAC+KL on consensus (actor initialized from BC)
        skip_sac = (self._br_frequency == 0 or
                    (self._br_frequency == -2 and
                     getattr(self, '_current_skip_sac', False)))
        if not train_best_response and skip_sac:
            print("\nConsensus iteration: freezing BC policy (no RL fine-tuning).")
            rl_oracle.freeze_all(new_policies)
            for k, policy_list in enumerate(new_policies):
                for pol in policy_list:
                    if hasattr(pol, '_policy'):
                        pol._policy.states_seen_in_evaluation = []
            self.pure_best_response_returns = [None] * self.num_players
            return new_policies

        jax_env = self._get_jax_env()
        use_vectorized = jax_env is not None

        print("\nTraining via {} SAC (pure BR) ({} steps)...".format(
            "vectorized" if use_vectorized else "sequential",
            int(self._sac_config.get("total_steps",
                                     self._number_training_steps))))
        start = time.time()

        player_list = [0] if is_symmetric else list(range(self.num_players))
        for player in player_list:
            # Get BC weights for KL regularization
            bc_weights = self._get_exploration_weights(
                new_policies, player) if beta > 0 else None

            if use_vectorized:
                # Vectorized path: fully JIT'd via rejax
                import jax.numpy as jnp
                from rejax.networks import DiscretePolicy
                from pex2psro.envs.sa_wrapper import (
                    SingleAgentWrapper, SimultaneousSAWrapper,
                    SAWrapperParams, make_random_opponent_params)

                hidden_sizes = tuple(self._sac_config.get(
                    "hidden_sizes", [50, 50]))
                num_actions = self._best_response_kwargs["num_actions"]
                game_obs_dim = jax_env.observation_space().shape[0]
                # Full obs includes [legal_mask, game_obs]
                full_obs_dim = num_actions + game_obs_dim

                opponent_net = DiscretePolicy(
                    action_dim=num_actions,
                    hidden_layer_sizes=hidden_sizes,
                    activation=jax.nn.elu)

                # Stack opponent params from all frozen policies
                opp_stack, meta = self._stack_opponent_params(
                    training_parameters, strategy_sampler, player,
                    opponent_net, full_obs_dim)

                # Build single-agent wrapper with opponent embedded
                role_oh = None
                if self._bc_mode == "role_conditioned" and not is_symmetric:
                    role_oh = jnp.zeros(self.num_players, dtype=jnp.float32)
                    role_oh = role_oh.at[player].set(1.0)
                # Simultaneous multi-step envs (e.g. Harvest) need a wrapper
                # that samples the opponent action every step and applies
                # joint actions, rather than auto-playing between turns.
                wrapper_cls = (SimultaneousSAWrapper if getattr(
                    jax_env, 'is_simultaneous_multistep', False)
                    else SingleAgentWrapper)
                sa_env = wrapper_cls(
                    jax_env, opponent_net, game_obs_dim, num_actions,
                    role_onehot=role_oh)
                game_params = jax_env.default_params
                max_steps = game_params.max_game_length * 2 if hasattr(
                    game_params, 'max_game_length') else 100
                opp_eps = self._sac_config.get("opponent_epsilon", 0.0)
                gro_alpha = self._sac_config.get("gro_alpha", 1.0)
                sa_params = SAWrapperParams(
                    game_params=game_params,
                    training_player=jnp.int32(player),
                    opponent_params_stack=opp_stack,
                    meta_probs=jnp.array(meta),
                    max_steps_in_episode=max_steps,
                    opponent_epsilon=opp_eps,
                    gro_alpha=gro_alpha)

                result = train_sac_kl_rejax(
                    sa_env=sa_env,
                    sa_params=sa_params,
                    exploration_weights=bc_weights,
                    beta=beta,
                    config=self._sac_config,
                    seed=self._sac_config.get("seed", 42),
                )
            else:
                # Sequential path: Python env stepping
                opponent_fn = self._build_opponent_fn(
                    training_parameters, strategy_sampler, player)

                result = train_sac_kl(
                    env_id=self._env_id,
                    scenario_configs=self._scenario_configs,
                    num_players=self.num_players,
                    training_player=player,
                    opponent_policy_fn=opponent_fn,
                    exploration_weights=bc_weights,
                    beta=beta,
                    config=self._sac_config,
                    obs_type=self._obs_type,
                )

            # Load trained weights into the policy shell
            policy_wrapper = new_policies[player][0]
            self._load_weights_into_policy(policy_wrapper, result["weights"])

            # Feed trajectories to welfare buffer
            if result["trajectories"]:
                if self._per_player_buffers:
                    self._per_player_buffers[player].add(
                        result["trajectories"], result["returns"])
                else:
                    self._welfare_buffer.add(
                        result["trajectories"], result["returns"])
                print("  Added {} SAC trajectories to welfare buffer "
                      "(size={})".format(
                          len(result["trajectories"]),
                          self._get_buffer_size()))

        print("SAC training took {:.1f}s.".format(time.time() - start))

        # Freeze policies
        rl_oracle.freeze_all(new_policies)
        for k, policy_list in enumerate(new_policies):
            for pol in policy_list:
                if hasattr(pol, '_policy'):
                    pol._policy.states_seen_in_evaluation = []

        # Pure BR return estimates
        self.pure_best_response_returns = [None] * self.num_players

        return new_policies

    # =====================================================================
    # Welfare buffer management
    # =====================================================================

    def _get_active_buffer(self, player=None):
        """Return the appropriate buffer for a player (or shared buffer)."""
        if self._per_player_buffers and player is not None:
            return self._per_player_buffers[player]
        return self._welfare_buffer

    def _get_buffer_size(self):
        """Total trajectory count across all buffers."""
        if self._per_player_buffers:
            return sum(b.size for b in self._per_player_buffers)
        return self._welfare_buffer.size if self._welfare_buffer else 0

    def update_trajectories(self, training_parameters, trajectories, actions,
                            returns):
        """Add simulation trajectories to welfare buffer (called by PSROSolver)."""
        is_symmetric = (isinstance(training_parameters, list) and
                        len(training_parameters) == 1 and
                        len(training_parameters) < self.num_players)
        num_actions = self._best_response_kwargs.get("num_actions", None)
        buf_trajs, buf_returns = openspiel_to_buffer_format(
            trajectories, actions, returns, self.num_players, is_symmetric,
            num_actions=num_actions)

        prev_size = self._get_buffer_size()

        if self._per_player_buffers:
            # Separate buffers: route each trajectory to the acting player's buffer
            for traj, ret in zip(buf_trajs, buf_returns):
                pids = traj.get("player_ids")
                if pids is not None and len(pids) > 0:
                    # Route to the most frequent player (filter out negative IDs from chance nodes)
                    valid = pids[pids >= 0]
                    player = int(np.bincount(valid).argmax()) if len(valid) > 0 else 0
                else:
                    player = 0
                self._per_player_buffers[player].add([traj], [ret])
        else:
            self._welfare_buffer.add(buf_trajs, buf_returns)

        if buf_trajs:
            new_size = self._get_buffer_size()
            buf = self._get_active_buffer(0)
            top_norm = buf.welfare_scores[0] if buf.welfare_scores else 0
            top_raw = buf.top_raw_welfare()
            print("  Game table → welfare buffer: +{} trajs (buffer: {} → {}, "
                  "top score: {:.2f}, raw welfare: {:.2f})".format(
                      len(buf_trajs), prev_size, new_size, top_norm, top_raw))

    # =====================================================================
    # Consensus (BC) training
    # =====================================================================

    def tune_consensus_policies(self, consensus_policies, symmetric):
        """Train BC policies on welfare buffer data (top bc_top_n trajectories)."""
        if self._bc_mode == "role_conditioned" and not symmetric:
            return self._tune_role_conditioned_bc(consensus_policies)

        player_list = [0] if symmetric else list(range(self.num_players))
        for player in player_list:
            if self._per_player_buffers:
                data = self._per_player_buffers[player].get_obs_action_pairs(
                    n=self._bc_top_n)
            else:
                pid = None if symmetric else player
                data = self._welfare_buffer.get_obs_action_pairs(
                    n=self._bc_top_n, player_id=pid)

            if len(data["obs"]) == 0:
                print("  No data for player {}, skipping BC.".format(player))
                continue

            policy = consensus_policies[player][0]._policy
            policy._replay_buffer.reset()
            policy.add_batch(data["obs"], data["act"],
                             weights=data.get("weights"))
            print("  Training Player {}'s BC policy on {} transitions".format(
                player, len(data["obs"])))
            policy.learn()

        return consensus_policies

    def _tune_role_conditioned_bc(self, consensus_policies):
        """Train single role-conditioned BC on all players' data."""
        shared_bc = consensus_policies[0][0]._policy
        shared_bc._replay_buffer.reset()
        total_transitions = 0
        # game_obs_dim = state_rep_size from consensus kwargs (without role prefix)
        game_obs_dim = self._consensus_kwargs["state_representation_size"]

        for player in range(self.num_players):
            data = self._welfare_buffer.get_obs_action_pairs(
                n=self._bc_top_n, player_id=player)
            if len(data["obs"]) == 0:
                continue
            # Strip to raw game obs (last game_obs_dim dims, removing any mask/role prefix)
            obs_raw = data["obs"][:, -game_obs_dim:]
            # Prepend one-hot role encoding
            n_trans = len(obs_raw)
            role_prefix = np.zeros((n_trans, self.num_players), dtype=np.float32)
            role_prefix[:, player] = 1.0
            obs_with_role = np.concatenate([role_prefix, obs_raw], axis=1)
            shared_bc.add_batch(obs_with_role, data["act"],
                                weights=data.get("weights"))
            total_transitions += n_trans
            print("  Player {} contributed {} transitions".format(
                player, n_trans))

        if total_transitions > 0:
            print("  Training role-conditioned BC on {} total transitions".format(
                total_transitions))
            shared_bc.learn()
        else:
            print("  No data for role-conditioned BC, skipping.")

        return consensus_policies

    # =====================================================================
    # Policy creation
    # =====================================================================

    def create_consensus_policies(self, training_parameters, fine_tune_constraint,
                                  recent_br_policies, iteration_num):
        """Create new policy shells for training."""
        consensus_training_parameters = [
            [{"policy": None}] for _ in range(len(training_parameters))]
        consensus_policies = self.generate_new_policies(
            consensus_training_parameters)

        is_role_conditioned = (self._bc_mode == "role_conditioned" and
                               len(consensus_policies) > 1)
        shared_bc = None

        for i in range(len(consensus_policies)):
            curr = consensus_policies[i][0]
            new_arguments = {
                "num_actions": self._best_response_kwargs["num_actions"],
                "state_representation_size":
                    self._consensus_kwargs["state_representation_size"],
                "num_players": self._consensus_kwargs["num_players"],
                "turn_based": self._is_turn_based,
                "prev_policy": None,
                "policy_constraint": fine_tune_constraint,
                "exploration_policy_type": self._exploration_policy_type,
            }
            kwargs = self._consensus_kwargs

            if is_role_conditioned:
                if shared_bc is None:
                    # Create one BC with role-conditioned input
                    new_arguments["state_representation_size"] += self.num_players
                    shared_bc = imitation_deep.Imitation(
                        **{"player_id": 0, "consensus_kwargs": kwargs},
                        **new_arguments)
                    shared_bc._role_conditioned = True
                    shared_bc._rc_num_players = self.num_players
                curr._policy = shared_bc
            else:
                curr._policy = imitation_deep.Imitation(
                    **{"player_id": i, "consensus_kwargs": kwargs},
                    **new_arguments)

        return consensus_policies

    # =====================================================================
    # Helpers
    # =====================================================================

    def get_criteria_function(self):
        if self._exploration_policy_type in ["Ex2PSRO", "PreviousBR", "Uniform"]:
            return lambda rank_list: min(rank_list)
        elif self._exploration_policy_type == "MinWelfare":
            return lambda rank_list: -sum(rank_list)
        elif self._exploration_policy_type == "MaxWelfare":
            return lambda rank_list: sum(rank_list)
        else:
            raise NotImplementedError(
                "Invalid exploration policy type: {}".format(
                    self._exploration_policy_type))

    def get_policy_constraint_weight(self, iteration_num):
        """β annealing: β_init * max(1 - (i-1)/S_β, 0)."""
        return self._consensus_kwargs["policy_constraint"] * max(
            (1 - (float(iteration_num) - 1) /
             self._consensus_kwargs["policy_constraint_steps"]), 0)

    def get_training_returns(self):
        return [np.array([]) for _ in range(self.num_players)]

    def get_training_regret_returns(self):
        return [np.array([]) for _ in range(self.num_players)]

    def get_pure_br_returns(self):
        return self.pure_best_response_returns

    def get_num_simulations_to_take(self, is_symmetric, upper_bound=np.inf):
        n = self._num_simulations_fit
        if is_symmetric and not self._consensus_kwargs["joint_action"]:
            n = n // self.num_players
        return min(n, upper_bound)

    # =====================================================================
    # JAX-native env detection and vectorized training support
    # =====================================================================

    # Registry of games with JAX-native envs
    _JAX_NATIVE_GAMES = {}

    @classmethod
    def register_jax_env(cls, game_name, env_class):
        """Register a JAX-native env class for a game."""
        cls._JAX_NATIVE_GAMES[game_name] = env_class

    def _get_jax_env(self):
        """Return JAX-native env for current game, or None."""
        env_class = self._JAX_NATIVE_GAMES.get(self._env_id)
        if env_class is not None:
            return env_class()
        return None

    def _stack_opponent_params(self, training_parameters, strategy_sampler,
                               player, opponent_net, obs_dim):
        """Stack all frozen policy params into a single pytree for JAX vmap.

        Returns (stacked_params, meta_probs) where stacked_params has each
        leaf shaped (num_policies, ...).
        """
        import jax
        import jax.numpy as jnp
        from pex2psro.envs.sa_wrapper import make_random_opponent_params

        total_policies = training_parameters[0][0]["total_policies"]
        probs = training_parameters[0][0]["probabilities_of_playing_policies"]

        if total_policies is None or len(total_policies) == 0:
            # No policies yet — use random opponent
            return make_random_opponent_params(
                opponent_net, obs_dim, num_policies=1, seed=0)

        # Extract params from each frozen policy's BC network
        opponent_player = 1 - player
        num_pols = len(total_policies[opponent_player]) if (
            opponent_player < len(total_policies)) else len(total_policies[0])

        param_list = []
        rng = jax.random.PRNGKey(0)
        dummy = jnp.zeros((1, obs_dim))

        for i in range(num_pols):
            pol_idx = min(opponent_player, len(total_policies) - 1)
            pol = total_policies[pol_idx][i]

            # Try to extract network weights
            weights = None
            if hasattr(pol, '_policy') and hasattr(pol._policy, 'get_weights'):
                weights = pol._policy.get_weights()
            elif hasattr(pol, 'get_weights'):
                weights = pol.get_weights()

            if weights is not None:
                from pex2psro.trainers.sac_kl_jax import pytorch_to_jax
                jax_params = pytorch_to_jax(weights)
                # Pad first layer if BC weights have smaller input dim
                first_kernel = jax_params["params"]["features"]["Dense_0"]["kernel"]
                if first_kernel.shape[0] < obs_dim:
                    pad = obs_dim - first_kernel.shape[0]
                    padded = jnp.concatenate(
                        [jnp.zeros((pad, first_kernel.shape[1])), first_kernel],
                        axis=0)
                    jax_params["params"]["features"]["Dense_0"]["kernel"] = padded
                param_list.append(jax_params)
            else:
                # Random init fallback
                rng, k = jax.random.split(rng)
                param_list.append(opponent_net.init(k, dummy, k))

        # Stack params: each leaf becomes (num_pols, ...)
        stacked = jax.tree.map(
            lambda *args: jnp.stack(args, axis=0), *param_list)

        # Meta-strategy probabilities
        if hasattr(probs, '__len__') and len(probs) > 0:
            if isinstance(probs, (list, tuple)):
                p = np.array(probs[opponent_player]
                             if opponent_player < len(probs) else probs[0])
            else:
                p = np.array(probs).flatten()
            # Pad/truncate to match num_pols
            if len(p) < num_pols:
                p = np.concatenate([p, np.zeros(num_pols - len(p))])
            p = p[:num_pols]
            p = p / (p.sum() + 1e-8)
            meta = jnp.array(p)
        else:
            meta = jnp.ones(num_pols) / num_pols

        return stacked, meta

    # =====================================================================
    # Sequential SAC+KL integration (Python env fallback)
    # =====================================================================

    def _build_opponent_fn(self, training_parameters, strategy_sampler, player):
        """Create callable flat_obs -> action for opponents during SAC training."""
        total_policies = training_parameters[0][0]["total_policies"]
        probs = training_parameters[0][0]["probabilities_of_playing_policies"]

        if total_policies is None or len(total_policies) == 0:
            num_actions = self._best_response_kwargs["num_actions"]
            def _random_legal(obs):
                mask = obs[:num_actions]
                legal = np.where(mask > 0)[0]
                return int(np.random.choice(legal)) if len(legal) > 0 else 0
            return _random_legal

        num_actions = self._best_response_kwargs["num_actions"]

        def opponent_fn(flat_obs):
            """Select opponent policy via meta-strategy, return action."""
            sampled = strategy_sampler(total_policies, probs)

            # Pick opponent player's policy (2-player assumption)
            opponent_player = 1 - player
            if opponent_player < len(sampled):
                opponent_policy = sampled[opponent_player]
            else:
                opponent_policy = sampled[0]

            # Extract info_state and legal actions from flat_obs
            info_state = flat_obs[num_actions:]
            mask = flat_obs[:num_actions]
            legal_actions = list(np.where(mask > 0)[0])

            if not legal_actions:
                return np.random.randint(num_actions)

            # Call policy's step method with a synthetic TimeStep
            if hasattr(opponent_policy, 'step'):
                from open_spiel.python.rl_environment import TimeStep, StepType
                obs = {
                    "info_state": [info_state] * self.num_players,
                    "legal_actions": [legal_actions] * self.num_players,
                    "current_player": opponent_player,
                }
                ts = TimeStep(
                    observations=obs,
                    rewards=[0.0] * self.num_players,
                    discounts=[1.0] * self.num_players,
                    step_type=StepType.MID,
                )
                output = opponent_policy.step(ts, is_evaluation=True)
                if output.action is not None:
                    return int(output.action)

            return int(np.random.choice(legal_actions))

        return opponent_fn

    def _get_exploration_weights(self, new_policies, player):
        """Extract BC network weights as PyTorch state_dict for KL term."""
        try:
            policy_wrapper = new_policies[player][0]
            if hasattr(policy_wrapper, '_policy'):
                bc_policy = policy_wrapper._policy
                if hasattr(bc_policy, 'get_weights'):
                    return bc_policy.get_weights()
        except (IndexError, AttributeError):
            pass
        return None

    def _load_weights_into_policy(self, policy_wrapper, weights):
        """Load JAX-trained weights (as PyTorch state_dict) into policy shell.

        JAX returns weights with keys like 'net.0.weight'. The BC network
        input is info_state only (9 dims), but SAC trains with obs_dim (11).
        We strip the first layer's extra rows (action mask dims) before loading.
        Also handles torch.compile's '_orig_mod.' prefix.
        """
        if not hasattr(policy_wrapper, '_policy'):
            return
        bc_policy = policy_wrapper._policy
        if not hasattr(bc_policy, 'net'):
            return

        import torch

        # Get the target state dict to understand expected shapes
        target_net = bc_policy.net
        # Unwrap torch.compile if present
        raw_net = target_net._orig_mod if hasattr(target_net, '_orig_mod') else target_net
        target_sd = raw_net.state_dict()

        # Adapt weights: strip action mask rows from first layer if needed
        adapted = {}
        for key, val in weights.items():
            if key in target_sd:
                target_shape = target_sd[key].shape
                if val.shape != target_shape and len(val.shape) == 2:
                    # First layer weight: JAX trained with obs_dim, BC expects info_state_dim
                    # PyTorch Linear weight shape is (out_features, in_features)
                    # Strip the extra input columns (action mask dims)
                    extra_cols = val.shape[1] - target_shape[1]
                    if extra_cols > 0:
                        val = val[:, extra_cols:]  # strip leading mask columns
                adapted[key] = val
            else:
                adapted[key] = val

        try:
            raw_net.load_state_dict(adapted)
            print("  Loaded JAX-trained weights into policy.")
        except Exception as e:
            print("  Warning: failed to load weights: {}".format(e))

    def _rollout(self, game, agents, **oracle_specific_execution_kwargs):
        """Rollout for game table simulation (not for training)."""
        return self.sample_episode(None, agents, is_evaluation=False)

    def sample_episode(self, unused_time_step, agents, is_evaluation=False):
        """Run one episode using given agents. Used for game table simulation."""
        time_step = self._env.reset()
        cumulative_rewards = 0.0
        episode_trajectory = [time_step]
        episode_actions = []

        while not time_step.last():
            if not self._is_turn_based:
                action_list = []
                for i, agent in enumerate(agents):
                    agent.update_player_id(i)
                    output = agent.step(time_step, is_evaluation=is_evaluation)
                    action_list.append(output.action)
                episode_actions.append(action_list)
                time_step = self._env.step(action_list)
                episode_trajectory.append(time_step)
                cumulative_rewards += np.array(time_step.rewards)
            else:
                player_id = time_step.observations["current_player"]
                agent_output = agents[player_id].step(
                    time_step, is_evaluation=is_evaluation)
                action_list = [agent_output.action]
                time_step = self._env.step(action_list)
                cumulative_rewards += np.array(time_step.rewards)
                episode_trajectory.append(time_step)
                episode_actions.append(action_list)

        if not is_evaluation:
            for i, agent in enumerate(agents):
                agent.update_player_id(i)
                agent.step(time_step)

        return episode_trajectory, episode_actions, cumulative_rewards
