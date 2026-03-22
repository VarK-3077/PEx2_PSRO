"""Cooperative oracle for Ex²PSRO with JAX SAC+KL training and GPU welfare buffer.

Replaces the step-by-step RL training loop with batch JAX SAC+KL calls.
Welfare buffer uses GPU-accelerated sorting via JAX argsort.
"""

import numpy as np
import time

from open_spiel.python.algorithms.psro_v2 import rl_oracle
from open_spiel.python.algorithms.psro_v2 import utils
from open_spiel.python.algorithms import imitation_deep

from pex2psro.buffers.welfare_buffer import WelfareBuffer
from pex2psro.buffers.trajectory_adapter import openspiel_to_buffer_format
from pex2psro.trainers.sac_kl_jax import train_sac_kl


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
                 **kwargs):
        self._env = env
        self._is_turn_based = env.is_turn_based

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

        # GPU welfare buffer
        self._welfare_buffer = WelfareBuffer(
            top_n=welfare_buffer_size, criterion=welfare_criterion,
            max_buffer_size=max_buffer_size)

        self._most_recent_br_policies = None
        self.pure_best_response_returns = []

        super(RLOracleCooperative, self).__init__(
            env, best_response_class, best_response_kwargs,
            number_training_steps, self_play_proportion, **kwargs)

        self._number_training_steps_if_training = number_training_steps
        self._number_training_steps = number_training_steps

    def __call__(self,
                 game,
                 training_parameters,
                 strategy_sampler=utils.sample_strategy,
                 **oracle_specific_execution_kwargs):
        """Train new policies via JAX SAC+KL (BR) or PyTorch BC (consensus)."""

        is_symmetric = (len(training_parameters) == 1 and
                        len(training_parameters) < self.num_players)
        num_policies_total = len(
            training_parameters[0][0]["total_policies"][0])

        # Paper Algorithm 1:
        #   Iteration 1: unregularized BR (no π_ex yet)
        #   Iterations 2+: train π_ex via BC on buffer, then train π_θ via
        #                  SAC+KL regularized toward π_ex
        # One policy per iteration — no alternating.
        beta = self.get_policy_constraint_weight(num_policies_total)
        if num_policies_total <= 1:
            beta = 0.0  # first iteration: no exploration policy yet

        print("PSRO policy {}: β={:.4f}".format(num_policies_total, beta))

        # Create new policy shells
        new_policies = self.create_consensus_policies(
            training_parameters,
            beta,
            self._most_recent_br_policies,
            num_policies_total)

        # --- Step 1: Train BC exploration policy π_ex on welfare buffer ---
        if num_policies_total > 1 and self._welfare_buffer.size > 0:
            print("\nStep 1: Training BC exploration policy on welfare buffer "
                  "({} trajectories, top-{} for BC)...".format(
                      self._welfare_buffer.size, self._welfare_buffer.top_n))
            start = time.time()
            new_policies = self.tune_consensus_policies(
                new_policies, is_symmetric)
            print("BC training done in {:.1f}s.".format(
                time.time() - start))

        self._most_recent_br_policies = [lst[0] for lst in new_policies]

        # --- Step 2: Train SAC+KL response π_θ regularized toward π_ex ---
        if True:  # always train SAC
            print("\nTraining via JAX SAC+KL ({} steps)...".format(
                int(self._number_training_steps)))
            start = time.time()

            player_list = [0] if is_symmetric else list(range(self.num_players))
            for player in player_list:
                # Build opponent function from meta-strategy
                opponent_fn = self._build_opponent_fn(
                    training_parameters, strategy_sampler, player)

                # Get BC weights for KL regularization
                bc_weights = self._get_exploration_weights(
                    new_policies, player) if beta > 0 else None

                # Call JAX SAC+KL trainer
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
                    self._welfare_buffer.add(
                        result["trajectories"], result["returns"])
                    print("  Added {} SAC trajectories to welfare buffer "
                          "(size={})".format(
                              len(result["trajectories"]),
                              self._welfare_buffer.size))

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
        prev_size = self._welfare_buffer.size
        self._welfare_buffer.add(buf_trajs, buf_returns)
        if buf_trajs:
            print("  Game table → welfare buffer: +{} trajs (buffer: {} → {}, "
                  "top score: {:.2f})".format(
                      len(buf_trajs), prev_size, self._welfare_buffer.size,
                      self._welfare_buffer.welfare_scores[0]
                      if self._welfare_buffer.welfare_scores else 0))

    # =====================================================================
    # Consensus (BC) training
    # =====================================================================

    def tune_consensus_policies(self, consensus_policies, symmetric):
        """Train BC policies on welfare buffer data."""
        data = self._welfare_buffer.get_obs_action_pairs()
        if len(data["obs"]) == 0:
            print("  Welfare buffer empty, skipping BC training.")
            return consensus_policies

        player_list = [0] if symmetric else list(range(self.num_players))
        for player in player_list:
            policy = consensus_policies[player][0]._policy
            policy._replay_buffer.reset()
            policy.add_batch(data["obs"], data["act"])
            print("  Training Player {}'s BC policy on {} transitions".format(
                player, len(data["obs"])))
            policy.learn()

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
    # JAX SAC+KL integration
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
