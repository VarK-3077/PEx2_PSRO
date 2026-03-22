# Copyright 2019 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Modular implementations of the PSRO meta algorithm.

Allows the use of Restricted Nash Response, Nash Response, Uniform Response,
and other modular matchmaking selection components users can add.

This version works for N player, general sum games.

One iteration of the algorithm consists of:

1) Computing the selection probability vector (or meta-strategy) for current
strategies of each player, given their payoff.
2) [optional] Generating a mask over joint policies that restricts which policy
to train against, ie. rectify the set of policies trained against. (This
operation is designated by "rectify" in the code)
3) From every strategy used, generating a new best response strategy against the
meta-strategy-weighted, potentially rectified, mixture of strategies using an
oracle.
4) Updating meta game matrix with new game results.

"""

import itertools

import numpy as np

from open_spiel.python import policy
from open_spiel.python.algorithms.psro_v2 import abstract_meta_trainer
from open_spiel.python.algorithms.psro_v2 import strategy_selectors
from open_spiel.python.algorithms.psro_v2 import utils


TRAIN_TARGET_SELECTORS = {
    "": None,
    "rectified": strategy_selectors.rectified_selector,
}


class PSROSolver(abstract_meta_trainer.AbstractMetaTrainer):
  """A general implementation PSRO.

  PSRO is the algorithm described in (Lanctot et Al., 2017,
  https://arxiv.org/pdf/1711.00832.pdf ).

  Subsequent work regarding PSRO's matchmaking and training has been performed
  by David Balduzzi, who introduced Restricted Nash Response (RNR), Nash
  Response (NR) and Uniform Response (UR).
  RNR is Algorithm 4 in (Balduzzi, 2019, "Open-ended Learning in Symmetric
  Zero-sum Games"). NR, Nash response, is algorithm 3.
  Balduzzi et Al., 2019, https://arxiv.org/pdf/1901.08106.pdf

  This implementation allows one to modularly choose different meta strategy
  computation methods, or other user-written ones.
  """

  def __init__(self,
               game,
               oracle,
               sims_per_entry,
               use_observation,
               initial_policies=None,
               rectifier="",
               training_strategy_selector=None,
               meta_strategy_method="alpharank",
               sample_from_marginals=False,
               number_policies_selected=1,
               n_noisy_copies=0,
               alpha_noise=0.0,
               beta_noise=0.0,
               regret_lambda=1,
               explore_mss=.5,
               consensus_imitation=True,
               num_workers=0,
               **kwargs):
    """Initialize the PSRO solver.

    Arguments:
      game: The open_spiel game object.
      oracle: Callable that takes as input: - game - policy - policies played -
        array representing the probability of playing policy i - other kwargs
        and returns a new best response.
      sims_per_entry: Number of simulations to run to estimate each element of
        the game outcome matrix.
      initial_policies: A list of initial policies for each player, from which
        the optimization process will start.
      rectifier: A string indicating the rectifying method. Can be :
              - "" or None: Train against potentially all strategies.
              - "rectified": Train only against strategies beaten by current
                strategy.
      training_strategy_selector: Callable taking (PSROSolver,
        'number_policies_selected') and returning a list of list of selected
        strategies to train from - this usually means copying weights and
        rectifying with respect to the selected strategy's performance (One list
        entry per player), or string selecting pre-implemented methods.
        String value can be:
              - "top_k_probabilites": selects the first
              'number_policies_selected' policies with highest selection
              probabilities.
              - "probabilistic": randomly selects 'number_policies_selected'
                with probabilities determined by the meta strategies.
              - "exhaustive": selects every policy of every player.
              - "rectified": only selects strategies that have nonzero chance of
                being selected.
              - "uniform": randomly selects 'number_policies_selected'
                policies with uniform probabilities.
      meta_strategy_method: String or callable taking a GenPSROSolver object and
        returning two lists ; one list of meta strategies (One list entry per
        player), and one list of joint strategies.
        String value can be:
              - alpharank: AlphaRank distribution on policies.
              - "uniform": Uniform distribution on policies.
              - "nash": Taking nash distribution. Only works for 2 player, 0-sum
                games.
              - "prd": Projected Replicator Dynamics, as described in Lanctot et
                Al.
      sample_from_marginals: A boolean, specifying whether to sample from
        marginal (True) or joint (False) meta-strategy distributions.
      number_policies_selected: Number of policies to return for each player.

      n_noisy_copies: Number of noisy copies of each agent after training. 0 to
        ignore this.
      alpha_noise: lower bound on alpha noise value (Mixture amplitude.)
      beta_noise: lower bound on beta noise value (Softmax temperature.)
      **kwargs: kwargs for meta strategy computation and training strategy
        selection.
    """
    self._use_observation = use_observation
    self._sims_per_entry = sims_per_entry
    print("Using {} sims per entry.".format(sims_per_entry))

    self._rectifier = TRAIN_TARGET_SELECTORS.get(
        rectifier, None)
    self._rectify_training = self._rectifier
    print("Rectifier : {}".format(rectifier))

    self._meta_strategy_probabilities = np.array([])
    self._non_marginalized_probabilities = np.array([])

    print("Perturbating oracle outputs : {}".format(n_noisy_copies > 0))
    self._n_noisy_copies = n_noisy_copies
    self._alpha_noise = alpha_noise
    self._beta_noise = beta_noise

    self.regret_lambda = regret_lambda
    self.mss_explore = explore_mss
    self.consensus_imitation = consensus_imitation

    self._policies = []  # A list of size `num_players` of lists containing the
    # strategies of each player.
    self._new_policies = []

    # Alpharank is a special case here, as it's not supported by the abstract
    # meta trainer api, so has to be passed as a function instead of a string.
    if not meta_strategy_method or meta_strategy_method == "alpharank":
      meta_strategy_method = utils.alpharank_strategy

    print("Sampling from marginals : {}".format(sample_from_marginals))
    self.sample_from_marginals = sample_from_marginals

    # C++ sim_module for parallel game table simulation
    self._num_workers = num_workers
    self._sim_module = None
    self._game_name = None
    self._game_params = None
    if num_workers > 0:
      try:
        import importlib
        import sys
        import os
        sim_path = os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '..', '..',
            'pex2psro', 'simulation')
        if sim_path not in sys.path:
          sys.path.insert(0, os.path.abspath(sim_path))
        import sim_module
        self._sim_module = sim_module
        print("Using C++ sim_module for parallel game table updates.")
      except ImportError as e:
        print("Warning: sim_module not found ({}), falling back to "
              "sequential simulation.".format(e))

    super(PSROSolver, self).__init__(
        game,
        oracle,
        initial_policies,
        meta_strategy_method,
        training_strategy_selector,
        number_policies_selected=number_policies_selected,
        **kwargs)

  def _initialize_policy(self, initial_policies):
    if self.symmetric_game:
      self._policies = [[]]
      # Notice that the following line returns N references to the same policy
      # This might not be correct for certain applications.
      # E.g., a DQN BR oracle with player_id information
      self._new_policies = [
          (
              [initial_policies[0]]
              if initial_policies
              else [policy.UniformRandomPolicy(self._game)]
          )
      ]
    else:
      self._policies = [[] for _ in range(self._num_players)]
      self._new_policies = [
          (
              [initial_policies[k]]
              if initial_policies
              else [policy.UniformRandomPolicy(self._game)]
          )
          for k in range(self._num_players)
      ]

  def _initialize_game_state(self):
    effective_payoff_size = self._game_num_players
    self._meta_games = [
        np.array(utils.empty_list_generator(effective_payoff_size))
        for _ in range(effective_payoff_size)
    ]
    self.update_empirical_gamestate(seed=None)

  def get_joint_policy_ids(self):
    """Returns a list of integers enumerating all joint meta strategies."""
    return utils.get_strategy_profile_ids(self._meta_games)

  def get_joint_policies_from_id_list(self, selected_policy_ids):
    """Returns a list of joint policies from a list of integer IDs.

    Args:
      selected_policy_ids: A list of integer IDs corresponding to the
        meta-strategies, with duplicate entries allowed.

    Returns:
      selected_joint_policies: A list, with each element being a joint policy
        instance (i.e., a list of policies, one per player).
    """
    policies = self.get_policies()

    selected_joint_policies = utils.get_joint_policies_from_id_list(
        self._meta_games, policies, selected_policy_ids)
    return selected_joint_policies

  def update_meta_strategies(self):
    """Recomputes the current meta strategy of each player.

    Given new payoff tables, we call self._meta_strategy_method to update the
    meta-probabilities.
    """
    if self.symmetric_game:
      # Notice that the following line returns N references to the same policy
      # This might not be correct for certain applications.
      # E.g., a DQN BR oracle with player_id information
      self._policies = self._policies * self._game_num_players
    
    if self.consensus_imitation:
      index_explore = [i for i in range(len(self._policies[0])) if i != 0 and i % 2 == 0]
    else:
      index_explore = []

    if self._meta_strategy_method.__name__ == "prd_collab_strategy":
        proportion_explore = len(index_explore) / float(len(self._policies[0]))
        if proportion_explore < self.mss_explore and self.consensus_imitation: 
          init_strategies = [] 
          action_space_shapes = len(self._policies[0])
          for k in range(len(self._policies)):
            strategy = np.zeros(action_space_shapes)
            strategy = strategy + (1e-3)
            strategy[-1] = 1 - (action_space_shapes - 1) * (1e-3)
            init_strategies.append(strategy)
        else:
          init_strategies = None 
        self._meta_strategy_probabilities = (self._meta_strategy_method(solver=self, regret_lambda=self.regret_lambda, init_strategies=init_strategies, 
                                                                        explore_min=self.mss_explore, index_explore=index_explore, symmetric=self.symmetric_game, 
                                                                        return_joint=False))
    elif self._meta_strategy_method.__name__ == "mgce_strategy":
      self._meta_strategy_probabilities, self._non_marginalized_probabilities = (
        self._meta_strategy_method(solver=self, return_joint=True))
    else:
        self._meta_strategy_probabilities = (self._meta_strategy_method(solver=self, return_joint=False))

    if self.symmetric_game:
      self._policies = [self._policies[0]]
      self._meta_strategy_probabilities = [self._meta_strategy_probabilities[0]]
    
  def get_joint_meta_probabilities(self):
    return self._non_marginalized_probabilities

  def update_regret_threshold(self, final_regret, iterations_left):
    if iterations_left > 0:
      delta = self.regret_lambda - final_regret 
      delta_now = delta / iterations_left 

      self.regret_lambda -= delta_now
    else:
      self.regret_lambda = 1e-3
    print("NEW LAMBDA", self.regret_lambda)
  
  def update_explore_threshold(self, final_explore, iterations_left):
    if iterations_left > 0:
      delta = self.mss_explore - final_explore 
      delta_now = delta / iterations_left 

      self.mss_explore -= delta_now 
      print("New explore mss minimum: ", self.mss_explore)

  def get_policies_and_strategies(self):
    """Returns current policy sampler, policies and meta-strategies of the game.

    If strategies are rectified, we automatically switch to returning joint
    strategies.

    Returns:
      sample_strategy: A strategy sampling function
      total_policies: A list of list of policies, one list per player.
      probabilities_of_playing_policies: the meta strategies, either joint or
        marginalized.
    """
    sample_strategy = utils.sample_strategy_marginal
    probabilities_of_playing_policies = self.get_meta_strategies()
    if self._rectify_training or not self.sample_from_marginals:
      sample_strategy = utils.sample_strategy_joint
      probabilities_of_playing_policies = self._non_marginalized_probabilities

    total_policies = self.get_policies()
    return sample_strategy, total_policies, probabilities_of_playing_policies

  def _restrict_target_training(self,
                                current_player,
                                ind,
                                total_policies,
                                probabilities_of_playing_policies,
                                restrict_target_training_bool,
                                epsilon=1e-12):
    """Rectifies training.

    Args:
      current_player: the current player.
      ind: Current strategy index of the player.
      total_policies: all policies available to all players.
      probabilities_of_playing_policies: meta strategies.
      restrict_target_training_bool: Boolean specifying whether to restrict
        training. If False, standard meta strategies are returned. Otherwise,
        restricted joint strategies are returned.
      epsilon: threshold below which we consider 0 sum of probabilities.

    Returns:
      Probabilities of playing each joint strategy (If rectifying) / probability
      of each player playing each strategy (Otherwise - marginal probabilities)
    """
    true_shape = tuple([len(a) for a in total_policies])
    if not restrict_target_training_bool:
      return probabilities_of_playing_policies
    else:
      kept_probas = self._rectifier(
          self, current_player, ind)
      # Ensure probabilities_of_playing_policies has same shape as kept_probas.
      probability = probabilities_of_playing_policies.reshape(true_shape)
      probability = probability * kept_probas
      prob_sum = np.sum(probability)

      # If the rectified probabilities are too low / 0, we play against the
      # non-rectified probabilities.
      if prob_sum <= epsilon:
        probability = probabilities_of_playing_policies
      else:
        probability /= prob_sum

      return probability

  def update_agents(self):
    """Updates policies for each player at the same time by calling the oracle.

    The resulting policies are appended to self._new_policies.
    """

    used_policies, used_indexes = self._training_strategy_selector(
        self, self._number_policies_selected)

    (sample_strategy,
     total_policies,
     probabilities_of_playing_policies) = self.get_policies_and_strategies()

    # Contains the training parameters of all trained oracles.
    # This is a list (Size num_players) of list (Size num_new_policies[player]),
    # each dict containing the needed information to train a new best response.
    training_parameters = [[] for _ in range(self._num_players)]

    for current_player in range(self._num_players):
      if self.sample_from_marginals:
        currently_used_policies = used_policies[current_player]
        current_indexes = used_indexes[current_player]
      else:
        currently_used_policies = [
            joint_policy[current_player] for joint_policy in used_policies
        ]
        current_indexes = used_indexes[current_player]

      for i in range(len(currently_used_policies)):
        pol = currently_used_policies[i]
        ind = current_indexes[i]

        new_probabilities = self._restrict_target_training(
            current_player, ind, total_policies,
            probabilities_of_playing_policies,
            self._rectify_training)

        new_parameter = {
            "policy": pol,
            "total_policies": total_policies,
            "current_player": current_player,
            "probabilities_of_playing_policies": new_probabilities
        }
        training_parameters[current_player].append(new_parameter)

    if self.symmetric_game:
      # Notice that the following line returns N references to the same policy
      # This might not be correct for certain applications.
      # E.g., a DQN BR oracle with player_id information
      self._policies = self._game_num_players * self._policies
      self._num_players = self._game_num_players
      training_parameters = [training_parameters[0]]  # if it is symmetric only keep one of the training parameters (corresponds to one player)

    # List of List of new policies (One list per player)
    self._new_policies = self._oracle(
        self._game,
        training_parameters,
        strategy_sampler=sample_strategy,
        using_joint_strategies=self._rectify_training or
        not self.sample_from_marginals)

    if self.symmetric_game:
      # In a symmetric game, only one population is kept. The below lines
      # therefore make PSRO consider only the first player during training,
      # since both players are identical.
      self._policies = [self._policies[0]]
      self._num_players = 1

  def update_empirical_gamestate(self, seed=None):
    """Given new agents in _new_policies, update meta_games through simulations.

    Args:
      seed: Seed for environment generation.

    Returns:
      Meta game payoff matrix.
    """
    if seed is not None:
      np.random.seed(seed=seed)
    assert self._oracle is not None

    if self.symmetric_game:
      # Switch to considering the game as a symmetric game where players have
      # the same policies & new policies. This allows the empirical gamestate
      # update to function normally.
      # Notice that the following line returns N references to the same policy
      # This might not be correct for certain applications.
      # E.g., a DQN BR oracle with player_id information
      self._policies = self._game_num_players * self._policies
      self._new_policies = self._game_num_players * self._new_policies
      self._num_players = self._game_num_players

    # Concatenate both lists.
    updated_policies = [
        self._policies[k] + self._new_policies[k]
        for k in range(self._num_players)
    ]

    # Each metagame will be (num_strategies)^self._num_players.
    # There are self._num_player metagames, one per player.
    total_number_policies = [
        len(updated_policies[k]) for k in range(self._num_players)
    ]
    number_older_policies = [
        len(self._policies[k]) for k in range(self._num_players)
    ]
    number_new_policies = [
        len(self._new_policies[k]) for k in range(self._num_players)
    ]

    # Initializing the matrix with nans to recognize unestimated states.
    meta_games = [
        np.full(tuple(total_number_policies), np.nan)
        for k in range(self._num_players)
    ]

    # Filling the matrix with already-known values.
    older_policies_slice = tuple(
        [slice(len(self._policies[k])) for k in range(self._num_players)])
    for k in range(self._num_players):
      meta_games[k][older_policies_slice] = self._meta_games[k]

    # Enumerate all matchups that need evaluation.
    matchups = []
    for current_player in range(self._num_players):
      range_iterators = [
          range(total_number_policies[k]) for k in range(current_player)
      ] + [range(number_new_policies[current_player])] + [
          range(total_number_policies[k])
          for k in range(current_player + 1, self._num_players)
      ]
      for current_index in itertools.product(*range_iterators):
        used_index = list(current_index)
        used_index[current_player] += number_older_policies[current_player]
        if np.isnan(meta_games[current_player][tuple(used_index)]):
          estimated_policies = [
              updated_policies[k][current_index[k]]
              for k in range(current_player)
          ] + [
              self._new_policies[current_player][current_index[current_player]]
          ] + [
              updated_policies[k][current_index[k]]
              for k in range(current_player + 1, self._num_players)
          ]
          matchups.append({
              "index": tuple(used_index),
              "policies": estimated_policies,
              "current_player": current_player,
          })

    if self._sim_module is not None and matchups:
      # === C++ SIM_MODULE PARALLEL PATH ===
      import time
      from pex2psro.simulation.game_state_wrapper import (
          GameStateWrapper, make_inference_fn)

      prev = time.time()
      print("\nRunning {} matchups via C++ sim_module ({} sims each)...".format(
          len(matchups), self._sims_per_entry))

      # Get game info for wrapper
      game_name = self._game.get_type().short_name
      game_params = self._game.get_parameters()
      obs_dim = (self._game.observation_tensor_size() + self._game.num_distinct_actions()
                 if self._use_observation
                 else self._game.information_state_tensor_size() + self._game.num_distinct_actions())
      max_steps = self._game.max_game_length() if self._game.max_game_length() > 0 else 100
      num_actions = self._game.num_distinct_actions()

      for matchup in matchups:
        used_index = matchup["index"]
        estimated_policies = matchup["policies"]

        def game_creator():
          state = self._game.new_initial_state()
          return GameStateWrapper(state, use_observation=self._use_observation)

        inference_fn = make_inference_fn(
            estimated_policies, self._num_players, num_actions)

        result = self._sim_module.simulate_matchup(
            game_creator, inference_fn,
            num_episodes=self._sims_per_entry,
            num_players=self._num_players,
            obs_dim=obs_dim,
            max_steps=max_steps,
            collect_trajectories=self.consensus_imitation)

        # Extract average returns
        returns_np = np.array(result["returns"])  # (num_episodes, num_players)
        utility_estimates = returns_np.mean(axis=0).tolist()

        if self.symmetric_game:
          # Feed trajectories to welfare buffer
          if self.consensus_imitation and "trajectories" in result:
            trajs = []
            acts = []
            rets = []
            traj_list = result["trajectories"]
            for ep in range(self._sims_per_entry):
              ep_data = traj_list[ep]
              trajs.append([None])  # placeholder — adapter handles conversion
              acts.append([None])
              rets.append(returns_np[ep].tolist())
            # Direct welfare buffer feed (bypass OpenSpiel TimeStep format)
            if hasattr(self._oracle, '_welfare_buffer'):
              buf_trajs = []
              for ep in range(self._sims_per_entry):
                ep_data = traj_list[ep]
                buf_trajs.append({
                    "obs": np.array(ep_data["obs"]),
                    "actions": np.array(ep_data["actions"], dtype=np.int64),
                })
              buf_returns = [returns_np[ep] for ep in range(self._sims_per_entry)]
              self._oracle._welfare_buffer.add(buf_trajs, buf_returns)

          used_index_list = list(used_index)
          computed_average_value = {}
          utility_estimates_averaged = []
          for i in used_index_list:
            if i not in computed_average_value:
              vals = []
              for j, k in enumerate(used_index_list):
                if k == i:
                  vals.append(utility_estimates[j])
              computed_average_value[i] = sum(vals) / float(len(vals))
            utility_estimates_averaged.append(computed_average_value[i])

          player_permutations = list(itertools.permutations(
              list(range(self._num_players))))
          for permutation in player_permutations:
            used_tuple = tuple([used_index_list[i] for i in permutation])
            used_utility_average = tuple(
                [utility_estimates_averaged[i] for i in permutation])
            for player in range(self._num_players):
              meta_games[player][used_tuple] = used_utility_average[player]
        else:
          for k in range(self._num_players):
            meta_games[k][tuple(used_index)] = utility_estimates[k]

      print("C++ sim_module completed {} matchups in {:.1f}s.".format(
          len(matchups), time.time() - prev))

    else:
      # === SEQUENTIAL PATH (original, fallback when num_workers=0) ===
      for matchup in matchups:
        used_index = matchup["index"]
        estimated_policies = matchup["policies"]

        if self.symmetric_game:
          import time
          prev = time.time()
          print("\nEstimating current strategies: ", used_index)
          utility_estimates, trajectories, action_trajectories, all_returns = \
              self.sample_episodes(estimated_policies,
                                   self._sims_per_entry, self._use_observation)
          print("Current player {} and current strategies {} took {} seconds "
                "to finish estimate with resulting utilities: {}".format(
                    matchup["current_player"], used_index,
                    round(time.time() - prev, 2), utility_estimates))

          if self.consensus_imitation:
            self._oracle.update_trajectories(
                ["dummy variable to signify if symmetric"
                 for _ in range(1 if self.symmetric_game else self._num_players)],
                trajectories, action_trajectories, all_returns)

          used_index_list = list(used_index)
          computed_average_value = {}
          utility_estimates_averaged = []
          for i in used_index_list:
            if i not in computed_average_value:
              vals = []
              for j, k in enumerate(used_index_list):
                if k == i:
                  vals.append(utility_estimates[j])
              computed_average_value[i] = sum(vals) / float(len(vals))
            utility_estimates_averaged.append(computed_average_value[i])

          player_permutations = list(itertools.permutations(
              list(range(self._num_players))))
          for permutation in player_permutations:
            used_tuple = tuple([used_index_list[i] for i in permutation])
            used_utility_average = tuple(
                [utility_estimates_averaged[i] for i in permutation])
            for player in range(self._num_players):
              meta_games[player][used_tuple] = used_utility_average[player]

        else:
          import time
          prev = time.time()
          utility_estimates, trajectories, action_trajectories, all_returns = \
              self.sample_episodes(
                  estimated_policies, self._sims_per_entry, self._use_observation)
          print("Current player {} and current strategies {} took {} seconds "
                "to finish estimate".format(
                    matchup["current_player"], used_index,
                    round(time.time() - prev, 2)))

          if self.consensus_imitation:
            self._oracle.update_trajectories(
                [None for _ in range(self._num_players)],
                trajectories, action_trajectories, all_returns)

          for k in range(self._num_players):
            meta_games[k][used_index] = utility_estimates[k]

    if self.symmetric_game:
      # Make PSRO consider that we only have one population again, as we
      # consider that we are in a symmetric game (No difference between players)
      self._policies = [self._policies[0]]
      self._new_policies = [self._new_policies[0]]
      updated_policies = [updated_policies[0]]
      self._num_players = 1

    self._meta_games = meta_games
    self._policies = updated_policies
    return meta_games

  def get_meta_game(self):
    """Returns the meta game matrix."""
    return self._meta_games

  @property
  def meta_games(self):
    return self._meta_games

  def set_meta_game(self, new_meta_game):
    # TODO: Implement this
    self._meta_games = new_meta_game
    return 

  def set_meta_strategies(self, new_meta_strategies):
    # TODO: Implement this
    if self.symmetric_game:
      self._meta_strategy_probabilities = [new_meta_strategies[0]]
    else:
      self._meta_strategy_probabilities = new_meta_strategies
    return 

  def get_policies(self):
    """Returns a list, each element being a list of each player's policies."""
    policies = self._policies
    if self.symmetric_game:
      # For compatibility reasons, return list of expected length.
      # Notice that the following line returns N references to the same policy
      # This might not be correct for certain applications.
      # E.g., a DQN BR oracle with player_id information
      policies = self._game_num_players * self._policies
    return policies

  def get_and_update_non_marginalized_meta_strategies(self, update=True):
    """Returns the Nash Equilibrium distribution on meta game matrix."""
    if update:
      self.update_meta_strategies()
    return self._non_marginalized_probabilities

  def get_strategy_computation_and_selection_kwargs(self):
    return self._strategy_computation_and_selection_kwargs
