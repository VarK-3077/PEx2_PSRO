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

"""Behavior Cloning for Ex²PSRO exploration policy (PyTorch version).

Replaces the original TF implementation. Keeps the same external interface:
  - add_trajectory(), add_transition()
  - learn()
  - step() → StepOutput(action, probs)
  - get_action_probs() [NEW: for SAC KL computation]
"""

import collections
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import product

from open_spiel.python import rl_agent
from open_spiel.python.algorithms.psro_v2 import utils
try:
    from open_spiel.python.algorithms import ex2_debug as _dbg
except Exception:  # pragma: no cover
    _dbg = None

Transition = collections.namedtuple(
    "Transition",
    "info_state action reward ret weight")

ILLEGAL_ACTION_LOGITS_PENALTY = -1e9


class MLP(nn.Module):
    """Feedforward network with Lecun normal init and ELU activation."""

    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            linear = nn.Linear(prev_size, h)
            # Lecun normal: std = 1/sqrt(fan_in), zero bias
            nn.init.normal_(linear.weight, std=(1.0 / prev_size) ** 0.5)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ELU())
            prev_size = h
        output = nn.Linear(prev_size, output_size)
        nn.init.normal_(output.weight, std=(1.0 / prev_size) ** 0.5)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        return self.net(x)


class SimpleReplayBuffer:
    """Minimal replay buffer replacing OpenSpiel's ReplayBuffer."""

    def __init__(self):
        self._data = []

    def add(self, item):
        self._data.append(item)

    def sample(self, count):
        count = min(count, len(self._data))
        return random.sample(self._data, count)

    def reset(self):
        self._data = []

    def __len__(self):
        return len(self._data)


class Imitation(rl_agent.AbstractAgent):
    """Behavior Cloning implemented with feedforward network (PyTorch)."""

    def __init__(self,
                 player_id,
                 consensus_kwargs,
                 num_actions,
                 state_representation_size,
                 num_players,
                 turn_based,
                 prev_policy,
                 policy_constraint,
                 exploration_policy_type):

        self._kwargs = locals()
        self._is_turn_based = turn_based
        self._exploration_policy_type = exploration_policy_type

        self.player_id = player_id
        self.symmetric = consensus_kwargs["symmetric"]
        self._num_actions = num_actions
        self.state_representation_size = state_representation_size
        self.joint_action = consensus_kwargs["joint_action"]
        self.num_players = num_players

        self.mode = consensus_kwargs["imitation_mode"]

        self.epochs = consensus_kwargs["training_epochs"]
        self.minimum_entropy = consensus_kwargs["minimum_entropy"]
        self.lr = consensus_kwargs["deep_network_lr"]
        self.batch = consensus_kwargs["batch_size"]
        self.hidden_layer_size = consensus_kwargs["hidden_layer_size"]
        self.n_hidden_layers = consensus_kwargs["n_hidden_layers"]
        self.discount_factor = consensus_kwargs["discount"]

        self.layer_sizes = [self.hidden_layer_size] * self.n_hidden_layers

        # Joint action space mappings
        self.player_marginal_indices = [
            [[] for _ in range(num_actions)] for _ in range(num_players)]
        self.joint_index_to_joint_actions = {}

        all_actions = list(product(list(range(num_actions)), repeat=num_players))
        for joint_action in all_actions:
            joint_action_index = self._calculate_joint_action_index(
                np.array(joint_action).reshape(1, -1))
            for p in range(num_players):
                marginalized_action = joint_action[p]
                self.player_marginal_indices[p][marginalized_action].append(
                    int(joint_action_index[0][0]))
            self.joint_index_to_joint_actions[
                joint_action_index[0][0]] = joint_action
        self.player_marginal_indices = np.array(
            self.player_marginal_indices, dtype=np.dtype(int))

        self._replay_buffer = SimpleReplayBuffer()

        # Initialize the MLP network (PyTorch)
        num_outputs = (self._num_actions ** num_players
                       if self.joint_action else self._num_actions)
        self.net = MLP(self.state_representation_size,
                       self.layer_sizes, num_outputs)

        # Compile for faster execution (PyTorch 2.0+)
        if hasattr(torch, 'compile'):
            self.net = torch.compile(self.net)

        # Adam optimizer
        self._optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        self.states_seen_in_evaluation = []

    def clear_state_tracking(self):
        self.states_seen_in_evaluation = []

    def _calculate_joint_action_index(self, joint_action):
        indices = np.zeros((joint_action.shape[0], 1), dtype=np.int32)
        for i in range(joint_action.shape[1]):
            a = joint_action[:, i:i+1]
            diff = a * (self._num_actions ** i)
            indices = indices + diff
        return indices

    def set_to_fine_tuning_mode(self, train_best_response, psro_iteration):
        """No-op: JAX SAC+KL handles training externally."""
        self._replay_buffer.reset()

    def reset_buffers(self):
        self._replay_buffer.reset()

    @torch.no_grad()
    def step(self, time_step, is_evaluation=False, add_transition_record=True):
        """Apply trained network to get action.

        Args:
            time_step: an instance of rl_environment.TimeStep.
            is_evaluation: bool, whether this is a training or evaluation call.
            add_transition_record: Whether to add to the replay buffer.

        Returns:
            A `rl_agent.StepOutput` containing the action probs and chosen action.
        """
        is_rc = getattr(self, '_role_conditioned', False)
        if self.symmetric or is_rc:
            player = (time_step.current_player()
                      if not time_step.is_simultaneous_move()
                      else self.player_id)
        else:
            player = self.player_id

        if (not time_step.last()) and (
                time_step.is_simultaneous_move() or
                self.player_id == time_step.current_player() or
                self.symmetric or is_rc):

            legal_actions = time_step.observations["legal_actions"][player]

            if self.joint_action:
                info_state = np.reshape(
                    time_step.observations["global_state"][0], [1, -1])
                logits = self.net(
                    torch.tensor(info_state, dtype=torch.float32)
                ).numpy()[0]

                all_legal_actions = time_step.observations["legal_actions"]
                legal_actions_joint = []
                for i in range(self._num_actions ** self.num_players):
                    joint_action = self.joint_index_to_joint_actions[i]
                    individual_legal = [
                        joint_action[j] in all_legal_actions[j]
                        for j in range(self.num_players)]
                    if all(individual_legal):
                        legal_actions_joint.append(i)

                legal_logits = logits[legal_actions_joint]
                action_probs = np.exp(legal_logits) / np.sum(
                    np.exp(legal_logits))
                joint_action = utils.random_choice(
                    legal_actions_joint, action_probs)
                action = self.joint_index_to_joint_actions[joint_action][player]

                probs = np.zeros(self._num_actions)
                probs[action] = 1.0
            else:
                info_state = time_step.observations["info_state"][player]
                # Role-conditioned BC: prepend one-hot player encoding
                if getattr(self, '_role_conditioned', False):
                    role_oh = np.zeros(self._rc_num_players, dtype=np.float32)
                    role_oh[player] = 1.0
                    info_state = np.concatenate([role_oh, info_state])
                info_state = np.reshape(info_state, [1, -1])

                logits = self.net(
                    torch.tensor(info_state, dtype=torch.float32)
                ).numpy()[0]

                legal_logits = logits[legal_actions]
                action_probs = np.exp(legal_logits) / np.sum(
                    np.exp(legal_logits))
                action = utils.random_choice(legal_actions, action_probs)

                probs = np.zeros(self._num_actions)
                probs[action] = 1.0
        else:
            action = None
            probs = []

        return rl_agent.StepOutput(action=action, probs=probs)

    def post_training(self):
        """No-op: JAX SAC+KL handles training externally."""
        pass

    def get_action_probs(self, obs):
        """Return full action probability distribution for KL computation.

        Args:
            obs: np.ndarray or torch.Tensor of shape (batch, obs_dim)

        Returns:
            torch.Tensor of shape (batch, num_actions) — softmax probabilities
        """
        if not isinstance(obs, torch.Tensor):
            obs = torch.tensor(obs, dtype=torch.float32)
        logits = self.net(obs)
        return F.softmax(logits, dim=-1)

    def add_trajectory(self, trajectory, action_trajectory,
                       override_symmetric=False):
        """Add trajectory to replay buffer.

        Trajectory is a list of timesteps, action_trajectory is a list of lists
        representing joint actions.
        """
        rewards_to_go = [np.zeros(self.num_players)
                         for _ in range(len(trajectory) - 1)]
        curr_rtg = 0.0
        for i in range(len(trajectory) - 1, 0, -1):
            curr_reward = np.array(trajectory[i].rewards)
            curr_rtg = curr_reward + self.discount_factor * curr_rtg
            rewards_to_go[i-1] = curr_rtg

        for i in range(len(trajectory) - 1):
            if not self._is_turn_based:
                next_action = (action_trajectory[i+1]
                               if (i+1) < len(action_trajectory)
                               else [0 for _ in range(self.num_players)])
                self.add_transition(
                    trajectory[i], action_trajectory[i],
                    trajectory[i+1], next_action,
                    ret=rewards_to_go[i],
                    override_symmetric=override_symmetric)
            else:
                player = trajectory[i].observations["current_player"]
                next_action = (action_trajectory[i+1]
                               if (i+1) < len(action_trajectory)
                               else [0 for _ in range(self.num_players)])
                self.add_transition(
                    trajectory[i], action_trajectory[i],
                    trajectory[i+1], next_action,
                    ret=rewards_to_go[i],
                    override_player=[player])

    def add_transition(self, prev_time_step, prev_action, time_step, action,
                       ret, override_symmetric=False, override_player=[]):
        """Add a single transition to the replay buffer."""
        if self.joint_action:
            o = prev_time_step.observations["global_state"][0][:]
            r = sum(time_step.rewards)
            store_action = int(self._calculate_joint_action_index(
                np.array(prev_action).reshape(1, -1))[0][0])
            transition = Transition(
                info_state=o, action=store_action, reward=r, ret=ret,
                weight=1.0)
            self._replay_buffer.add(transition)
        else:
            player_list = ([i for i in range(self.num_players)]
                           if self.symmetric and not override_symmetric
                           else [self.player_id])
            if len(override_player) > 0:
                player_list = override_player

            for p in player_list:
                o = prev_time_step.observations["info_state"][p][:]
                r = sum(time_step.rewards)
                transition = Transition(
                    info_state=prev_time_step.observations["info_state"][p][:],
                    action=(prev_action[p] if not self._is_turn_based
                            else prev_action[0]),
                    weight=1.0,
                    reward=r,
                    ret=ret)
                self._replay_buffer.add(transition)

    def _return_normalization(self, rets, temp=1):
        """Softmax normalization for trajectory weightings."""
        rets = np.array(rets)
        player_0_sum = np.sum(np.exp(rets[:, 0] / temp))
        player_1_sum = np.sum(np.exp(rets[:, 1] / temp))
        weighted_trajectories = [
            [np.exp(p0_rets / temp) / player_0_sum,
             np.exp(p1_rets / temp) / player_1_sum]
            for p0_rets, p1_rets in rets]
        average_weighted = [np.mean(tw) for tw in weighted_trajectories]
        return average_weighted

    def learn(self):
        """Train BC network on replay buffer data using cross-entropy loss.

        Returns:
            The average loss from the final epoch, or None if buffer is empty.
        """
        length = len(self._replay_buffer)
        if length == 0:
            if _dbg is not None:
                _dbg.dprint(
                    "BC-START",
                    "player={} EMPTY buffer — skip BC".format(self.player_id))
            return None

        dataset = self._replay_buffer.sample(length)
        loss_val = 0.0

        if self._exploration_policy_type == "Uniform":
            self.epochs = 0
            print("Setting number of BC training epochs to 0 because "
                  "exploration policy type is uniform action.")

        if _dbg is not None:
            _acts = np.array([d.action for d in dataset])
            _counts = np.bincount(_acts, minlength=self._num_actions)
            _frac = _counts / max(_counts.sum(), 1)
            _dbg.dprint(
                "BC-START",
                "player={} exp_type={} dataset_size={} epochs={} "
                "batch={} lr={} minimum_entropy_stop={} num_actions={}".format(
                    self.player_id, self._exploration_policy_type, length,
                    self.epochs, self.batch, self.lr, self.minimum_entropy,
                    self._num_actions))
            _dbg.dprint(
                "BC-START",
                "action_histogram counts={} frac={}".format(
                    _counts.tolist(),
                    [round(float(f), 3) for f in _frac.tolist()]))

        _ep_losses = []
        _exit_reason = "epochs_completed"
        self.net.train()
        for ep in range(self.epochs):
            random.shuffle(dataset)
            i, batches, loss_total = 0, 0, 0.0

            while i < length:
                transitions = dataset[i:min(length, i + self.batch)]

                info_states = torch.as_tensor(
                    np.array([t.info_state for t in transitions]),
                    dtype=torch.float32)
                actions = torch.as_tensor(
                    np.array([t.action for t in transitions]),
                    dtype=torch.long)

                # Forward pass (welfare-weighted if weights available)
                logits = self.net(info_states)
                weights_t = torch.as_tensor(
                    np.array([t.weight for t in transitions]),
                    dtype=torch.float32)
                has_weights = not torch.all(weights_t == 1.0)
                if has_weights:
                    loss = (F.cross_entropy(logits, actions, reduction='none')
                            * weights_t).mean()
                else:
                    loss = F.cross_entropy(logits, actions)

                # Backward pass
                self._optimizer.zero_grad()
                loss.backward()
                self._optimizer.step()

                loss_val = loss.item()
                loss_total += loss_val
                i += self.batch
                batches += 1

            avg_loss = loss_total / float(batches)
            _ep_losses.append(avg_loss)
            if ep % 10 == 0:
                print("Average loss for epoch {}: {} ".format(ep, avg_loss))

            # EX2DBG — entropy + argmax accuracy of π_ex on a training sample.
            if _dbg is not None and (
                    ep % max(1, _dbg.BC_PRINT_EVERY) == 0
                    or ep == self.epochs - 1):
                with torch.no_grad():
                    _n_smp = min(256, length)
                    _smp = dataset[:_n_smp]
                    _info = torch.as_tensor(
                        np.array([t.info_state for t in _smp]),
                        dtype=torch.float32)
                    _act_t = torch.as_tensor(
                        np.array([t.action for t in _smp]),
                        dtype=torch.long)
                    _logits = self.net(_info)
                    _probs = F.softmax(_logits, dim=-1)
                    _logp = torch.log(_probs.clamp_min(1e-12))
                    _ent = float((-(_probs * _logp).sum(dim=-1)).mean())
                    _maxp = float(_probs.max(dim=-1).values.mean())
                    _acc = float((_logits.argmax(dim=-1) == _act_t).float().mean())
                _dbg.dprint(
                    "BC-EPOCH",
                    "player={} ep={}/{} ce_loss={:.4f} pi_ex_entropy={:.4f} "
                    "pi_ex_maxprob={:.4f} argmax_acc={:.4f}".format(
                        self.player_id, ep, self.epochs, avg_loss,
                        _ent, _maxp, _acc))

            if avg_loss < self.minimum_entropy:
                print("Exiting training after {} epochs with loss of {}".format(
                    ep, avg_loss))
                _exit_reason = "hit_minimum_entropy_stop({})".format(
                    self.minimum_entropy)
                break

        self.net.eval()
        if _dbg is not None:
            _dbg.dprint(
                "BC-END",
                "player={} exit={} final_loss={} epochs_run={} "
                "epoch_losses={}".format(
                    self.player_id, _exit_reason,
                    _ep_losses[-1] if _ep_losses else "n/a",
                    len(_ep_losses),
                    [round(x, 4) for x in _ep_losses]))
        return loss_val

    def add_batch(self, obs, actions, weights=None):
        """Add numpy arrays directly from welfare buffer to replay buffer.

        Handles obs that may have a mask prefix (strips to info_state size).
        Filters out invalid actions (negative or out of range).

        Args:
            obs: np.ndarray of shape (N, obs_dim)
            actions: np.ndarray of shape (N,) with integer action indices
            weights: optional np.ndarray of shape (N,) for welfare-weighted BC
        """
        for i in range(len(obs)):
            act = int(actions[i])
            # Skip invalid actions (padding from JAX scan, or out of range)
            if act < 0 or act >= self._num_actions:
                continue

            # Strip action mask prefix if obs is larger than expected
            full_obs = obs[i]
            if len(full_obs) > self.state_representation_size:
                info_state = full_obs[-self.state_representation_size:]
            else:
                info_state = full_obs

            w = float(weights[i]) if weights is not None else 1.0
            transition = Transition(
                info_state=info_state,
                action=act,
                reward=0.0,
                ret=np.zeros(self.num_players),
                weight=w)
            self._replay_buffer.add(transition)

    def get_weights(self):
        """Return network state dict for loading into other modules."""
        return self.net.state_dict()

    def copy_with_noise(self, sigma=0.0, copy_weights=False):
        """Copy the object with optional noise perturbation."""
        _ = self._kwargs.pop("self", None)
        copied_object = Imitation(**self._kwargs)
        return copied_object
