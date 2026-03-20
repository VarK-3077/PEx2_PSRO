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

"""Discrete SAC with KL regularization for Ex²PSRO (PyTorch version).

Replaces the original TF implementation. Uses twin Q-networks, soft target
updates, and KL divergence against an exploration policy (π_ex) trained via BC.
"""

import collections
import os
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from open_spiel.python import rl_agent
from open_spiel.python.algorithms.psro_v2 import utils
from open_spiel.python.algorithms import config

Transition = collections.namedtuple(
    "Transition",
    "info_state action reward next_info_state is_final_step legal_actions_mask")

ILLEGAL_ACTION_LOGITS_PENALTY = -1e9


class MLP(nn.Module):
    """Simple feedforward network."""

    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            prev_size = h
        layers.append(nn.Linear(prev_size, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        return self.net(x)


class SimpleReplayBuffer:
    """Bounded replay buffer."""

    def __init__(self, max_size):
        self._data = []
        self._max_size = max_size

    def add(self, item):
        if len(self._data) >= self._max_size:
            self._data.pop(0)
        self._data.append(item)

    def sample(self, count):
        count = min(count, len(self._data))
        return random.sample(self._data, count)

    def reset(self):
        self._data = []

    def __len__(self):
        return len(self._data)


class ImitationFineTune(rl_agent.AbstractAgent):
    """Discrete SAC agent with KL regularization against exploration policy.

    Networks:
        - policy_network: actor π_θ (softmax over discrete actions)
        - exploration_policy_network: frozen π_ex (loaded from BC)
        - q1, q2: twin Q-networks
        - q1_target, q2_target: soft-updated target Q-networks

    Loss:
        critic_loss = MSE(Q1, target) + MSE(Q2, target)
            where target = r + γ(1-done) * E_π[0.5*(Q1'+Q2') - α*log π]
        policy_loss = E[π * (α*log π - min(Q1,Q2))] + β * KL(π_ex || π_θ)
    """

    def __init__(self,
                 pre_trained_network,
                 player_id,
                 consensus_kwargs,
                 num_actions,
                 state_representation_size,
                 num_players,
                 turn_based,
                 policy_constraint):

        self._kwargs = locals()
        self.num_players = num_players
        self._is_turn_based = turn_based

        self.player_id = player_id
        self.symmetric = consensus_kwargs["symmetric"]
        self._num_actions = num_actions

        self.hidden_layer_size = consensus_kwargs["hidden_layer_size"]
        self.n_hidden_layers = consensus_kwargs["n_hidden_layers"]
        self.rewards_joint = consensus_kwargs["rewards_joint"]
        self.joint_action = consensus_kwargs['joint_action']
        self.discount_factor = consensus_kwargs["discount"]

        self.max_buffer_size_fine_tune = consensus_kwargs[
            "max_buffer_size_fine_tune"]
        self.min_buffer_size_fine_tune = consensus_kwargs[
            "min_buffer_size_fine_tune"]
        self.consensus_kwargs = consensus_kwargs
        self.state_representation_size = state_representation_size

        self.layer_sizes = [self.hidden_layer_size] * self.n_hidden_layers

        # Replay buffer
        self._replay_buffer = SimpleReplayBuffer(
            self.max_buffer_size_fine_tune)

        self.num_outputs = (self._num_actions ** num_players
                            if self.joint_action else self._num_actions)

        self.trained_once = False

        # Model save/load config
        self._save_model_after_training = consensus_kwargs["save_models"]
        self._load_model_before_training = consensus_kwargs["load_models"]
        self._save_model_path = consensus_kwargs["save_model_path"]
        os.makedirs(self._save_model_path, exist_ok=True)

        # Step counters
        self._env_steps = 0
        self._fine_tune_print_counter = 0

        # SAC hyperparameters
        self.update_every = consensus_kwargs["sac_update_every"]
        self.batch_size = consensus_kwargs["sac_batch_size"]
        self.sac_value_clip = consensus_kwargs["sac_value_clip"]
        self.tau = 0.005
        self.alpha = consensus_kwargs["sac_alpha"]
        self.policy_constraint_weight = policy_constraint
        self._prev_timestep = None
        self._prev_action = None

        # === Networks (PyTorch) ===
        self._policy_network = MLP(
            state_representation_size, self.layer_sizes, self.num_outputs)
        self._exploration_policy_network = MLP(
            state_representation_size, self.layer_sizes, self.num_outputs)
        self._q1 = MLP(
            state_representation_size, self.layer_sizes, self._num_actions)
        self._q2 = MLP(
            state_representation_size, self.layer_sizes, self._num_actions)
        self._q1_target = copy.deepcopy(self._q1)
        self._q2_target = copy.deepcopy(self._q2)

        # Compile for faster execution (PyTorch 2.0+)
        if hasattr(torch, 'compile'):
            self._policy_network = torch.compile(self._policy_network)
            self._q1 = torch.compile(self._q1)
            self._q2 = torch.compile(self._q2)

        # Freeze targets
        for p in self._q1_target.parameters():
            p.requires_grad = False
        for p in self._q2_target.parameters():
            p.requires_grad = False
        # Freeze exploration policy
        for p in self._exploration_policy_network.parameters():
            p.requires_grad = False

        # Store pre-trained network reference for loading into exploration policy
        self._pre_trained_network = pre_trained_network

        # === Optimizers ===
        self._policy_optimizer = torch.optim.Adam(
            self._policy_network.parameters(),
            lr=consensus_kwargs["fine_tune_policy_lr"])
        self._value_optimizer = torch.optim.Adam(
            list(self._q1.parameters()) + list(self._q2.parameters()),
            lr=consensus_kwargs["fine_tune_value_lr"])

        self.states_seen_in_evaluation = []

    def _load_exploration_policy(self):
        """Copy weights from pre-trained BC network into exploration policy."""
        if self._pre_trained_network is not None:
            if isinstance(self._pre_trained_network, nn.Module):
                # PyTorch network — direct state_dict copy
                self._exploration_policy_network.load_state_dict(
                    self._pre_trained_network.state_dict())
            elif hasattr(self._pre_trained_network, 'state_dict'):
                # Has state_dict method (e.g., our MLP wrapper)
                self._exploration_policy_network.load_state_dict(
                    self._pre_trained_network.state_dict())
        # Keep frozen
        for p in self._exploration_policy_network.parameters():
            p.requires_grad = False

    def _soft_update_targets(self):
        """Polyak averaging: target ← τ*source + (1-τ)*target."""
        for target_p, source_p in zip(
                self._q1_target.parameters(), self._q1.parameters()):
            target_p.data.copy_(
                self.tau * source_p.data + (1 - self.tau) * target_p.data)
        for target_p, source_p in zip(
                self._q2_target.parameters(), self._q2.parameters()):
            target_p.data.copy_(
                self.tau * source_p.data + (1 - self.tau) * target_p.data)

    def clear_state_tracking(self):
        self.states_seen_in_evaluation = []

    def set_to_fine_tuning_mode(self, is_train_best_response, psro_iteration):
        self.is_train_best_response = is_train_best_response

        # Load BC weights into exploration policy
        self._load_exploration_policy()

        if (self._load_model_before_training and
                psro_iteration < self.consensus_kwargs[
                    "num_iterations_load_only"]):
            print("\nAttempting to load model for psro iteration",
                  psro_iteration)
            self.restore(psro_iteration)
            print("Successfully restored checkpoint for psro iteration",
                  psro_iteration, "\n")

        if self.is_train_best_response:
            self.policy_constraint_weight = 0

    def reset_buffers(self):
        self._replay_buffer.reset()

    @torch.no_grad()
    def step(self, time_step, is_evaluation=False, add_transition_record=True):
        """Act and optionally collect transitions + train.

        Args:
            time_step: OpenSpiel TimeStep.
            is_evaluation: Whether this is evaluation (no training).
            add_transition_record: Whether to store transition.

        Returns:
            rl_agent.StepOutput with action and probs.
        """
        if (not time_step.last()) and (
                time_step.is_simultaneous_move() or
                self.player_id == time_step.current_player() or
                self.symmetric):

            if self.symmetric:
                player = (time_step.current_player()
                          if not time_step.is_simultaneous_move()
                          else self.player_id)
            else:
                player = self.player_id

            info_state = time_step.observations["info_state"][player]
            info_state = np.reshape(info_state, [1, -1])

            if self.joint_action:
                raise NotImplementedError

            legal_actions = time_step.observations["legal_actions"][player]
            legal_actions_mask = np.zeros(self._num_actions)
            legal_actions_mask[legal_actions] = 1.0

            # Forward through policy network
            obs_tensor = torch.tensor(info_state, dtype=torch.float32)
            logits = self._policy_network(obs_tensor).numpy()[0]

            # Apply legal action mask
            masked_logits = logits * legal_actions_mask + (
                (1 - legal_actions_mask) * ILLEGAL_ACTION_LOGITS_PENALTY)
            exp_logits = np.exp(masked_logits - np.max(masked_logits))
            probs = exp_logits / np.sum(exp_logits)

            legal_probs = probs[legal_actions]
            legal_probs = legal_probs / np.sum(legal_probs)
            action = utils.random_choice(legal_actions, legal_probs)

            probs[action] = 1.0
        else:
            action = None
            probs = []

        if not is_evaluation:
            if action is not None:
                self._env_steps += 1

            if add_transition_record and self._prev_timestep:
                if not self._is_turn_based:
                    self.add_transition(
                        self._prev_timestep, [self._prev_action],
                        time_step, override_symmetric=True)
                else:
                    self.add_transition(
                        self._prev_timestep, [self._prev_action],
                        time_step, override_player=[self.player_id])

            if (len(self._replay_buffer) > self.min_buffer_size_fine_tune and
                    self._env_steps % self.update_every == 0):
                self.fine_tune()

            if time_step.last():
                self._prev_timestep = None
                self._prev_action = None
            else:
                self._prev_timestep = time_step
                self._prev_action = action

        return rl_agent.StepOutput(action=action, probs=probs)

    def fine_tune(self):
        """One SAC training step: critic → actor+KL → target update."""
        self._fine_tune_print_counter -= 1

        transitions = self._replay_buffer.sample(self.batch_size)

        # Prepare batch tensors
        info_states = torch.tensor(
            [t.info_state for t in transitions], dtype=torch.float32)
        actions = torch.tensor(
            [[t.action] for t in transitions], dtype=torch.long)
        next_info_states = torch.tensor(
            [t.next_info_state for t in transitions], dtype=torch.float32)
        rewards = torch.tensor(
            [t.reward for t in transitions], dtype=torch.float32).unsqueeze(1)
        is_final = torch.tensor(
            [t.is_final_step for t in transitions],
            dtype=torch.float32).unsqueeze(1)
        legal_masks = torch.tensor(
            [t.legal_actions_mask for t in transitions], dtype=torch.float32)

        # === Critic update ===
        with torch.no_grad():
            # Target Q-values (averaged, not min — matching original Ex²PSRO)
            next_q1 = self._q1_target(next_info_states)
            next_q2 = self._q2_target(next_info_states)
            next_q_avg = 0.5 * (next_q1 + next_q2)

            # Next action distribution from policy
            next_logits = self._policy_network(next_info_states)
            next_logits = (next_logits * legal_masks +
                           (1 - legal_masks) * ILLEGAL_ACTION_LOGITS_PENALTY)
            next_probs = F.softmax(next_logits, dim=-1)
            next_log_probs = torch.log(next_probs.clamp(min=1e-10))

            # Soft V-target
            next_v = (next_probs * (
                next_q_avg - self.alpha * next_log_probs)).sum(dim=-1,
                                                               keepdim=True)
            target_q = rewards + (1 - is_final) * self.discount_factor * next_v

        # Current Q-values
        q1_all = self._q1(info_states)
        q2_all = self._q2(info_states)
        q1_gathered = q1_all.gather(1, actions)
        q2_gathered = q2_all.gather(1, actions)

        # Clipped critic loss (matching original lines 278-279)
        with torch.no_grad():
            q1_target_gathered = self._q1_target(info_states).gather(1, actions)
            q2_target_gathered = self._q2_target(info_states).gather(1, actions)

        q1_loss = torch.max(
            (q1_gathered - target_q).pow(2),
            (q1_target_gathered + (q1_gathered - q1_target_gathered).clamp(
                -self.sac_value_clip, self.sac_value_clip) - target_q).pow(2)
        ).mean()
        q2_loss = torch.max(
            (q2_gathered - target_q).pow(2),
            (q2_target_gathered + (q2_gathered - q2_target_gathered).clamp(
                -self.sac_value_clip, self.sac_value_clip) - target_q).pow(2)
        ).mean()
        critic_loss = q1_loss + q2_loss

        self._value_optimizer.zero_grad()
        critic_loss.backward()
        self._value_optimizer.step()

        # === Actor update with KL ===
        # Detach Q-values for actor update
        q1_det = self._q1(info_states).detach()
        q2_det = self._q2(info_states).detach()
        min_q = torch.min(q1_det, q2_det)

        # Current policy
        action_logits = self._policy_network(info_states)
        action_logits = (action_logits * legal_masks +
                         (1 - legal_masks) * ILLEGAL_ACTION_LOGITS_PENALTY)
        action_probs = F.softmax(action_logits, dim=-1)
        action_log_probs = torch.log(action_probs.clamp(min=1e-10))

        # Base SAC policy loss
        inside_term = self.alpha * action_log_probs - min_q
        base_policy_loss = (action_probs * inside_term).sum(dim=-1).mean()

        # KL(π_ex || π_θ) regularization term
        with torch.no_grad():
            constrain_logits = self._exploration_policy_network(info_states)
            constrain_probs = F.softmax(constrain_logits, dim=-1)
            constrain_log_probs = torch.log(constrain_probs.clamp(min=1e-10))

        kl_divergence = (constrain_probs * (
            constrain_log_probs - action_log_probs)).sum(dim=-1).mean()

        policy_loss = (base_policy_loss +
                       self.policy_constraint_weight * kl_divergence)

        self._policy_optimizer.zero_grad()
        policy_loss.backward()
        self._policy_optimizer.step()

        # === Target network soft update ===
        self._soft_update_targets()

        if self._fine_tune_print_counter <= 0:
            print("SAC env steps so far", self._env_steps,
                  "β={}".format(self.policy_constraint_weight))
            self._fine_tune_print_counter = 20000

    def add_transition(self, prev_time_step, prev_action, time_step,
                       override_symmetric=False, override_player=[]):
        """Add transition to replay buffer."""
        player_list = ([i for i in range(self.num_players)]
                       if self.symmetric and not override_symmetric
                       else [self.player_id])
        if len(override_player) > 0:
            player_list = override_player

        if self.joint_action:
            raise NotImplementedError

        for p in player_list:
            assert not self.rewards_joint
            r = (sum(time_step.rewards) if self.rewards_joint
                 else time_step.rewards[p])

            assert len(prev_action) == 1
            store_action = prev_action[0]

            legal_actions = time_step.observations["legal_actions"][p]
            legal_actions_mask = np.zeros(self._num_actions)
            legal_actions_mask[legal_actions] = 1.0

            transition = Transition(
                info_state=prev_time_step.observations["info_state"][p][:],
                action=store_action,
                reward=r,
                next_info_state=time_step.observations["info_state"][p][:],
                is_final_step=float(time_step.last()),
                legal_actions_mask=legal_actions_mask,
            )
            self._replay_buffer.add(transition)

    def post_training(self):
        if self._save_model_after_training:
            print("Saving model...")
            self.save(self._save_model_path)
            print("Successfully saved model at", self._save_model_path, "\n")

    def save(self, checkpoint_dir):
        """Save policy network weights."""
        path = os.path.join(checkpoint_dir,
                            "policy_network_{}.pt".format(self._env_steps))
        torch.save(self._policy_network.state_dict(), path)
        print("Saved model to", path)

    def restore(self, index):
        """Restore policy network weights from checkpoint."""
        # Find checkpoint matching index
        files = os.listdir(self._save_model_path)
        pt_files = [f for f in files if f.endswith('.pt')]
        if pt_files:
            path = os.path.join(self._save_model_path, pt_files[-1])
            self._policy_network.load_state_dict(torch.load(path))
            print("Restored model from", path)

    def get_weights(self):
        """Return policy network state dict."""
        return self._policy_network.state_dict()

    def copy_with_noise(self, sigma=0.0, copy_weights=False):
        _ = self._kwargs.pop("self", None)
        copied_object = ImitationFineTune(**self._kwargs)
        return copied_object
