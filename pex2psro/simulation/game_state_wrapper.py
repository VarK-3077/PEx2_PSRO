"""Wrapper adapting pyspiel.State to the interface sim_module.cpp expects.

sim_module expects game state objects with:
    .current_player() → int (-1 if terminal)
    .get_obs(player) → np.array (flat float32)
    .apply_action(action) → void
    .is_terminal() → bool
    .returns() → list[float]
"""

import numpy as np


class GameStateWrapper:
    """Wraps a pyspiel.State for use with sim_module.cpp."""

    def __init__(self, state, use_observation=True):
        """
        Args:
            state: pyspiel.State (from game.new_initial_state())
            use_observation: If True, use observation_tensor; else information_state_tensor
        """
        self._state = state
        self._game = state.get_game()
        self._num_players = self._game.num_players()
        self._use_observation = use_observation

        # Cache dimensions
        if use_observation:
            self._info_state_size = self._game.observation_tensor_size()
        else:
            self._info_state_size = self._game.information_state_tensor_size()
        self._num_actions = self._game.num_distinct_actions()

    def current_player(self):
        if self._state.is_terminal():
            return -1
        cp = self._state.current_player()
        # Handle chance nodes by resolving them
        while cp == -1 and not self._state.is_terminal():
            # Chance node — sample an outcome
            outcomes = self._state.chance_outcomes()
            actions, probs = zip(*outcomes)
            action = np.random.choice(actions, p=probs)
            self._state.apply_action(int(action))
            if self._state.is_terminal():
                return -1
            cp = self._state.current_player()
        return cp

    def get_obs(self, player):
        """Return flat observation = [action_mask, info_state] for player."""
        # Info state
        if self._use_observation:
            info_state = np.array(
                self._state.observation_tensor(player), dtype=np.float32)
        else:
            info_state = np.array(
                self._state.information_state_tensor(player), dtype=np.float32)

        # Action mask
        legal_actions = self._state.legal_actions(player)
        mask = np.zeros(self._num_actions, dtype=np.float32)
        if legal_actions:
            mask[legal_actions] = 1.0

        return np.concatenate([mask, info_state])

    def apply_action(self, action):
        if not self._state.is_terminal():
            self._state.apply_action(int(action))

    def is_terminal(self):
        return self._state.is_terminal()

    def returns(self):
        return list(self._state.returns())


def make_game_creator(game_name, game_params, use_observation=True):
    """Create a factory function for GameStateWrapper instances.

    Args:
        game_name: OpenSpiel game name (e.g. "naive_mdp")
        game_params: Dict of game parameters
        use_observation: Whether to use observation_tensor or information_state_tensor

    Returns:
        Callable that creates a new GameStateWrapper
    """
    import pyspiel

    def creator():
        game = pyspiel.load_game(game_name, game_params)
        state = game.new_initial_state()
        return GameStateWrapper(state, use_observation=use_observation)

    return creator


def make_inference_fn(matchup_policies, num_players, num_actions):
    """Create a batched inference function for sim_module.

    Args:
        matchup_policies: list of policies, one per player position.
            Each policy must have a .step(time_step, is_evaluation=True) method.
        num_players: Number of players
        num_actions: Number of discrete actions

    Returns:
        Callable (obs_batch_np, players_np) -> actions_np
    """
    from open_spiel.python.rl_environment import TimeStep, StepType

    def inference_fn(obs_batch_np, players_np):
        n = obs_batch_np.shape[0]
        actions = np.zeros(n, dtype=np.int32)

        for i in range(n):
            obs = obs_batch_np[i]
            player = int(players_np[i])

            # Parse flat obs = [mask, info_state]
            mask = obs[:num_actions]
            info_state = obs[num_actions:]
            legal_actions = list(np.where(mask > 0)[0])

            if not legal_actions:
                actions[i] = 0
                continue

            policy = matchup_policies[player]

            if hasattr(policy, 'step'):
                # Build synthetic TimeStep
                ts_obs = {
                    "info_state": [info_state] * num_players,
                    "legal_actions": [legal_actions] * num_players,
                    "current_player": player,
                }
                ts = TimeStep(
                    observations=ts_obs,
                    rewards=[0.0] * num_players,
                    discounts=[1.0] * num_players,
                    step_type=StepType.MID,
                )
                output = policy.step(ts, is_evaluation=True)
                if output.action is not None:
                    actions[i] = int(output.action)
                else:
                    actions[i] = int(np.random.choice(legal_actions))
            else:
                actions[i] = int(np.random.choice(legal_actions))

        return actions

    return inference_fn
