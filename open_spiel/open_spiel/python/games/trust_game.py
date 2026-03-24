"""Python implementation of the Trust Game for OpenSpiel.

2-player sequential game:
  Player 0 (Investor): chooses investment level {0,2,4,6,8}
  Player 1 (Trustee): sees investment, chooses return fraction {0%,25%,50%,75%,100%}

Investment is tripled. Nash: invest 0. Cooperative: invest max + fair return.
"""

import numpy as np
import pyspiel

ENDOWMENT = 10
MULTIPLIER = 3
INVEST_LEVELS = [0, 2, 4, 6, 8]
RETURN_FRACS = [0.0, 0.25, 0.5, 0.75, 1.0]
NUM_ACTIONS = 5

_GAME_TYPE = pyspiel.GameType(
    short_name="trust_game",
    long_name="Trust/Investment Game",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.DETERMINISTIC,
    information=pyspiel.GameType.Information.PERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.GENERAL_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=2,
    min_num_players=2,
    provides_information_state_string=True,
    provides_information_state_tensor=True,
    provides_observation_string=True,
    provides_observation_tensor=True,
    provides_factored_observation_string=False,
    parameter_specification={})


class TrustGame(pyspiel.Game):
    def __init__(self, params=None):
        super().__init__(
            _GAME_TYPE,
            pyspiel.GameInfo(
                num_distinct_actions=NUM_ACTIONS,
                max_chance_outcomes=0,
                num_players=2,
                min_utility=0.0,
                max_utility=float(ENDOWMENT + MULTIPLIER * max(INVEST_LEVELS)),
                utility_sum=0.0,
                max_game_length=2),
            params or {})

    def new_initial_state(self):
        return TrustGameState(self)

    def make_py_observer(self, iig_obs_type=None, params=None):
        return TrustGameObserver(
            iig_obs_type or pyspiel.IIGObservationType(perfect_recall=False),
            params)


class TrustGameState(pyspiel.State):
    def __init__(self, game):
        super().__init__(game)
        self._curr_player = 0
        self._invest_action = None
        self._return_action = None
        self._game_over = False

    def current_player(self):
        if self._game_over:
            return pyspiel.PlayerId.TERMINAL
        return self._curr_player

    def _legal_actions(self, player):
        assert player >= 0
        return list(range(NUM_ACTIONS))

    def _apply_action(self, action):
        if self._curr_player == 0:
            self._invest_action = action
            self._curr_player = 1
        elif self._curr_player == 1:
            self._return_action = action
            self._game_over = True

    def is_terminal(self):
        return self._game_over

    def returns(self):
        if not self._game_over:
            return [0.0, 0.0]
        invest = INVEST_LEVELS[self._invest_action]
        frac = RETURN_FRACS[self._return_action]
        received = MULTIPLIER * invest
        returned = frac * received
        p0 = (ENDOWMENT - invest) + returned
        p1 = received - returned
        return [p0, p1]

    def _action_to_string(self, player, action):
        if player == 0:
            return f"Invest({INVEST_LEVELS[action]})"
        return f"Return({int(RETURN_FRACS[action]*100)}%)"

    def __str__(self):
        if self._invest_action is None:
            return "Start"
        if self._return_action is None:
            return f"Invested {INVEST_LEVELS[self._invest_action]}"
        return (f"Invested {INVEST_LEVELS[self._invest_action]}, "
                f"Returned {int(RETURN_FRACS[self._return_action]*100)}%")


class TrustGameObserver:
    def __init__(self, iig_obs_type, params):
        assert not bool(params)
        self.iig_obs_type = iig_obs_type
        # Obs: one-hot of investment action (5 dims)
        self.tensor = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.dict = {"investment": self.tensor}

    def set_from(self, state, player):
        self.tensor.fill(0)
        if state._invest_action is not None:
            self.tensor[state._invest_action] = 1.0

    def string_from(self, state, player):
        if state._invest_action is None:
            return "no_investment"
        return f"invest_{INVEST_LEVELS[state._invest_action]}"


pyspiel.register_game(_GAME_TYPE, TrustGame)
