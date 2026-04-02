"""OpenSpiel Python implementation of Asymmetric Stag Hunt Gridworld.

5x5 grid, 2 players, 10 steps (alternating), terminal rewards.
Two Nash equilibria: stag (welfare=16) vs hare (welfare=6).
"""

import numpy as np
import pyspiel

GRID_SIZE = 5
NUM_ACTIONS = 5  # up, down, left, right, stay
MAX_STEPS = 14   # 7 per player
OBS_DIM = 34     # 5+5+5+5+14

STAG_ROW, STAG_COL = 0, 0
P0_START_ROW, P0_START_COL = 2, 1  # dist 3 to stag, 3 to hare
P1_START_ROW, P1_START_COL = 3, 3  # dist 6 to stag, 2 to hare
P0_HARE_ROW, P0_HARE_COL = 2, 4
P1_HARE_ROW, P1_HARE_COL = 4, 4

STAG_REWARD_P0, STAG_REWARD_P1 = 10.0, 6.0
HARE_REWARD = 3.0
VISIBILITY_RANGE = 2

DR = [-1, 1, 0, 0, 0]
DC = [0, 0, -1, 1, 0]
ACTION_NAMES = ["Up", "Down", "Left", "Right", "Stay"]

_GAME_TYPE = pyspiel.GameType(
    short_name="stag_hunt_grid",
    long_name="Asymmetric Stag Hunt Gridworld",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.DETERMINISTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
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


class StagHuntGridGame(pyspiel.Game):
    def __init__(self, params=None):
        super().__init__(
            _GAME_TYPE,
            pyspiel.GameInfo(
                num_distinct_actions=NUM_ACTIONS,
                max_chance_outcomes=0,
                num_players=2,
                min_utility=0.0,
                max_utility=STAG_REWARD_P0,
                utility_sum=0.0,
                max_game_length=MAX_STEPS),
            params or {})

    def new_initial_state(self):
        return StagHuntGridState(self)

    def make_py_observer(self, iig_obs_type=None, params=None):
        return StagHuntGridObserver(
            iig_obs_type or pyspiel.IIGObservationType(perfect_recall=False),
            params)


class StagHuntGridState(pyspiel.State):
    def __init__(self, game):
        super().__init__(game)
        self._p0_row, self._p0_col = P0_START_ROW, P0_START_COL
        self._p1_row, self._p1_col = P1_START_ROW, P1_START_COL
        self._curr_player = 0
        self._step_count = 0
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
            self._p0_row = max(0, min(GRID_SIZE - 1, self._p0_row + DR[action]))
            self._p0_col = max(0, min(GRID_SIZE - 1, self._p0_col + DC[action]))
        else:
            self._p1_row = max(0, min(GRID_SIZE - 1, self._p1_row + DR[action]))
            self._p1_col = max(0, min(GRID_SIZE - 1, self._p1_col + DC[action]))
        self._step_count += 1
        self._curr_player = 1 - self._curr_player
        if self._step_count >= MAX_STEPS:
            self._game_over = True

    def is_terminal(self):
        return self._game_over

    def returns(self):
        if not self._game_over:
            return [0.0, 0.0]
        both_stag = (self._p0_row == STAG_ROW and self._p0_col == STAG_COL and
                     self._p1_row == STAG_ROW and self._p1_col == STAG_COL)
        p0_hare = (self._p0_row == P0_HARE_ROW and self._p0_col == P0_HARE_COL)
        p1_hare = (self._p1_row == P1_HARE_ROW and self._p1_col == P1_HARE_COL)
        r0 = STAG_REWARD_P0 if both_stag else (HARE_REWARD if p0_hare else 0.0)
        r1 = STAG_REWARD_P1 if both_stag else (HARE_REWARD if p1_hare else 0.0)
        return [r0, r1]

    def _action_to_string(self, player, action):
        return ACTION_NAMES[action]

    def __str__(self):
        return (f"P0=({self._p0_row},{self._p0_col}) "
                f"P1=({self._p1_row},{self._p1_col}) "
                f"step={self._step_count} player={self._curr_player}")


class StagHuntGridObserver:
    def __init__(self, iig_obs_type, params):
        assert not bool(params)
        self.iig_obs_type = iig_obs_type
        self.tensor = np.zeros(OBS_DIM, dtype=np.float32)
        self.dict = {"obs": self.tensor}

    def set_from(self, state, player):
        self.tensor.fill(0)
        # My position
        if player == 0:
            my_r, my_c = state._p0_row, state._p0_col
            opp_r, opp_c = state._p1_row, state._p1_col
        else:
            my_r, my_c = state._p1_row, state._p1_col
            opp_r, opp_c = state._p0_row, state._p0_col

        # my_row one-hot [0:5]
        self.tensor[my_r] = 1.0
        # my_col one-hot [5:10]
        self.tensor[5 + my_c] = 1.0

        # Opponent position [10:20] — P0 always sees, P1 only if close
        dist = abs(my_r - opp_r) + abs(my_c - opp_c)
        can_see = (player == 0) or (dist <= VISIBILITY_RANGE)
        if can_see:
            self.tensor[10 + opp_r] = 1.0
            self.tensor[15 + opp_c] = 1.0

        # Timestep one-hot [20:30]
        t = min(state._step_count, MAX_STEPS - 1)
        self.tensor[20 + t] = 1.0

    def string_from(self, state, player):
        if player == 0:
            return (f"P0@({state._p0_row},{state._p0_col}) "
                    f"sees P1@({state._p1_row},{state._p1_col}) t={state._step_count}")
        else:
            my_r, my_c = state._p1_row, state._p1_col
            opp_r, opp_c = state._p0_row, state._p0_col
            dist = abs(my_r - opp_r) + abs(my_c - opp_c)
            if dist <= VISIBILITY_RANGE:
                return f"P1@({my_r},{my_c}) sees P0@({opp_r},{opp_c}) t={state._step_count}"
            return f"P1@({my_r},{my_c}) P0=? t={state._step_count}"


pyspiel.register_game(_GAME_TYPE, StagHuntGridGame)
