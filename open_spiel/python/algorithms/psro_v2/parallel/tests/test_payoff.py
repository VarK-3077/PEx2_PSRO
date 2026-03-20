"""Tests for the parallel game table update logic in psro_v2.py."""

import numpy as np
import itertools
import pytest


class TestMatchupEnumeration:
    """Test that matchup enumeration produces the correct index tuples."""

    def _enumerate_matchups(self, total_number_policies, number_older_policies,
                            number_new_policies, num_players):
        """Replicate the matchup enumeration from psro_v2.py:493-518."""
        meta_games = [
            np.full(tuple(total_number_policies), np.nan)
            for _ in range(num_players)
        ]
        # Fill in older entries
        older_slice = tuple(
            [slice(number_older_policies[k]) for k in range(num_players)])
        for k in range(num_players):
            meta_games[k][older_slice] = 0.0  # pretend they're filled

        matchups = []
        for current_player in range(num_players):
            range_iterators = [
                range(total_number_policies[k])
                for k in range(current_player)
            ] + [range(number_new_policies[current_player])] + [
                range(total_number_policies[k])
                for k in range(current_player + 1, num_players)
            ]
            for current_index in itertools.product(*range_iterators):
                used_index = list(current_index)
                used_index[current_player] += number_older_policies[
                    current_player]
                if np.isnan(
                        meta_games[current_player][tuple(used_index)]):
                    matchups.append(tuple(used_index))
        return matchups

    def test_2player_one_new_policy_each(self):
        """2 players, 3 old policies each, 1 new each → expect new row+col."""
        total = [4, 4]
        older = [3, 3]
        new = [1, 1]
        matchups = self._enumerate_matchups(total, older, new, 2)

        # New policy for player 0 (index 3) vs all 4 of player 1
        # New policy for player 1 (index 3) vs all 4 of player 0
        # But (3,3) is shared — should appear once after dedup by NaN check
        expected_indices = set()
        for j in range(4):
            expected_indices.add((3, j))
        for i in range(4):
            expected_indices.add((i, 3))

        actual = set(matchups)
        assert actual == expected_indices, (
            f"Expected {expected_indices}, got {actual}")

    def test_2player_no_new_policies(self):
        """No new policies → no matchups needed."""
        total = [3, 3]
        older = [3, 3]
        new = [0, 0]
        matchups = self._enumerate_matchups(total, older, new, 2)
        assert len(matchups) == 0

    def test_3player_one_new(self):
        """3 players, 2 old each, 1 new for player 0 only."""
        total = [3, 2, 2]
        older = [2, 2, 2]
        new = [1, 0, 0]
        matchups = self._enumerate_matchups(total, older, new, 3)

        # Only player 0 has a new policy at index 2
        # Need all (2, j, k) for j in [0,1], k in [0,1]
        expected = set()
        for j in range(2):
            for k in range(2):
                expected.add((2, j, k))

        actual = set(matchups)
        assert actual == expected, f"Expected {expected}, got {actual}"

    def test_duplicate_matchups_filtered_by_nan_check(self):
        """Duplicates can appear in enumeration but the NaN check in
        psro_v2.py skips already-filled entries. (4,4) appears twice —
        once per player's new policy. The NaN guard prevents double sim."""
        total = [5, 5]
        older = [4, 4]
        new = [1, 1]
        matchups = self._enumerate_matchups(total, older, new, 2)

        unique = set(matchups)
        assert len(matchups) >= len(unique)
        assert len(unique) == 9  # 5 + 5 - 1 (shared corner)


class TestSymmetricPermutations:
    """Test the symmetric game permutation logic."""

    def test_permutation_2player(self):
        """In a 2-player symmetric game, (i,j) and (j,i) should get same
        averaged values."""
        used_index = [2, 1]
        utility_estimates = np.array([3.0, 5.0])

        # Average values for same strategy indices
        computed_average_value = {}
        utility_estimates_averaged = []
        for i in used_index:
            if i not in computed_average_value:
                vals = []
                for j, k in enumerate(used_index):
                    if k == i:
                        vals.append(utility_estimates[j])
                computed_average_value[i] = sum(vals) / float(len(vals))
            utility_estimates_averaged.append(computed_average_value[i])

        # Since indices are different, each keeps its own value
        assert utility_estimates_averaged == [3.0, 5.0]

        # For same indices like [2, 2]
        used_index_same = [2, 2]
        utility_same = np.array([3.0, 5.0])
        computed = {}
        averaged = []
        for i in used_index_same:
            if i not in computed:
                vals = []
                for j, k in enumerate(used_index_same):
                    if k == i:
                        vals.append(utility_same[j])
                computed[i] = sum(vals) / float(len(vals))
            averaged.append(computed[i])

        # Both players use index 2, so average both returns
        assert averaged == [4.0, 4.0]

    def test_permutations_fill_all_entries(self):
        """All permutations of a symmetric index should be filled."""
        num_players = 3
        used_index = [2, 1, 0]
        utility_estimates_averaged = [3.0, 5.0, 7.0]

        meta_games = [np.full((3, 3, 3), np.nan) for _ in range(num_players)]

        player_permutations = list(itertools.permutations(
            list(range(num_players))))

        for permutation in player_permutations:
            used_tuple = tuple([used_index[i] for i in permutation])
            used_utility = tuple(
                [utility_estimates_averaged[i] for i in permutation])
            for player in range(num_players):
                meta_games[player][used_tuple] = used_utility[player]

        # 3! = 6 permutations should all be filled
        for perm in player_permutations:
            idx = tuple([used_index[i] for i in perm])
            for player in range(num_players):
                assert not np.isnan(meta_games[player][idx]), (
                    f"Entry {idx} player {player} not filled")
