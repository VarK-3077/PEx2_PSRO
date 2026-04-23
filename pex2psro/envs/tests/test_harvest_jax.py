"""Correctness tests for HarvestEnv (JAX-native).

Verifies mechanics port from OpenSpiel C++ harvest.cc. Run with:
    python -m pytest pex2psro/envs/tests/test_harvest_jax.py -v
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pex2psro.envs.harvest_jax import (
    HarvestEnv, HarvestState, HarvestParams,
    DENSE_MAP, SPARSE_MAP,
    WALL, APPLE, EMPTY, NUM_ACTIONS,
    LEFT, FORWARD, RIGHT, BACKWARD, TURN_C, TURN_CC, LASER, NO_OP,
    H, W, VIEW_L, VIEW_W, LASER_STEPS, MAX_GAME_LEN,
    _get_view, _laser_tags, _parse_map,
)


# ----------------------------------------------------------------------
# Static setup
# ----------------------------------------------------------------------

def test_parse_dense_map():
    grid, agent_sp, apple_sp = _parse_map(DENSE_MAP)
    assert grid.shape == (H, W)
    # Corner walls
    assert grid[0, 0] == WALL
    assert grid[H - 1, W - 1] == WALL
    # Interior floor
    assert grid[1, 2] == EMPTY
    # Apple cluster: row 3 should have apples at cols 2-6
    for c in range(2, 7):
        assert grid[3, c] == APPLE
    # Spawn points = 4 (both corners of rows 1 and 5)
    assert agent_sp.shape == (4, 2)
    # Apple points: 3+5+3 = 11
    assert apple_sp.shape == (11, 2)


def test_parse_sparse_map():
    grid, agent_sp, apple_sp = _parse_map(SPARSE_MAP)
    assert grid.shape == (H, W)
    assert agent_sp.shape == (4, 2)
    # Sparse: 3+4+6+4+3 = 20
    assert apple_sp.shape == (20, 2)


def test_reset_places_agents():
    env = HarvestEnv(map_variant="dense")
    _, state = env.reset_env(jax.random.PRNGKey(0), env.default_params)
    grid = np.array(state.grid)
    # Two distinct agent positions on grid
    p0_mask = grid == 0
    p1_mask = grid == 1
    assert p0_mask.sum() == 1
    assert p1_mask.sum() == 1
    (r0,), (c0,) = np.where(p0_mask)
    (r1,), (c1,) = np.where(p1_mask)
    # Must be at spawn points
    spawns = {(1, 1), (1, 7), (5, 1), (5, 7)}
    assert (r0, c0) in spawns
    assert (r1, c1) in spawns
    # agent_r/c must match grid positions
    assert state.agent_r[0] == r0
    assert state.agent_c[0] == c0
    # Lasered = 0
    assert int(state.agent_lasered[0]) == 0
    assert int(state.agent_lasered[1]) == 0
    # Step count starts at 1 (matching C++ currentIteration_)
    assert int(state.step_count) == 1


def test_reset_sparse_places_agents():
    env = HarvestEnv(map_variant="sparse")
    _, state = env.reset_env(jax.random.PRNGKey(0), env.default_params)
    grid = np.array(state.grid)
    # Count apples matches map
    num_apples = int((grid == APPLE).sum())
    assert num_apples == 20


# ----------------------------------------------------------------------
# Direction / movement
# ----------------------------------------------------------------------

def _make_state(env, agent_rcs, agent_dirs, lasered=None,
                apples=None, rng_seed=0):
    """Build a HarvestState with 2 agents at specified locations/dirs.

    agent_rcs: [(r0,c0), (r1,c1)]
    agent_dirs: [d0, d1] in 0..3 (0=right, 1=left, 2=up, 3=down)
    apples: optional list of (r, c) to set as apples; default uses map.
    """
    grid_np = np.array(env._init_grid)
    if apples is not None:
        # Clear all apples first, then set specified
        grid_np[grid_np == APPLE] = EMPTY
        for (r, c) in apples:
            grid_np[r, c] = APPLE
    # Place agents on grid
    grid_np[agent_rcs[0][0], agent_rcs[0][1]] = 0
    grid_np[agent_rcs[1][0], agent_rcs[1][1]] = 1
    lasered = [0, 0] if lasered is None else lasered
    return HarvestState(
        grid=jnp.array(grid_np, dtype=jnp.int32),
        agent_r=jnp.array([agent_rcs[0][0], agent_rcs[1][0]], dtype=jnp.int32),
        agent_c=jnp.array([agent_rcs[0][1], agent_rcs[1][1]], dtype=jnp.int32),
        agent_dir=jnp.array(agent_dirs, dtype=jnp.int32),
        agent_lasered=jnp.array(lasered, dtype=jnp.int32),
        step_count=jnp.int32(1),
        last_reward=jnp.zeros(2, dtype=jnp.float32),
        returns_p0=jnp.float32(0.0),
        returns_p1=jnp.float32(0.0),
        game_over=jnp.bool_(False),
        rng=jax.random.PRNGKey(rng_seed),
        curr_player=jnp.int32(0),
        pending_opp_action=jnp.int32(NO_OP),
    )


def test_forward_right_dir():
    env = HarvestEnv("dense")
    # Place P0 at (2,2) facing right (dir=0), P1 at (5,5) facing up.
    # Use sparse map? Actually dense has empty cells at (2,2)? Let's check.
    # Dense row 2: "W  AAA  W" — (2,2) is space (empty), (2,3)=A
    # (2,1) wall. (2,2) empty. (2,3) apple. (2,6) empty. (2,7) empty.
    s = _make_state(env, [(2, 2), (5, 5)], [0, 2],
                    apples=[(2, 3)])  # single apple in front of P0
    p = env.default_params
    # P0 FORWARD (right from dir=right → (0,+1)): moves (2,2)->(2,3), eats apple.
    # P1 NO_OP.
    s2 = env.apply_joint_action(s, jnp.array([FORWARD, NO_OP]), p)
    assert int(s2.agent_r[0]) == 2
    assert int(s2.agent_c[0]) == 3
    assert float(s2.last_reward[0]) == 1.0
    assert float(s2.returns_p0) == 1.0
    # Grid state: (2,2) empty, (2,3)=0
    assert int(s2.grid[2, 2]) == EMPTY
    assert int(s2.grid[2, 3]) == 0


def test_forward_into_wall_stays():
    env = HarvestEnv("dense")
    # P0 at (1,1) facing up (dir=2) — wall at (0,1)
    s = _make_state(env, [(1, 1), (5, 5)], [2, 2])
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([FORWARD, NO_OP]), p)
    assert int(s2.agent_r[0]) == 1
    assert int(s2.agent_c[0]) == 1


def test_turn_cw():
    env = HarvestEnv("dense")
    # P0 facing right (0) → after TURN_C should face down (3)
    s = _make_state(env, [(3, 4), (5, 5)], [0, 2],
                    apples=[])
    # Need at least 1 apple for game to not terminate immediately. Put one far.
    s = s.replace(grid=s.grid.at[5, 7].set(APPLE))
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([TURN_C, NO_OP]), p)
    assert int(s2.agent_dir[0]) == 3  # right → down
    # Location unchanged
    assert int(s2.agent_r[0]) == 3
    assert int(s2.agent_c[0]) == 4


def test_turn_ccw():
    env = HarvestEnv("dense")
    s = _make_state(env, [(3, 4), (5, 5)], [0, 2])
    s = s.replace(grid=s.grid.at[5, 7].set(APPLE))
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([TURN_CC, NO_OP]), p)
    assert int(s2.agent_dir[0]) == 2  # right → up


def test_agent_collision_both_stay():
    env = HarvestEnv("dense")
    # P0 at (2,4) facing right, P1 at (2,6) facing left
    # Both FORWARD: both want to go to (2,5). Both should stay.
    # Place sole apple away so game doesn't end
    s = _make_state(env, [(2, 4), (2, 6)], [0, 1], apples=[(5, 3)])
    # ensure (2,5) exists in cluster as apple; clear it for clean collision test
    s = s.replace(grid=s.grid.at[2, 5].set(EMPTY))
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([FORWARD, FORWARD]), p)
    assert int(s2.agent_r[0]) == 2 and int(s2.agent_c[0]) == 4
    assert int(s2.agent_r[1]) == 2 and int(s2.agent_c[1]) == 6
    assert float(s2.last_reward[0]) == 0.0
    assert float(s2.last_reward[1]) == 0.0


# ----------------------------------------------------------------------
# Laser mechanics
# ----------------------------------------------------------------------

def test_laser_tags_opponent():
    env = HarvestEnv("dense")
    # P0 at (3,2) facing right; P1 at (3,5). Clear line. P0 fires laser.
    s = _make_state(env, [(3, 2), (3, 5)], [0, 1], apples=[(5, 5)])
    # Clear any apples between them
    for c in range(3, 5):
        s = s.replace(grid=s.grid.at[3, c].set(EMPTY))
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([LASER, NO_OP]), p)
    assert int(s2.agent_lasered[1]) == LASER_STEPS - 1  # after decrement
    # P1 cell should be cleared from grid (they're displaced)
    assert int(s2.grid[3, 5]) != 1


def test_laser_blocked_by_wall():
    env = HarvestEnv("dense")
    # P0 at (3,2) facing left — wall at (3,0). P1 at (3,5) behind wall.
    # Actually laser goes FORWARD from agent; dir=left → laser goes left.
    # Place P1 far, but laser can't reach through wall.
    s = _make_state(env, [(3, 2), (5, 5)], [1, 2])  # P0 facing left
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([LASER, NO_OP]), p)
    # P1 not tagged (wall at (3,0) blocks; also P1 not in the forward view)
    assert int(s2.agent_lasered[1]) == 0


def test_mutual_laser_no_one_tagged():
    env = HarvestEnv("dense")
    # Both in line of sight, both fire. C++ edge case:
    # playersAffectedByLasers.size() == numPlayers → skip apply.
    s = _make_state(env, [(3, 2), (3, 6)], [0, 1], apples=[(5, 5)])
    for c in range(3, 6):
        s = s.replace(grid=s.grid.at[3, c].set(EMPTY))
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([LASER, LASER]), p)
    # Neither should be lasered
    assert int(s2.agent_lasered[0]) == 0
    assert int(s2.agent_lasered[1]) == 0


def test_laser_respawn_after_25_steps():
    env = HarvestEnv("dense")
    # Set P1 lasered with counter=1 (about to respawn this step).
    s = _make_state(env, [(3, 2), (3, 5)], [0, 1],
                    lasered=[0, 1], apples=[(5, 5)])
    # P1 not on grid (lasered). Remove from grid.
    s = s.replace(grid=s.grid.at[3, 5].set(EMPTY))
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([NO_OP, NO_OP]), p)
    # P1 should now be respawned: lasered=0, placed at a spawn point
    assert int(s2.agent_lasered[1]) == 0
    spawns = {(1, 1), (1, 7), (5, 1), (5, 7)}
    assert (int(s2.agent_r[1]), int(s2.agent_c[1])) in spawns
    # Grid should have P1 at new location
    grid_np = np.array(s2.grid)
    assert (grid_np == 1).sum() == 1


# ----------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------

def test_obs_dim_and_channels():
    env = HarvestEnv("dense")
    _, state = env.reset_env(jax.random.PRNGKey(0), env.default_params)
    obs = env.get_obs_for_player(state, 0)
    assert obs.shape == (4 * VIEW_W * VIEW_L,)
    # Lasered agent → all ones
    s_laser = state.replace(
        agent_lasered=state.agent_lasered.at[0].set(10))
    obs_laser = env.get_obs_for_player(s_laser, 0)
    assert bool(jnp.all(obs_laser == 1.0))


def test_obs_agent_channel_sign():
    env = HarvestEnv("dense")
    # P0 facing down, P1 right in front
    s = _make_state(env, [(2, 4), (3, 4)], [3, 2], apples=[(5, 5)])
    obs = env.get_obs_for_player(s, 0)
    # Channel 3 = agent. Shape unrolled (VIEW_L*VIEW_W) per channel.
    ch_agent = obs[3 * VIEW_L * VIEW_W:]
    # Check at least one -1 somewhere (opponent in view)
    assert (ch_agent < 0).any()


def test_view_rotation_matches_direction():
    env = HarvestEnv("dense")
    # Place P0 facing right (dir=0), wall to the right of P0 at view limit
    # At (3, 3) facing right, view[0, 1] (row=0, middle col) = (3, 3) self.
    # view[6, 1] = (3, 9) — out of bounds (W=9, valid 0..8).
    s = _make_state(env, [(3, 3), (5, 5)], [0, 2], apples=[(5, 6)])
    view = np.array(_get_view(s.grid, s.agent_r[0], s.agent_c[0],
                              s.agent_dir[0]))
    assert view.shape == (VIEW_L, VIEW_W)
    # Self at (row=0, col=middle=1)
    assert view[0, 1] == 0


# ----------------------------------------------------------------------
# Apple respawn
# ----------------------------------------------------------------------

def test_apple_spawn_prob_zero_no_neighbors():
    env = HarvestEnv("dense")
    # Set grid with zero apples, P0/P1 somewhere harmless
    grid_np = np.array(env._init_grid)
    grid_np[grid_np == APPLE] = EMPTY
    # Place one apple so game doesn't end on step 1 reaching terminal check
    # Actually: terminal is checked on apples_gone = all apple_spawn cells non-apple.
    # With zero apples, game_over will be true after step. Skip that concern,
    # test only spawn probability.
    grid_np[1, 1] = 0
    grid_np[5, 7] = 1
    s = HarvestState(
        grid=jnp.array(grid_np, dtype=jnp.int32),
        agent_r=jnp.array([1, 5], dtype=jnp.int32),
        agent_c=jnp.array([1, 7], dtype=jnp.int32),
        agent_dir=jnp.array([0, 2], dtype=jnp.int32),
        agent_lasered=jnp.zeros(2, dtype=jnp.int32),
        step_count=jnp.int32(1),
        last_reward=jnp.zeros(2, dtype=jnp.float32),
        returns_p0=jnp.float32(0.0),
        returns_p1=jnp.float32(0.0),
        game_over=jnp.bool_(False),
        rng=jax.random.PRNGKey(0),
        curr_player=jnp.int32(0),
        pending_opp_action=jnp.int32(NO_OP),
    )
    p = env.default_params
    # One step: apple spawn with 0 neighbors → 0% prob. No apples should appear.
    s2 = env.apply_joint_action(s, jnp.array([NO_OP, NO_OP]), p)
    assert int((s2.grid == APPLE).sum()) == 0


def test_termination_apples_gone():
    env = HarvestEnv("dense")
    grid_np = np.array(env._init_grid)
    grid_np[grid_np == APPLE] = EMPTY
    grid_np[1, 1] = 0
    grid_np[5, 7] = 1
    s = HarvestState(
        grid=jnp.array(grid_np, dtype=jnp.int32),
        agent_r=jnp.array([1, 5], dtype=jnp.int32),
        agent_c=jnp.array([1, 7], dtype=jnp.int32),
        agent_dir=jnp.array([0, 2], dtype=jnp.int32),
        agent_lasered=jnp.zeros(2, dtype=jnp.int32),
        step_count=jnp.int32(1),
        last_reward=jnp.zeros(2, dtype=jnp.float32),
        returns_p0=jnp.float32(0.0),
        returns_p1=jnp.float32(0.0),
        game_over=jnp.bool_(False),
        rng=jax.random.PRNGKey(0),
        curr_player=jnp.int32(0),
        pending_opp_action=jnp.int32(NO_OP),
    )
    p = env.default_params
    s2 = env.apply_joint_action(s, jnp.array([NO_OP, NO_OP]), p)
    assert bool(s2.game_over)


# ----------------------------------------------------------------------
# Legal actions
# ----------------------------------------------------------------------

def test_legal_mask_normal():
    env = HarvestEnv("dense")
    _, state = env.reset_env(jax.random.PRNGKey(0), env.default_params)
    mask = env.legal_action_mask_for_player(state, 0)
    assert mask.shape == (NUM_ACTIONS,)
    assert bool(jnp.all(mask == 1.0))


def test_legal_mask_lasered_noop_only():
    env = HarvestEnv("dense")
    _, state = env.reset_env(jax.random.PRNGKey(0), env.default_params)
    s = state.replace(agent_lasered=jnp.array([10, 0], dtype=jnp.int32))
    mask = env.legal_action_mask_for_player(s, 0)
    # Only NO_OP legal
    expected = np.zeros(NUM_ACTIONS, dtype=np.float32)
    expected[NO_OP] = 1.0
    np.testing.assert_array_equal(np.array(mask), expected)


# ----------------------------------------------------------------------
# JIT / vmap
# ----------------------------------------------------------------------

def test_jit_compile_step():
    env = HarvestEnv("dense")
    p = env.default_params
    _, state = env.reset_env(jax.random.PRNGKey(0), p)
    jit_step = jax.jit(env.apply_joint_action)
    s2 = jit_step(state, jnp.array([NO_OP, NO_OP]), p)
    assert s2.grid.shape == (H, W)


def test_vmap_over_batch():
    env = HarvestEnv("dense")
    p = env.default_params
    keys = jax.random.split(jax.random.PRNGKey(0), 8)
    _, states = jax.vmap(env.reset_env, in_axes=(0, None))(keys, p)
    actions = jnp.tile(jnp.array([NO_OP, NO_OP]), (8, 1))
    new_states = jax.vmap(env.apply_joint_action, in_axes=(0, 0, None))(
        states, actions, p)
    assert new_states.grid.shape == (8, H, W)


def test_episode_can_run_many_steps():
    """Run a full episode (NO_OP both) — should reach MAX_GAME_LEN or apples-gone."""
    env = HarvestEnv("dense")
    p = env.default_params
    _, state = env.reset_env(jax.random.PRNGKey(42), p)

    @jax.jit
    def step(s):
        return env.apply_joint_action(s, jnp.array([NO_OP, NO_OP]), p)

    steps = 0
    while not bool(state.game_over) and steps < MAX_GAME_LEN + 5:
        state = step(state)
        steps += 1
    assert bool(state.game_over)
    # Either hit the step cap or ate no apples and fell through
    assert steps <= MAX_GAME_LEN + 1


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
