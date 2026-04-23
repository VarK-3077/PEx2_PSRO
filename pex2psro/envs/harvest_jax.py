"""JAX-native Harvest environment (gymnax-compatible).

Faithful 1:1 port of OpenSpiel C++ harvest game
(open_spiel/games/harvest.cc). Simultaneous 2-player grid-world social
dilemma (Gathering). Supports Dense and Sparse map variants.

Key design:
  - Static shapes; all arrays fixed-size for JIT/vmap.
  - RNG carried inside state (PRNGKey).
  - `apply_joint_action(state, [a0, a1], params)` is the simultaneous
    transition; `apply_action(state, a, params)` is a single-action
    interface that uses `state.pending_opp_action` (for wrapper compat).
  - `is_simultaneous_multistep = True` signals the oracle to use
    `SimultaneousSAWrapper` instead of `SingleAgentWrapper`.

Matches: open_spiel/games/harvest.cc (DoApplyActions, LaserAction,
getAgentObservations, SpawnApples, HarvestObserver::WriteTensor).
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

import gymnax.environments.spaces as spaces
from gymnax.environments.environment import Environment, EnvParams


# ============================================================================
# Constants — match harvest.h
# ============================================================================

H = 7
W = 9
VIEW_L = 7
VIEW_W = 3
APPLE_RADIUS = 2
LASER_STEPS = 25
MAX_GAME_LEN = 1000
APPLE_REWARD = 1.0
NUM_PLAYERS = 2
NUM_ACTIONS = 8

# Cell encoding (int32)
EMPTY = -1
APPLE = -2
WALL = -3

# Actions
LEFT = 0
FORWARD = 1
RIGHT = 2
BACKWARD = 3
TURN_C = 4
TURN_CC = 5
LASER = 6
NO_OP = 7

# Direction indices: 0=right, 1=left, 2=up, 3=down (matches C++ allDirections_)
DIR_DR = jnp.array([0, 0, -1, 1], dtype=jnp.int32)
DIR_DC = jnp.array([1, -1, 0, 0], dtype=jnp.int32)

# Clockwise / counter-clockwise transitions on dir_idx
# C++ cTransition_: down->left, left->up, up->right, right->down
C_NEXT = jnp.array([3, 2, 0, 1], dtype=jnp.int32)   # dir 0->3, 1->2, 2->0, 3->1
# C++ ccTransition_: down->right, right->up, up->left, left->down
CC_NEXT = jnp.array([2, 3, 1, 0], dtype=jnp.int32)  # dir 0->2, 1->3, 2->1, 3->0

# Action-delta LUT indexed by (dir_idx, action) — matches C++ changeInPosition_
# Rows: dir 0=right, 1=left, 2=up, 3=down
# Cols: action 0=LEFT, 1=FORWARD, 2=RIGHT, 3=BACKWARD, 4-7 = no move
MOVE_DR = jnp.array([
    [-1,  0,  1,  0, 0, 0, 0, 0],   # dir=right: L=up, F=right(0), R=down, B=left(0)
    [ 1,  0, -1,  0, 0, 0, 0, 0],   # dir=left
    [ 0, -1,  0,  1, 0, 0, 0, 0],   # dir=up
    [ 0,  1,  0, -1, 0, 0, 0, 0],   # dir=down
], dtype=jnp.int32)
MOVE_DC = jnp.array([
    [ 0,  1,  0, -1, 0, 0, 0, 0],   # dir=right
    [ 0, -1,  0,  1, 0, 0, 0, 0],   # dir=left
    [-1,  0,  1,  0, 0, 0, 0, 0],   # dir=up
    [ 1,  0, -1,  0, 0, 0, 0, 0],   # dir=down
], dtype=jnp.int32)

# Horizontal (perpendicular) direction for view rotation — C++ getHorizontalDirections
# dir=right/left: horiz = (1, 0); dir=up/down: horiz = (0, 1)
HORIZ_DR = jnp.array([1, 1, 0, 0], dtype=jnp.int32)
HORIZ_DC = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
# horizontalSwitch: +1 if dir in {down(3), left(1)} else -1
HSWITCH = jnp.array([-1, 1, -1, 1], dtype=jnp.int32)

# Apple spawn probs by nearby-apple count (clipped to 3)
SPAWN_PROBS = jnp.array([0.0, 0.005, 0.02, 0.05], dtype=jnp.float32)

# Apple-check neighborhood: offsets (j, k) with sqrt(j^2+k^2) <= 2
# Order matches C++ appleCheck construction (j outer, k inner, both -2..2)
_APPLE_CHECK_LIST = []
for j in range(-APPLE_RADIUS, APPLE_RADIUS + 1):
    for k in range(-APPLE_RADIUS, APPLE_RADIUS + 1):
        if (j * j + k * k) ** 0.5 <= APPLE_RADIUS:
            _APPLE_CHECK_LIST.append((j, k))
APPLE_CHECK_OFFSETS = jnp.array(_APPLE_CHECK_LIST, dtype=jnp.int32)  # (13, 2)


# ============================================================================
# Map definitions
# ============================================================================

DENSE_MAP = [
    "WWWWWWWWW",
    "WP     PW",
    "W  AAA  W",
    "W AAAAA W",
    "W  AAA  W",
    "WP     PW",
    "WWWWWWWWW",
]

SPARSE_MAP = [
    "WWWWWWWWW",
    "WPAA A PW",
    "W A A AAW",
    "WAAA AAAW",
    "WAA A A W",
    "WP A AAPW",
    "WWWWWWWWW",
]


def _parse_map(map_rows):
    """Return (initial_grid, agent_spawn_rc, apple_spawn_rc) for a map."""
    assert len(map_rows) == H
    assert all(len(r) == W for r in map_rows)
    grid = np.full((H, W), EMPTY, dtype=np.int32)
    agent_spawns = []
    apple_spawns = []
    for r, row in enumerate(map_rows):
        for c, ch in enumerate(row):
            if ch == "W":
                grid[r, c] = WALL
            elif ch == "A":
                grid[r, c] = APPLE
                apple_spawns.append((r, c))
            elif ch == "P":
                agent_spawns.append((r, c))
            # else ' ' -> empty
    return (jnp.array(grid, dtype=jnp.int32),
            jnp.array(agent_spawns, dtype=jnp.int32),
            jnp.array(apple_spawns, dtype=jnp.int32))


# ============================================================================
# State and Params
# ============================================================================

@struct.dataclass
class HarvestState:
    grid: jnp.ndarray        # (H, W) int32
    agent_r: jnp.ndarray     # (2,) int32
    agent_c: jnp.ndarray     # (2,) int32
    agent_dir: jnp.ndarray   # (2,) int32  — dir_idx 0..3
    agent_lasered: jnp.ndarray  # (2,) int32
    step_count: jnp.int32
    last_reward: jnp.ndarray  # (2,) float32
    returns_p0: jnp.float32
    returns_p1: jnp.float32
    game_over: jnp.bool_
    rng: jnp.ndarray          # PRNGKey
    curr_player: jnp.int32    # whose obs to return (set by wrapper)
    pending_opp_action: jnp.int32  # prefetched opponent action for single-action interface


@struct.dataclass
class HarvestParams(EnvParams):
    max_steps_in_episode: int = MAX_GAME_LEN
    max_game_length: int = MAX_GAME_LEN


# ============================================================================
# Helpers
# ============================================================================

def _get_view(grid, agent_r, agent_c, dir_idx):
    """Return (VIEW_L, VIEW_W) int32 view from agent's perspective.

    Port of harvest.cc:354-450 (getAgentObservations).
    """
    dr = DIR_DR[dir_idx]
    dc = DIR_DC[dir_idx]
    horiz_r = HORIZ_DR[dir_idx]
    horiz_c = HORIZ_DC[dir_idx]
    hswitch = HSWITCH[dir_idx]

    middle_col = VIEW_W // 2  # = 1
    rows = jnp.arange(VIEW_L, dtype=jnp.int32)
    cols = jnp.arange(VIEW_W, dtype=jnp.int32)

    # row_offs: middle location at each row = agent_loc + row*dir
    # cell position = middle + (col - middle_col) * horiz * hswitch
    from_agent = cols - middle_col  # (VIEW_W,)

    # (VIEW_L, VIEW_W)
    xg = (agent_r
          + rows[:, None] * dr
          + from_agent[None, :] * horiz_r * hswitch)
    yg = (agent_c
          + rows[:, None] * dc
          + from_agent[None, :] * horiz_c * hswitch)

    in_bounds = (xg >= 0) & (xg < H) & (yg >= 0) & (yg < W)
    safe_x = jnp.clip(xg, 0, H - 1)
    safe_y = jnp.clip(yg, 0, W - 1)
    cells = grid[safe_x, safe_y]
    return jnp.where(in_bounds, cells, jnp.int32(EMPTY))


def _laser_tags(grid, agent_r, agent_c, dir_idx, player):
    """Return (2,) int mask: tagged[i]=1 if laser from `player` hits agent i.

    Port of harvest.cc:689-715 (LaserAction).
    """
    obs = _get_view(grid, agent_r, agent_c, dir_idx)  # (VIEW_L, VIEW_W)
    is_agent = (obs >= 0) & (obs != player)
    is_wall = (obs == WALL)
    is_block = is_agent | is_wall
    # cumsum along rows (axis=0) per column; first block has cum==1
    cum = jnp.cumsum(is_block.astype(jnp.int32), axis=0)
    first_block = is_block & (cum == 1)
    hits = jnp.where(first_block & is_agent, obs, jnp.int32(-1))
    tagged_0 = jnp.any(hits == 0)
    tagged_1 = jnp.any(hits == 1)
    return jnp.stack([tagged_0.astype(jnp.int32),
                      tagged_1.astype(jnp.int32)])


def _pick_spawn(grid, agent_spawn_rc, key):
    """Pick a uniform-random valid (empty) spawn point index.

    Returns (r, c) of chosen spawn location.
    """
    cells = grid[agent_spawn_rc[:, 0], agent_spawn_rc[:, 1]]
    valid = (cells == EMPTY).astype(jnp.float32)
    # Uniform over valid indices via masked categorical
    logits = jnp.where(valid > 0, 0.0, -1e9)
    idx = jax.random.categorical(key, logits)
    return agent_spawn_rc[idx, 0], agent_spawn_rc[idx, 1]


def _spawn_apples(grid, rng, apple_spawn_rc):
    """Apply apple-respawn rule to each spawn cell.

    Port of harvest.cc:717-745 (SpawnApples).
    """
    def body(carry, sp):
        grid, rng = carry
        r, c = sp[0], sp[1]
        is_empty = grid[r, c] == EMPTY
        nr = r + APPLE_CHECK_OFFSETS[:, 0]
        nc = c + APPLE_CHECK_OFFSETS[:, 1]
        in_b = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
        safe_r = jnp.clip(nr, 0, H - 1)
        safe_c = jnp.clip(nc, 0, W - 1)
        cells = grid[safe_r, safe_c]
        is_ap = (cells == APPLE) & in_b
        count = jnp.sum(is_ap.astype(jnp.int32))
        count_clip = jnp.minimum(count, 3)
        prob = SPAWN_PROBS[count_clip]
        rng, k = jax.random.split(rng)
        u = jax.random.uniform(k)
        spawn = is_empty & (u < prob)
        new_val = jnp.where(spawn, jnp.int32(APPLE), grid[r, c])
        new_grid = grid.at[r, c].set(new_val)
        return (new_grid, rng), None

    (new_grid, new_rng), _ = jax.lax.scan(body, (grid, rng), apple_spawn_rc)
    return new_grid, new_rng


# ============================================================================
# Environment
# ============================================================================

class HarvestEnv(Environment[HarvestState, HarvestParams]):
    """JAX-native 2-player Harvest (Gathering) game.

    Simultaneous 2-player social dilemma on a 7x9 grid. Players collect
    apples (+1), can fire a laser to disable the opponent for 25 steps.
    Apples respawn stochastically based on local density.

    Variants:
      - "dense": apples clustered in center 5x3 block (default)
      - "sparse": apples scattered across map

    Attributes:
      is_simultaneous_multistep: True — oracle uses SimultaneousSAWrapper.
    """

    is_simultaneous_multistep = True

    def __init__(self, map_variant: str = "dense"):
        super().__init__()
        self._map_variant = map_variant
        map_rows = {"dense": DENSE_MAP, "sparse": SPARSE_MAP}[map_variant]
        self._init_grid, self._agent_spawn_rc, self._apple_spawn_rc = (
            _parse_map(map_rows))
        self._num_agent_spawns = int(self._agent_spawn_rc.shape[0])
        self._num_apple_spawns = int(self._apple_spawn_rc.shape[0])
        # JIT-cache core transitions for fast single-state calls (pyspiel path)
        self._apply_joint_jit = jax.jit(self.apply_joint_action)
        self._reset_jit = jax.jit(self.reset_env)
        self._obs_for_player_jit = jax.jit(self.get_obs_for_player, static_argnums=(1,))
        self._info_state_jit = jax.jit(self.get_info_state, static_argnums=(1,))

    @property
    def default_params(self) -> HarvestParams:
        return HarvestParams()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset_env(self, key, params):
        grid = self._init_grid
        rng = key

        # Place agent 0
        rng, k0_spawn, k0_dir = jax.random.split(rng, 3)
        r0, c0 = _pick_spawn(grid, self._agent_spawn_rc, k0_spawn)
        grid = grid.at[r0, c0].set(jnp.int32(0))
        d0 = jax.random.randint(k0_dir, (), 0, 4)

        # Place agent 1
        rng, k1_spawn, k1_dir = jax.random.split(rng, 3)
        r1, c1 = _pick_spawn(grid, self._agent_spawn_rc, k1_spawn)
        grid = grid.at[r1, c1].set(jnp.int32(1))
        d1 = jax.random.randint(k1_dir, (), 0, 4)

        state = HarvestState(
            grid=grid,
            agent_r=jnp.stack([r0, r1]).astype(jnp.int32),
            agent_c=jnp.stack([c0, c1]).astype(jnp.int32),
            agent_dir=jnp.stack([d0, d1]).astype(jnp.int32),
            agent_lasered=jnp.zeros(2, dtype=jnp.int32),
            step_count=jnp.int32(1),
            last_reward=jnp.zeros(2, dtype=jnp.float32),
            returns_p0=jnp.float32(0.0),
            returns_p1=jnp.float32(0.0),
            game_over=jnp.bool_(False),
            rng=rng,
            curr_player=jnp.int32(0),
            pending_opp_action=jnp.int32(NO_OP),
        )
        obs = self.get_obs(state, params)
        return obs, state

    # ------------------------------------------------------------------
    # Simultaneous joint step (core transition)
    # ------------------------------------------------------------------
    def apply_joint_action(self, state, actions, params):
        """Apply simultaneous joint actions. `actions` is (2,) int32.

        Port of harvest.cc:502-687 (DoApplyActions).
        """
        actions = jnp.asarray(actions, dtype=jnp.int32)
        grid = state.grid
        old_lasered = state.agent_lasered  # (2,)
        old_dir = state.agent_dir
        agent_r = state.agent_r
        agent_c = state.agent_c

        # --- Step 1: update directions (turn actions) ---
        def update_dir(a, d):
            d = jnp.where(a == TURN_C, C_NEXT[d],
                jnp.where(a == TURN_CC, CC_NEXT[d], d))
            return d
        # Lasered players keep their direction (action forced to NO_OP anyway)
        active = old_lasered == 0
        new_dir = jnp.where(active,
                            jax.vmap(update_dir)(actions, old_dir),
                            old_dir)

        # --- Step 2: compute intended positions + laser tags per player ---
        def intended_for(i, a, d, r, c, lasered, g):
            # If lasered: stay put.
            # If action is move (<=3): try delta; wall → stay.
            # Else (TURN/LASER/NO_OP): stay.
            is_move = (a <= 3) & (lasered == 0)
            dr = MOVE_DR[d, a]
            dc = MOVE_DC[d, a]
            nr = r + jnp.where(is_move, dr, 0)
            nc = c + jnp.where(is_move, dc, 0)
            nr = jnp.clip(nr, 0, H - 1)
            nc = jnp.clip(nc, 0, W - 1)
            hits_wall = g[nr, nc] == WALL
            nr = jnp.where(hits_wall, r, nr)
            nc = jnp.where(hits_wall, c, nc)
            return nr, nc

        ir0, ic0 = intended_for(0, actions[0], new_dir[0],
                                 agent_r[0], agent_c[0], old_lasered[0], grid)
        ir1, ic1 = intended_for(1, actions[1], new_dir[1],
                                 agent_r[1], agent_c[1], old_lasered[1], grid)
        intended_r = jnp.stack([ir0, ir1])
        intended_c = jnp.stack([ic0, ic1])

        # Laser tags (use OLD direction for player's laser? No — C++ updates
        # agentDirections_ before LaserAction is called on TURN actions, but
        # LASER doesn't update direction. Since a player can either turn XOR
        # laser (not both same step), it's equivalent to use new_dir for laser.)
        fires_laser_0 = (actions[0] == LASER) & (old_lasered[0] == 0)
        fires_laser_1 = (actions[1] == LASER) & (old_lasered[1] == 0)
        tags_from_0 = jnp.where(
            fires_laser_0,
            _laser_tags(grid, agent_r[0], agent_c[0], new_dir[0], 0),
            jnp.zeros(2, dtype=jnp.int32))
        tags_from_1 = jnp.where(
            fires_laser_1,
            _laser_tags(grid, agent_r[1], agent_c[1], new_dir[1], 1),
            jnp.zeros(2, dtype=jnp.int32))
        # A player targets someone other than self (tags_from_i[i]=0 already
        # since _laser_tags excludes self). Union:
        tagged = ((tags_from_0 | tags_from_1) > 0).astype(jnp.int32)

        # --- Step 3: clear grid of active (non-old-lasered) agents ---
        # For each player i: if old_lasered[i]==0, set grid[agent_r[i], agent_c[i]] = EMPTY
        def clear_agent(g, i):
            cond = old_lasered[i] == 0
            new_val = jnp.where(cond, jnp.int32(EMPTY), g[agent_r[i], agent_c[i]])
            return g.at[agent_r[i], agent_c[i]].set(new_val)
        grid = clear_agent(grid, 0)
        grid = clear_agent(grid, 1)

        # --- Step 4: apply laser tags ---
        # C++ edge case: only apply if |affected| < numPlayers (i.e., not everyone tagged).
        num_tagged = jnp.sum(tagged)
        apply_laser = num_tagged < NUM_PLAYERS
        # New lasered counter: if tagged AND not already lasered AND apply_laser → set to LASER_STEPS
        newly_lasered = tagged & (old_lasered == 0) & apply_laser.astype(jnp.int32)
        # mid_lasered reflects the state right after laser effect, before movement:
        mid_lasered = jnp.where(newly_lasered > 0,
                                jnp.int32(LASER_STEPS),
                                old_lasered)

        # --- Step 5: resolve movement per player (sequential order 0 then 1) ---
        # Collision: if intended cells coincide and both players are active → both stay.
        # "Active" here = mid_lasered == 0 (agent is still on grid).
        both_active = (mid_lasered[0] == 0) & (mid_lasered[1] == 0)
        collide = both_active & (intended_r[0] == intended_r[1]) & (intended_c[0] == intended_c[1])

        def resolve_player(g, i, ir, ic, r_prev, c_prev, mid_las):
            active_i = mid_las == 0
            # If collision: stay at prev. Else: move to intended.
            final_r = jnp.where(collide | ~active_i, r_prev, ir)
            final_c = jnp.where(collide | ~active_i, c_prev, ic)
            # Apple reward if moved into apple cell and no collision.
            cell_before = g[final_r, final_c]
            got_apple = active_i & ~collide & (cell_before == APPLE) & (
                (final_r != r_prev) | (final_c != c_prev))
            reward_i = jnp.where(got_apple, jnp.float32(APPLE_REWARD), jnp.float32(0.0))
            # Write agent to grid only if active (mid_las == 0)
            new_cell = jnp.where(active_i, jnp.int32(i), g[final_r, final_c])
            g = g.at[final_r, final_c].set(new_cell)
            return g, final_r, final_c, reward_i

        grid, fr0, fc0, rw0 = resolve_player(
            grid, 0, intended_r[0], intended_c[0],
            agent_r[0], agent_c[0], mid_lasered[0])
        grid, fr1, fc1, rw1 = resolve_player(
            grid, 1, intended_r[1], intended_c[1],
            agent_r[1], agent_c[1], mid_lasered[1])
        final_r = jnp.stack([fr0, fr1])
        final_c = jnp.stack([fc0, fc1])
        last_reward = jnp.stack([rw0, rw1])

        # --- Step 6: respawn agents where mid_lasered == 1 (about to wake up) ---
        rng = state.rng

        def maybe_respawn(g, i, rng, r_prev, c_prev, dir_prev, mid_las):
            need_respawn = mid_las == 1
            rng, k_sp, k_dir = jax.random.split(rng, 3)
            # Pick spawn from valid empty spawn points
            new_r, new_c = _pick_spawn(g, self._agent_spawn_rc, k_sp)
            new_d = jax.random.randint(k_dir, (), 0, 4)
            # Only apply if needed
            out_r = jnp.where(need_respawn, new_r, r_prev)
            out_c = jnp.where(need_respawn, new_c, c_prev)
            out_d = jnp.where(need_respawn, new_d, dir_prev)
            # Write to grid only if respawning
            new_cell = jnp.where(need_respawn, jnp.int32(i), g[out_r, out_c])
            g = g.at[out_r, out_c].set(new_cell)
            return g, rng, out_r, out_c, out_d

        grid, rng, fr0, fc0, fd0 = maybe_respawn(
            grid, 0, rng, final_r[0], final_c[0], new_dir[0], mid_lasered[0])
        grid, rng, fr1, fc1, fd1 = maybe_respawn(
            grid, 1, rng, final_r[1], final_c[1], new_dir[1], mid_lasered[1])
        final_r = jnp.stack([fr0, fr1])
        final_c = jnp.stack([fc0, fc1])
        final_dir = jnp.stack([fd0, fd1])

        # --- Step 7: decrement lasered counters ---
        new_lasered = jnp.maximum(0, mid_lasered - 1)

        # --- Step 8: update returns ---
        new_r0 = state.returns_p0 + last_reward[0]
        new_r1 = state.returns_p1 + last_reward[1]

        # --- Step 9: spawn apples ---
        grid, rng = _spawn_apples(grid, rng, self._apple_spawn_rc)

        # --- Step 10: increment iteration, check terminal ---
        new_step = state.step_count + 1
        apple_cells = grid[self._apple_spawn_rc[:, 0],
                           self._apple_spawn_rc[:, 1]]
        apples_gone = jnp.all(apple_cells != APPLE)
        game_over = state.game_over | (new_step > MAX_GAME_LEN) | apples_gone

        return HarvestState(
            grid=grid,
            agent_r=final_r,
            agent_c=final_c,
            agent_dir=final_dir,
            agent_lasered=new_lasered,
            step_count=new_step,
            last_reward=last_reward,
            returns_p0=new_r0,
            returns_p1=new_r1,
            game_over=game_over,
            rng=rng,
            curr_player=state.curr_player,
            pending_opp_action=state.pending_opp_action,
        )

    # ------------------------------------------------------------------
    # Gymnax-style step_env
    # ------------------------------------------------------------------
    def step_env(self, key, state, action, params):
        """Single-action interface (uses state.pending_opp_action for opp).

        Intended for SimultaneousSAWrapper or direct self-play testing.
        `state.curr_player` is the training player's seat.
        """
        action = jnp.int32(action)
        tp = state.curr_player
        opp_action = state.pending_opp_action
        # Route actions to player seats
        a0 = jnp.where(tp == 0, action, opp_action)
        a1 = jnp.where(tp == 0, opp_action, action)
        new_state = self.apply_joint_action(
            state, jnp.stack([a0, a1]), params)
        done = new_state.game_over
        reward = jnp.where(tp == 0,
                           new_state.last_reward[0],
                           new_state.last_reward[1])
        obs = self.get_obs(new_state, params)
        info = {
            "returns_p0": new_state.returns_p0,
            "returns_p1": new_state.returns_p1,
        }
        return obs, new_state, reward, done, info

    def apply_action(self, state, action, params):
        """Stateless interface using pending_opp_action. Returns new state."""
        action = jnp.int32(action)
        tp = state.curr_player
        opp_action = state.pending_opp_action
        a0 = jnp.where(tp == 0, action, opp_action)
        a1 = jnp.where(tp == 0, opp_action, action)
        return self.apply_joint_action(state, jnp.stack([a0, a1]), params)

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def get_obs(self, state, params=None, key=None):
        return self._obs_for(state, state.curr_player)

    def get_obs_for_player(self, state, player, params=None):
        return self._obs_for(state, jnp.int32(player))

    def _obs_for(self, state, player):
        """84-dim observation for `player`. Port of harvest.cc:115-156.

        If lasered → all ones. Else 4-channel (empty, wall, apple, agent)
        flattened over view.
        """
        lasered = state.agent_lasered[player] > 0
        # Build flat all-ones fallback
        all_ones = jnp.ones(4 * VIEW_W * VIEW_L, dtype=jnp.float32)

        obs = _get_view(state.grid, state.agent_r[player],
                        state.agent_c[player], state.agent_dir[player])
        # obs shape: (VIEW_L, VIEW_W). Flatten row-major.
        flat = obs.reshape(-1)  # (VIEW_L * VIEW_W,)
        ch_empty = (flat == EMPTY).astype(jnp.float32)
        ch_wall = (flat == WALL).astype(jnp.float32)
        ch_apple = (flat == APPLE).astype(jnp.float32)
        # Agent channel: +1 for self, -1 for opponent, 0 elsewhere
        is_agent_cell = flat >= 0
        is_self = is_agent_cell & (flat == player)
        ch_agent = jnp.where(is_self, jnp.float32(1.0),
                   jnp.where(is_agent_cell, jnp.float32(-1.0),
                   jnp.float32(0.0)))
        out = jnp.concatenate([ch_empty, ch_wall, ch_apple, ch_agent])
        return jnp.where(lasered, all_ones, out)

    def get_info_state(self, state, player):
        """252-dim information state (full grid, 4 channels).

        Port of harvest.cc:85-114 (perfect_recall branch).
        """
        flat = state.grid.reshape(-1)  # (H*W,)
        ch_empty = (flat == EMPTY).astype(jnp.float32)
        ch_wall = (flat == WALL).astype(jnp.float32)
        ch_apple = (flat == APPLE).astype(jnp.float32)
        is_agent_cell = flat >= 0
        # C++ info_state: +1 for player 0, -1 for player 1 (absolute, not relative)
        is_p0 = is_agent_cell & (flat == 0)
        ch_agent = jnp.where(is_p0, jnp.float32(1.0),
                   jnp.where(is_agent_cell, jnp.float32(-1.0),
                   jnp.float32(0.0)))
        return jnp.concatenate([ch_empty, ch_wall, ch_apple, ch_agent])

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def legal_action_mask(self, state):
        return self.legal_action_mask_for_player(state, state.curr_player)

    def legal_action_mask_for_player(self, state, player):
        player = jnp.int32(player)
        lasered = state.agent_lasered[player] > 0
        # Active: all 8. Lasered: only NO_OP.
        all_mask = jnp.ones(NUM_ACTIONS, dtype=jnp.float32)
        noop_only = jnp.zeros(NUM_ACTIONS, dtype=jnp.float32).at[NO_OP].set(1.0)
        return jnp.where(lasered, noop_only, all_mask)

    # ------------------------------------------------------------------
    # Standard API
    # ------------------------------------------------------------------
    def is_terminal(self, state, params):
        return state.game_over

    def get_returns(self, state):
        return jnp.array([state.returns_p0, state.returns_p1])

    @property
    def name(self):
        return f"Harvest_{self._map_variant}"

    @property
    def num_actions(self):
        return NUM_ACTIONS

    def action_space(self, params=None):
        return spaces.Discrete(NUM_ACTIONS)

    def observation_space(self, params=None):
        return spaces.Box(
            low=-1.0, high=1.0,
            shape=(4 * VIEW_W * VIEW_L,),
            dtype=jnp.float32)

    def state_space(self, params=None):
        return spaces.Dict({})
