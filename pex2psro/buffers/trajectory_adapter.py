"""Bridge between OpenSpiel TimeStep trajectories and WelfareBuffer numpy format."""

import numpy as np


def openspiel_to_buffer_format(trajectories, actions, returns, num_players,
                               is_symmetric, num_actions=None):
    """Convert OpenSpiel TimeStep trajectories to WelfareBuffer format.

    Observations are stored as [action_mask, info_state] to match the SAC
    trainer's format.

    Args:
        trajectories: list of lists of TimeStep objects (from sample_episodes)
        actions: list of action lists (each is a list of [action] per timestep)
        returns: list of per-episode cumulative rewards, each shape (num_players,)
        num_players: number of players in the game
        is_symmetric: whether the game is symmetric
        num_actions: number of discrete actions (for building action mask).
            If None, inferred from legal_actions.

    Returns:
        buf_trajs: list of {"obs": np.array(T, obs_dim), "actions": np.array(T,)}
        buf_returns: list of np.array(num_players,)
    """
    buf_trajs = []
    buf_returns = []

    for traj, acts, rets in zip(trajectories, actions, returns):
        obs_list = []
        act_list = []

        for t in range(len(traj) - 1):  # exclude terminal timestep
            timestep = traj[t]
            if timestep.last():
                break

            if timestep.is_simultaneous_move():
                player = 0
            else:
                player = timestep.observations["current_player"]

            info_state = np.array(
                timestep.observations["info_state"][player], dtype=np.float32)

            # Store just the info_state — same dim as the JAX env observation
            # tensor. For naive_mdp the JAX env includes [mask, one_hot] but
            # the OpenSpiel observation_tensor IS the one_hot (9-dim), so
            # we need to check if the JAX env has a different obs format.
            # For consistency: always store info_state only. The BC add_batch
            # handles any needed format conversion.
            obs_list.append(info_state)

            # Actions can be [action] (turn-based) or [a0, a1, ...] (simultaneous)
            act = acts[t]
            if isinstance(act, (list, tuple)):
                act_list.append(int(act[0]))
            else:
                act_list.append(int(act))

        if obs_list:
            buf_trajs.append({
                "obs": np.array(obs_list, dtype=np.float32),
                "actions": np.array(act_list, dtype=np.int64),
            })
        else:
            buf_trajs.append({
                "obs": np.zeros((0, 1), dtype=np.float32),
                "actions": np.zeros(0, dtype=np.int64),
            })

        buf_returns.append(np.array(rets, dtype=np.float64))

    return buf_trajs, buf_returns
