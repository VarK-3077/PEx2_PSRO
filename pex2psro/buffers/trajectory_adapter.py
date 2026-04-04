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
        player_id_list = []

        for t in range(len(traj) - 1):  # exclude terminal timestep
            timestep = traj[t]
            if timestep.last():
                break

            if timestep.is_simultaneous_move():
                player = 0
            else:
                player = timestep.observations["current_player"]

            # Skip chance nodes (player < 0)
            if player < 0:
                continue

            info_state = np.array(
                timestep.observations["info_state"][player], dtype=np.float32)

            # Prepend legal action mask to match SAC training format [mask, obs]
            if num_actions is not None:
                legal = timestep.observations.get("legal_actions")
                if legal is not None:
                    legal_for_player = legal[player] if isinstance(legal, list) else legal
                    mask = np.zeros(num_actions, dtype=np.float32)
                    if legal_for_player:
                        mask[legal_for_player] = 1.0
                else:
                    mask = np.zeros(num_actions, dtype=np.float32)
                obs_list.append(np.concatenate([mask, info_state]))
            else:
                obs_list.append(info_state)

            player_id_list.append(player)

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
                "player_ids": np.array(player_id_list, dtype=np.int32),
            })
        else:
            buf_trajs.append({
                "obs": np.zeros((0, 1), dtype=np.float32),
                "actions": np.zeros(0, dtype=np.int64),
                "player_ids": np.zeros(0, dtype=np.int32),
            })

        buf_returns.append(np.array(rets, dtype=np.float64))

    return buf_trajs, buf_returns
