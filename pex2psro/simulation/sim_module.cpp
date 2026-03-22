/**
 * sim_module.cpp — C++ pybind11 module for parallel game simulation.
 *
 * OpenMP-parallelized episode execution with batched GPU inference callback.
 * Game stepping uses OpenSpiel's Python API via pybind11.
 * Policy inference is batched: gather obs → one GPU forward pass → scatter actions.
 *
 * Build:
 *   python setup_sim.py build_ext --inplace
 *
 * Usage from Python:
 *   import sim_module
 *   returns = sim_module.simulate_matchup(game_creator, inference_fn, ...)
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <omp.h>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstring>

namespace py = pybind11;

/**
 * simulate_matchup: Run num_episodes of a game in parallel.
 *
 * @param game_creator   Python callable() → game state object with methods:
 *                       .get_obs(player) → np.array, .apply_action(action),
 *                       .is_terminal() → bool, .returns() → list[float],
 *                       .current_player() → int
 * @param inference_fn   Python callable(obs_batch: np.array, player: int) → np.array of actions
 * @param num_episodes   Number of parallel episodes
 * @param num_players    Number of players in the game
 * @param obs_dim        Observation vector dimension
 * @param max_steps      Maximum steps per episode (safety limit)
 * @param collect_trajectories  Whether to collect (obs, action) pairs for welfare buffer
 *
 * @return dict with "returns": np.array (num_episodes, num_players),
 *                   "trajectories": list of episode data (if collect_trajectories)
 */
py::dict simulate_matchup(
    py::object game_creator,
    py::object inference_fn,
    int num_episodes,
    int num_players,
    int obs_dim,
    int max_steps = 100,
    bool collect_trajectories = false
) {
    // Per-episode state
    std::vector<py::object> states(num_episodes);
    std::vector<bool> active(num_episodes, true);
    std::vector<std::vector<double>> episode_returns(
        num_episodes, std::vector<double>(num_players, 0.0));

    // Trajectory storage (if collecting)
    std::vector<std::vector<std::vector<float>>> traj_obs;  // [episode][step][obs_dim]
    std::vector<std::vector<int>> traj_actions;              // [episode][step]
    if (collect_trajectories) {
        traj_obs.resize(num_episodes);
        traj_actions.resize(num_episodes);
    }

    // Observation gather buffer
    std::vector<float> obs_buffer(num_episodes * obs_dim);

    // Initialize all episodes (requires GIL)
    {
        py::gil_scoped_acquire gil;
        for (int i = 0; i < num_episodes; i++) {
            states[i] = game_creator();
        }
    }

    for (int step = 0; step < max_steps; step++) {
        // Count active episodes and determine current players
        int n_active = 0;
        std::vector<int> active_idx;
        std::vector<int> cur_players;

        for (int i = 0; i < num_episodes; i++) {
            if (!active[i]) continue;
            active_idx.push_back(i);
            n_active++;
        }

        if (n_active == 0) break;

        // 1. Gather observations from all active episodes
        {
            py::gil_scoped_acquire gil;
            for (int j = 0; j < n_active; j++) {
                int i = active_idx[j];
                int player = states[i].attr("current_player")().cast<int>();
                cur_players.push_back(player);
                py::array_t<float> obs = states[i].attr("get_obs")(player)
                    .cast<py::array_t<float>>();
                auto obs_data = obs.unchecked<1>();
                for (int k = 0; k < obs_dim; k++) {
                    obs_buffer[j * obs_dim + k] = obs_data(k);
                }

                // Store trajectory obs
                if (collect_trajectories) {
                    std::vector<float> obs_vec(obs_dim);
                    std::memcpy(obs_vec.data(), &obs_buffer[j * obs_dim],
                                obs_dim * sizeof(float));
                    traj_obs[i].push_back(obs_vec);
                }
            }
        }

        // 2. Batched GPU inference (single Python call)
        py::array_t<int> actions_arr;
        {
            py::gil_scoped_acquire gil;
            auto obs_np = py::array_t<float>(
                {n_active, obs_dim}, obs_buffer.data());
            // Pass player info for policy selection
            auto players_np = py::array_t<int>(
                {n_active}, cur_players.data());
            actions_arr = inference_fn(obs_np, players_np)
                .cast<py::array_t<int>>();
        }

        auto actions = actions_arr.unchecked<1>();

        // 3. Apply actions — sequential (Python calls require GIL)
        // The performance win comes from batched inference above, not
        // parallelizing apply_action (which needs GIL anyway).
        {
            py::gil_scoped_acquire gil;
            for (int j = 0; j < n_active; j++) {
                int i = active_idx[j];
                int action = actions(j);

                if (collect_trajectories) {
                    traj_actions[i].push_back(action);
                }

                states[i].attr("apply_action")(action);

                if (states[i].attr("is_terminal")().cast<bool>()) {
                    auto rets = states[i].attr("returns")()
                        .cast<std::vector<double>>();
                    episode_returns[i] = rets;
                    active[i] = false;
                }
            }
        }
    }

    // Build return dict
    py::dict result;

    // Returns array: (num_episodes, num_players)
    auto returns_np = py::array_t<double>({num_episodes, num_players});
    auto returns_mut = returns_np.mutable_unchecked<2>();
    for (int i = 0; i < num_episodes; i++) {
        for (int p = 0; p < num_players; p++) {
            returns_mut(i, p) = episode_returns[i][p];
        }
    }
    result["returns"] = returns_np;

    // Trajectories (if collected)
    if (collect_trajectories) {
        py::list traj_list;
        for (int i = 0; i < num_episodes; i++) {
            py::dict ep;
            int ep_len = traj_obs[i].size();
            auto obs_np = py::array_t<float>({ep_len, obs_dim});
            auto obs_mut = obs_np.mutable_unchecked<2>();
            for (int s = 0; s < ep_len; s++) {
                for (int k = 0; k < obs_dim; k++) {
                    obs_mut(s, k) = traj_obs[i][s][k];
                }
            }
            auto acts_np = py::array_t<int>({ep_len});
            auto acts_mut = acts_np.mutable_unchecked<1>();
            for (int s = 0; s < ep_len; s++) {
                acts_mut(s) = (s < (int)traj_actions[i].size()) ?
                    traj_actions[i][s] : 0;
            }
            ep["obs"] = obs_np;
            ep["actions"] = acts_np;
            traj_list.append(ep);
        }
        result["trajectories"] = traj_list;
    }

    return result;
}


/**
 * simulate_matchups_batch: Run multiple matchups, each with num_sims episodes.
 * Returns payoff matrix entries.
 */
py::dict simulate_matchups_batch(
    py::object game_creator_fn,    // callable(matchup_idx) → game state
    py::object inference_fn,       // callable(obs_batch, players) → actions
    py::list matchup_list,         // list of matchup dicts
    int num_sims,
    int num_players,
    int obs_dim,
    int max_steps = 100,
    bool collect_trajectories = false
) {
    int num_matchups = py::len(matchup_list);
    std::vector<std::vector<double>> all_payoffs(
        num_matchups, std::vector<double>(num_players, 0.0));

    py::list all_trajectories;
    py::list all_returns;

    for (int m = 0; m < num_matchups; m++) {
        py::object matchup = matchup_list[m];

        // Create a game_creator that sets up policies for this matchup
        py::object creator = game_creator_fn(matchup);

        auto result = simulate_matchup(
            creator, inference_fn, num_sims, num_players,
            obs_dim, max_steps, collect_trajectories);

        // Average returns across episodes
        auto returns_np = result["returns"].cast<py::array_t<double>>();
        auto returns_data = returns_np.unchecked<2>();
        for (int e = 0; e < num_sims; e++) {
            for (int p = 0; p < num_players; p++) {
                all_payoffs[m][p] += returns_data(e, p) / num_sims;
            }
        }

        if (collect_trajectories) {
            all_trajectories.append(result["trajectories"]);
            // Per-episode returns for welfare buffer
            for (int e = 0; e < num_sims; e++) {
                py::list ep_ret;
                for (int p = 0; p < num_players; p++) {
                    ep_ret.append(returns_data(e, p));
                }
                all_returns.append(ep_ret);
            }
        }
    }

    // Build result
    py::dict result;
    auto payoffs_np = py::array_t<double>({num_matchups, num_players});
    auto payoffs_mut = payoffs_np.mutable_unchecked<2>();
    for (int m = 0; m < num_matchups; m++) {
        for (int p = 0; p < num_players; p++) {
            payoffs_mut(m, p) = all_payoffs[m][p];
        }
    }
    result["payoffs"] = payoffs_np;

    if (collect_trajectories) {
        result["trajectories"] = all_trajectories;
        result["returns"] = all_returns;
    }

    return result;
}


PYBIND11_MODULE(sim_module, m) {
    m.doc() = "Parallel game simulation with batched GPU inference";
    m.def("simulate_matchup", &simulate_matchup,
          py::arg("game_creator"),
          py::arg("inference_fn"),
          py::arg("num_episodes"),
          py::arg("num_players"),
          py::arg("obs_dim"),
          py::arg("max_steps") = 100,
          py::arg("collect_trajectories") = false,
          "Run parallel episodes with batched GPU inference");
    m.def("simulate_matchups_batch", &simulate_matchups_batch,
          py::arg("game_creator_fn"),
          py::arg("inference_fn"),
          py::arg("matchup_list"),
          py::arg("num_sims"),
          py::arg("num_players"),
          py::arg("obs_dim"),
          py::arg("max_steps") = 100,
          py::arg("collect_trajectories") = false,
          "Run multiple matchups with batched simulation");
}
