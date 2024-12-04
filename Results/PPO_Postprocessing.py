import os
import glob 

import numpy as np
import pandas as pd

def write_agent_results(agent, agent_number, exp_params):

    agent_metrics = agent.agent_metrics
    episode_metrics = agent_metrics.episode_metrics

    output_dir = exp_params["output_dir"]

    # Write win percentage csv
    ## Create win percent directory
    win_array = episode_metrics["episode_success"]
    win_percent = get_window_perc_win_avg(win_array, exp_params)

    win_dir = os.path.join(output_dir, "Win_Perc")
    try:
        os.mkdir(win_dir)
    except FileExistsError:
        pass

    filename = "agent{}_win_perc.csv".format(agent_number)
    filepath = os.path.join(win_dir, filename)
    np.savetxt(filepath, win_percent, delimiter = ",")

    # Write cum reward csv
    ## Create cum_reward directory
    reward_array = episode_metrics["episode_rewards"]
    window_reward_avg = get_window_reward_avg(reward_array, exp_params)

    reward_dir = os.path.join(output_dir, "Cum_Reward")
    try:
        os.mkdir(reward_dir)
    except FileExistsError:
        pass

    filename = "agent{}_cum_reward.csv".format(agent_number)
    filepath = os.path.join(reward_dir, filename)
    np.savetxt(filepath, window_reward_avg, delimiter = ",")

    # # Write States Explored csv
    # ## Write States Explored directory
    # explored_dir = os.path.join(output_dir, "States_Explored")
    # try:
    #     os.mkdir(explored_dir)
    # except FileExistsError:
    #     pass

    # filename = "agent{}_states_explored.csv".format(agent_number)
    # filepath = os.path.join(explored_dir, filename)
    # np.savetxt(filepath, agent.perc_state_actions_visited, delimiter = ",")


def get_window_perc_win_avg(episode_wins, exp_params):

    reversed_wins = list(episode_wins)
    reversed_wins.reverse()

    # Window average over "next" 30 episodes. Reverse to convert back to previous episodes.
    window_wins = np.convolve(
        reversed_wins, np.ones(exp_params["window_size"], dtype=int), "valid"
    ).tolist()
    window_wins.reverse()

    window_x_axis = exp_params["num_episodes"] - exp_params["window_size"] + 1
    window_perc_win_avg = np.zeros((window_x_axis, 2), dtype="float64")

    # Store results in numpy array
    window_perc_win_avg[:, 0] = np.arange(
        exp_params["window_size"] - 1, exp_params["num_episodes"]
    )

    window_perc_win_avg[:, 1] = np.array(window_wins) / exp_params["window_size"]

    return window_perc_win_avg



def get_window_reward_avg(episode_rewards, exp_params):

    window_x_axis = exp_params["num_episodes"] - exp_params["window_size"] + 1
    window_reward_avg = np.zeros((window_x_axis, 2), dtype="float64")

    reversed_rewards = list(episode_rewards)
    reversed_rewards.reverse()

    # Window average over "next" 30 episodes. Reverse to convert back to previous episodes.
    window_rewards = np.convolve(
        reversed_rewards, np.ones(exp_params["window_size"], dtype=int), "valid"
    ).tolist()
    window_rewards.reverse()

    # Store results in numpy array
    window_reward_avg[:, 0] = np.arange(
        exp_params["window_size"] - 1, exp_params["num_episodes"]
    )
    window_reward_avg[:, 1] = np.array(window_rewards) / exp_params["window_size"]

    return window_reward_avg


def write_ppo_merged_results_files(output_dir):

    try:
        merge_results(output_dir, "Cum_Reward")
    except:
        pass

    try:
        merge_results(output_dir, "States_Explored")
    except:
        pass

    try:
        merge_results(output_dir, "Win_Perc")
    except:
        pass


def merge_results(output_dir, results_folder):

    reward_dir = os.path.join(output_dir,  "{}/*".format(results_folder))
    filepaths = glob.glob(reward_dir)

    df_list = []
    for Agent_Number, file in enumerate(filepaths):
        df = pd.read_csv(file, names=["Episode_Number", "Agent{}".format(Agent_Number)])
        df_list.append(df)

    merge_df = df_list.pop(0)
    for df in df_list:
        merge_df = merge_df.merge(df, on='Episode_Number', how='inner', suffixes=('_1', '_2'))

    merged_data_file = os.path.join(output_dir, "{}.csv".format(results_folder))
    merge_df.to_csv(merged_data_file, index=False)
