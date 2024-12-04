import os
import glob 

import numpy as np
import pandas as pd

def write_agent_results(agent, agent_number, output_dir):
    
    # Write win percentage csv
    ## Create win percent directory
    win_dir = os.path.join(output_dir, "Win_Perc")
    try:
        os.mkdir(win_dir)
    except FileExistsError:
        pass

    filename = "agent{}_win_perc.csv".format(agent_number)
    filepath = os.path.join(win_dir, filename)
    np.savetxt(filepath, agent.window_perc_win_avg, delimiter = ",")

    # Write cum reward csv
    ## Create cum_reward directory
    reward_dir = os.path.join(output_dir, "Cum_Reward")
    try:
        os.mkdir(reward_dir)
    except FileExistsError:
        pass

    filename = "agent{}_cum_reward.csv".format(agent_number)
    filepath = os.path.join(reward_dir, filename)
    np.savetxt(filepath, agent.window_reward_avg, delimiter = ",")

    # Write States Explored csv
    ## Write States Explored directory
    explored_dir = os.path.join(output_dir, "States_Explored")
    try:
        os.mkdir(explored_dir)
    except FileExistsError:
        pass

    filename = "agent{}_states_explored.csv".format(agent_number)
    filepath = os.path.join(explored_dir, filename)
    np.savetxt(filepath, agent.perc_state_actions_visited, delimiter = ",")

def write_merged_results_files(output_dir):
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
