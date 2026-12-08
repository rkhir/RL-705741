import os
import json

import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent

from Environment.Environment import Highway_Environment
from Games.Q_Agent_Trainer import train_agent

from Games.PPO_trainer import train_ppo

from Results.Post_Processing import write_merged_results_files

experiment_name = "2_Lanes"
agent_type = "Q-Learning"
results_dir = "Results"

# Configurable experiment parameters
exp_params = {}
exp_params["NUM_AGENTS"] = 5
exp_params["WINDOW_SIZE"] = 30
exp_params["NUM_EPISODES"] = 2500


# Directories
exp_params["AGENT_TYPE"] = agent_type
exp_params["EXP_NAME"] = experiment_name
exp_params["EXPERIMENT_DIR"] = os.path.join(os.getcwd(), results_dir, experiment_name)
exp_params["OUTPUT_DIR"] = os.path.join(exp_params["EXPERIMENT_DIR"], agent_type)

# Configurable Window Parameters
window_params = {}
window_params["NUM_CAR_LANES"] = 3  # Controls Num Highway Y Blocks



def main():

    # Create output directory
    try:
        os.mkdir(exp_params["EXPERIMENT_DIR"])
    except FileExistsError:
        pass
    try:
        os.mkdir(exp_params["OUTPUT_DIR"])
    except FileExistsError:
        pass

    # Write Parameter File
    exper_params_file = os.path.join(exp_params["OUTPUT_DIR"], 'experiment_params.json')
    with open(exper_params_file, 'w') as fp:
        json.dump(exp_params, fp)

    # Initialize pygame and environment
    pg.init()
    environment = Highway_Environment(window_params)

    # Choose agent type to train
    if agent_type == "manual_control":
        agent_class = Player()
    elif agent_type == "Q-Learning":
        agent_class = QAgent

    # Train agents
    for agent_number in range(0, exp_params["NUM_AGENTS"]):
        agent = agent_class(exp_params, environment.state_params)
        train_agent(environment, agent, agent_number, exp_params)

    write_merged_results_files(exp_params["OUTPUT_DIR"])

if __name__ == "__main__":
    main()
