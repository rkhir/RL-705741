import os
import json

import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent
from Agents.PPO.ppoAgent import PpoAgent, MetricsVisualizer

from environment.Environment import Highway_Environment

from Games.Q_Agent_Trainer import train_q_agent
from Games.PPO_trainer_multi import train_ppo_agent

from Results.Post_Processing import write_merged_results_files

config_file = "ppo_exp_config.json"

def main():

    exp_params = load_config(config_file)

    exp_params = create_output_directory(exp_params)

    # Write Parameter File
    exper_params_file = os.path.join(exp_params["output_dir"], 'experiment_params.json')
    with open(exper_params_file, 'w') as fp:
        json.dump(exp_params, fp)

    # Initialize pygame and environment
    pg.init()
    environment = Highway_Environment(exp_params["num_car_lanes"])

    # Choose agent type to train
    if exp_params["agent_type"] == "manual_control":
        agent_class = Player()

    elif exp_params["agent_type"]  == "Q-Learning":

        for agent_number in range(0, exp_params["num_agents"]):
            agent = QAgent(exp_params, environment.state_params)
            train_q_agent(environment, agent, agent_number, exp_params)

        write_merged_results_files(exp_params["output_dir"])

    elif exp_params["agent_type"] == 'PPO':
        for agent_number in range(0, exp_params["num_agents"]):
            agent = PpoAgent(
                n_actions=environment.num_actions, input_dims=exp_params["num_car_lanes"] + 2, 
                batch_size=exp_params["batch_size"], n_epoches=int(exp_params['n_epochs'])
            )
            ppo_agent = train_ppo_agent(environment, agent, agent_number, exp_params)

            # vis = MetricsVisualizer(ppo_agent.agent_metrics, exp_params["exp_name"])
            # win_rate = vis.plot_winning_rate()
            # training_fig = vis.plot_training_curves()
            # advanced_fig = vis.plot_advanced_metrics()

        write_merged_results_files(exp_params["output_dir"])
    

def create_output_directory(exp_params):

    exp_params["exp_dir"] = os.path.join(os.getcwd(), exp_params["results_dir"], exp_params["exp_name"])
    exp_params["output_dir"] = os.path.join(exp_params["exp_dir"], exp_params["agent_type"])

    # Create output directory
    try:
        os.mkdir(exp_params["exp_dir"])
    except FileExistsError:
        pass
    try:
        os.mkdir(exp_params["output_dir"])
    except FileExistsError:
        pass

    return exp_params

def load_config(config_file):
    config = {}
    with open(config_file, 'r') as conf:
        config = json.load(conf)
    return config

if __name__ == "__main__":
    main()
