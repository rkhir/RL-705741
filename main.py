import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent
import json
from environment.Environment import Highway_Environment
from Games.Q_Agent_Trainer import train_agent
import torch
import numpy as np

torch.manual_seed(10)
np.random.seed(0)

from Plotting import (
    plot_percent_state_actions_visited_line_chart,
    plot_window_aggregates,
)
from Games.PPO_trainer import train_ppo


def load_config():
    config = {}
    with open('./Agents/PPO/config.json', 'r') as conf:
        config = json.load(conf)
    return config

agent_type = "Q-L"
config = load_config()

# Configurable Experiment Parameters
experiment_name = "Exp1"

# Configurable experiment parameters
exp_params = {}
exp_params["NUM_AGENTS"] = 3
exp_params["WINDOW_SIZE"] = 3
exp_params["NUM_EPISODES"] = 1000

# Configurable Window Parameters
window_params = {}
window_params["NUM_CAR_LANES"] = config.get('car_lanes')  # Controls Num Highway Y Blocks

# Ignore for now
plot_params = {}
plot_params["WINDOW_SIZE"] = exp_params["WINDOW_SIZE"]
percent_explore_plot_range = (0, exp_params["NUM_EPISODES"])
aggregates_plot_range = (0, plot_params)


def main():
    pg.init()
    environment = Highway_Environment(window_params)

    if agent_type == "manual_control":
        agent_class = Player()
    elif agent_type == "Q-Learning":
        agent_class = QAgent
        trained_agents = train_agents(agent_class, environment, exp_params)
        plot_percent_state_actions_visited_line_chart(
            trained_agents,
            percent_explore_plot_range,
            exp_params,
            experiment_name + "_Q",
            r"Q-Learning Agent % of State-Actions Visited",
            "Episode #",
            r"Percent of States Visited",
        )
    else:
        train_ppo(environment, config)


def train_agents(agent_class, environment, exp_params):
    trained_agents = []
    for agent_number in range(0, exp_params["NUM_AGENTS"]):
        agent = agent_class(exp_params, environment.state_params)
        trained_agent = train_agent(environment, agent, exp_params)
        trained_agents.append(trained_agent)
    return trained_agents


if __name__ == "__main__":
    main()
