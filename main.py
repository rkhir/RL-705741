import sys
import random

import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent

from Environment.Environment import Highway_Environment
from Games.Agent_Trainer import train_agent

from Plotting import plot_percent_state_actions_visited_line_chart, plot_window_aggregates

filename = "Plots"
agent_type = "Q-Learning"
experiment_name = "Test1"

# Configurable Experiment Parameters
experiment_name = "Exp1"
exp_params = {}
exp_params["NUM_EPISODES"] = 1000
exp_params["NUM_AGENTS"] = 3
exp_params["WINDOW_SIZE"] = 3

# Configurable Window Parameters
window_params = {}
window_params["NUM_CAR_LANES"] = 3            # Controls Num Highway Y Blocks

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

	trained_agents = train_agents(agent_class, environment, exp_params, window_params)

	avg_percent_state_actions_visited, percent_states_visited_agents = plot_percent_state_actions_visited_line_chart(trained_agents, percent_explore_plot_range, exp_params, experiment_name + "_Q", 
																												  r"Q-Learning Agent % of State-Actions Visited", 
																												  "Episode #", r"Percent of States Visited")

def train_agents(agent_class, environment, exp_params, window_params):
	trained_agents = []
	for agent_number in range(0, exp_params["NUM_AGENTS"]):
		agent = agent_class(exp_params, environment.state_params)
		trained_agent = train_agent(environment, agent, exp_params, window_params)
		trained_agents.append(trained_agent)
	return trained_agents


if __name__ == "__main__":
    main()