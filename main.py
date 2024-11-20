import sys
import random

import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent

from Environment.Environment import Highway_Environment
from Games.Agent_Trainer import train_agent

from Plotting import plot_percent_state_actions_visited_line_chart, plot_window_aggregates

agent_type = "Q-Learning"

# Configurable Experiment Parameters
experiment_name = "Exp1"
exp_params = {}
exp_params["NUM_EPISODES"] = 500
exp_params["NUM_AGENTS"] = 3

exp_params["ALPHA"] = 0.1
exp_params["GAMMA"] = 0.9
exp_params["EPSILON"] = 0.2
exp_params["WINDOW_SIZE"] = 2

exp_params["anneal_epsilon"] = False
exp_params["BETA"] = 1*10**-3


# Configurable Window Parameters
window_params = {}

window_params["NUM_CAR_LANES"] = 2                                           # Controls Num Highway Y Blocks
window_params["VEHICLE_SPEED"] = (30, 50)
window_params["BLOCK_SIZE"] = 80                                             # Controls Block Size


window_params["WORLD_SEED"] = 1                                              # Random Seed

# Constants and calculated window params
window_params["HIGHWAY_HEIGHT"] = window_params["NUM_CAR_LANES"] + 1
window_params["AGENT_BLOCK_START"] = (5, window_params["HIGHWAY_HEIGHT"]) # Agent Start Position in Blocks
window_params["BLOCK_HEIGHT"] = window_params["HIGHWAY_HEIGHT"] + 2
window_params["BLOCK_WIDTH"] = 10
window_params["WINDOW_HEIGHT"] = window_params["BLOCK_HEIGHT"] * window_params["BLOCK_SIZE"]
window_params["WINDOW_WIDTH"] = window_params["BLOCK_WIDTH"] * window_params["BLOCK_SIZE"]

window_params["TIME_DELAY"] = 0.1
window_params["DISPLAY"] = True

plot_params = {}
plot_params["window_size"] = 30


percent_explore_plot_range = (0, 101)
aggregates_plot_range = (0, plot_params)


filename = "Plots"
experiment_name = "Test1"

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

	# window_perc_win_avgQ, window_reward_avgQ, qlearning_win_agents, qlearning_reward_agents = plot_window_aggregates(trained_agents, 
	# 																											     aggregates_plot_range, experiment_name + "_Q", 
	# 																											     r"Q-Learning Agent Window Aggregates For Previous 30 Episodes")


def train_agents(agent_class, environment, exp_params, window_params):
	trained_agents = []
	for agent_number in range(0, exp_params["NUM_AGENTS"]):
		agent = agent_class(exp_params, environment.state_params)
		trained_agent = train_agent(environment, agent, exp_params, window_params)
		trained_agents.append(trained_agent)
	return trained_agents


if __name__ == "__main__":
    main()