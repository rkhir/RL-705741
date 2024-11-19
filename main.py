import sys
import random

import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent

from Environment.Environment import Highway_Environment
from Games import Agent_Trainer as at

agent_type = "Q-Learning"

# Configurable Experiment Parameters
experiment_name = "Exp1"
exp_params = {}
exp_params["NUM_EPISODES"] = 1000
exp_params["NUM_AGENTS"] = 10

exp_params["ALPHA"] = 0.1
exp_params["GAMMA"] = 0.9
exp_params["EPSILON"] = 0.2
exp_params["WINDOW_SIZE"] = 30

exp_params["anneal_epsilon"] = False
exp_params["BETA"] = 1*10**-3


# Configurable Window Parameters
window_params = {}

window_params["HIGHWAY_HEIGHT"] = 6                                      # Controls Num Highway Y Blocks
window_params["VEHICLE_MIN_SPEED"] = 25
window_params["VEHICLE_MAX_SPEED"] = 30 
window_params["BLOCK_SIZE"] = 80                                          # Controls Block Size
window_params["AGENT_BLOCK_START"] = (5, window_params["HIGHWAY_HEIGHT"]) # Agent Start Position in Blocks

window_params["WORLD_SEED"] = 1 
                                          # Random Seed

# Constants and calculated window params
window_params["BLOCK_HEIGHT"] = window_params["HIGHWAY_HEIGHT"] + 2
window_params["BLOCK_WIDTH"] = 10
window_params["WINDOW_HEIGHT"] = window_params["BLOCK_HEIGHT"] * window_params["BLOCK_SIZE"]
window_params["WINDOW_WIDTH"] = window_params["BLOCK_WIDTH"] * window_params["BLOCK_SIZE"]

window_params["TIME_DELAY"] = 0.05
window_params["DISPLAY"] = True

def main():

	pg.init()
	environment = Highway_Environment(window_params)

	if agent_type == "manual_control": 
		agent = Player()
	elif agent_type == "Q-Learning":
		agent = QAgent(exp_params, environment.state_params)

	at.train_agent(environment, agent, exp_params, window_params)

if __name__ == "__main__":
    main()