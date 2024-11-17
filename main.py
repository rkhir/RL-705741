import sys
import random

import pygame as pg
from Agents.Player import Player
from Games import Agent_Trainer as at

agent_type = "manual_control"

# Configurable Experiment Parameters
exp_params = {}
exp_params["NUM_EPISODES"] = 10

# Configurable Window Parameters
window_params = {}
window_params["BLOCK_SIZE"] = 80
window_params["BLOCK_HEIGHT"] = 9
window_params["AGENT_BLOCK_START"] = (5, window_params["BLOCK_HEIGHT"]-2)
window_params["WORLD_SEED"] = 1

# Constants and calculated window params
window_params["BLOCK_WIDTH"] = 9
window_params["WINDOW_HEIGHT"] = window_params["BLOCK_HEIGHT"] * window_params["BLOCK_SIZE"]
window_params["WINDOW_WIDTH"] = window_params["BLOCK_WIDTH"] * window_params["BLOCK_SIZE"]

WHITE = (255, 255, 255)

def main():
	pg.init()
	if agent_type == "manual_control": 
		agent = Player()
		at.train_agent(agent, exp_params, window_params)

if __name__ == "__main__":
    main()