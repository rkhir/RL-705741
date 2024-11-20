import os
import math
import random
from typing import Tuple, List

import pygame as pg

from Environment.World_Sprites import World_Sprites
from Environment.Image_Util import load_image

# Color Definitions
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)

STATUS_COLOR = (50, 50, 50)
TEXT_COLOR = (255, 255, 255)

class Highway_Environment:

	def __init__(self, window_params):
			
		global SCREEN, CLOCK
		CLOCK = pg.time.Clock()

		SCREEN = pg.display.set_mode((window_params["WINDOW_WIDTH"], window_params["WINDOW_HEIGHT"]))

		self.window_params = window_params
		self.WINDOW_WIDTH = window_params["WINDOW_WIDTH"] + window_params["BLOCK_SIZE"]
		self.WINDOW_HEIGHT = window_params["WINDOW_HEIGHT"] + window_params["BLOCK_SIZE"]
		self.BLOCK_WIDTH = window_params["BLOCK_WIDTH"]
		self.BLOCK_HEIGHT = window_params["BLOCK_HEIGHT"]

		self.score = 0
		self.frame = 0
		self.goal_y_val = 0

		self.actions = {0: (0, 0),
						1: (0, -1),
						2: (1, 0),
						3: (0, 1),
						4: (-1, 0)}
		
		self.goal_y = 0
		
		# Need to initialize world in order to set the number of states
		self.world_sprites = World_Sprites(self.window_params, SCREEN)
		self.set_num_states()

		# Initialize Environment
		self.reset()
	
	def reset(self):
		self.win = False
		self.world_sprites = World_Sprites(self.window_params, SCREEN)
		self.set_num_states()

		state_index = self.get_state_index()
		return state_index

	def set_num_states(self):

		self.state_params = {}

		# Add digits based on vehicle x positions
		num_states_str = ""
		for vehicle_x_index in self.world_sprites.vehicle_group:
			num_states_str = num_states_str + "9"
		
		# Add digits based on agents xy position
		total_num_states = num_states_str + "9" + "9"
		total_num_states = int(total_num_states)

		# Get the unused Y-States
		unused_states = int(str(9-self.window_params["NUM_CAR_LANES"]))

		num_goal_states =  self.window_params["BLOCK_WIDTH"]
		num_collision_states = self.window_params["BLOCK_WIDTH"]*self.window_params["NUM_CAR_LANES"]

		# Calculate used states: Remove Terminal States and unused states
		# These are states that actions can be taken from
		total_used_states = total_num_states - unused_states - num_goal_states - num_collision_states

		self.total_num_states = total_num_states
		self.total_used_states = total_used_states

		# Set State Param Dict Values
		self.state_params["total_num_states"] = total_num_states
		self.state_params["total_used_states"] = total_used_states
		self.state_params["goal_y_value"] = self.goal_y_val

		# print("     Total Number of States: {}".format(total_num_states))
		# print("Total Number of Used States: {}".format(total_used_states))


	def update_sprite_locations(self, new_agent_block_pos):
		# Update World Position
		self.world_sprites.update_world(new_agent_block_pos)

	def execute_action(self, action):
		
		# Get Current State
		world = self.world_sprites
		agent = world.agent
		agent_block_pos = agent.get_block_pos()

		# Add Action Values to Position
		action_values = self.actions[action]
		new_agent_block_pos = [agent_block_pos[0] + action_values[0], 
						       agent_block_pos[1] + action_values[1]]

		# TODO: Clean this up
		if new_agent_block_pos[0] < 0:
			new_agent_block_pos[0] = 0
		if new_agent_block_pos[1] < 0:
			new_agent_block_pos[1] = 0
		if new_agent_block_pos[0] >= self.BLOCK_WIDTH-1:
			new_agent_block_pos[0] = self.BLOCK_WIDTH-1
		if new_agent_block_pos[1] >= self.BLOCK_HEIGHT-2:
			new_agent_block_pos[1] = self.BLOCK_HEIGHT-2

		self.update_sprite_locations(new_agent_block_pos)
		collision = self.world_sprites.check_collisions()
		if collision:
			game_end = True
			reward = -30
		elif new_agent_block_pos[1] == self.goal_y:
			game_end = True
			self.win = True
			reward = 30
		else:
			game_end = False
			reward = -1

		new_state_index = self.get_state_index()

		return new_state_index, reward, game_end

	# If we keep block X and Y less than than, then state-transition
	# becomes alot easier. There is still an enormous amount of states
	# in a 9x9 grid.
	def get_state_index(self):

		agent_block_pos = self.world_sprites.agent.get_block_pos()
		state_index_str = ""
		for vehicle in self.world_sprites.vehicle_group:
			block_x_pos = vehicle.get_block_pos()[0]
			state_index_str = state_index_str + str(block_x_pos)

		agent_x_str = str(agent_block_pos[0])
		# if agent_block_pos[0] < 10:
		# 	agent_x_str = "0" + agent_x_str

		agent_y_str = str(agent_block_pos[1])
		# if agent_block_pos[1] < 10:
		# 	agent_y_str = "0" + agent_y_str

		state_index_str = state_index_str + agent_x_str + agent_y_str

		try:
			state_index = int(state_index_str)

		except:
			print("State Index {} is invalid".format(state_index_str))
			quit()

		return state_index


	def check_collisions(self):
		if pg.sprite.spritecollide(self.agent, self.car, False):
			print(f"Collision!{self.player.grid_pos}")
			return True
		return False
