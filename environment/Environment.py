import os
import math
import random
from typing import Tuple, List

import pygame as pg


from Environment.World_Sprites import World_Sprites
from Utillity.Image_Util import load_image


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

		self.actions = {0: (0, 0),
						1: (0, -1),
						2: (1, 0),
						3: (0, 1),
						4: (-1, 0)}
		
		self.goal_y = 0

		self.reset()
	
	def reset(self):
		self.win = False
		self.world_sprites = World_Sprites(self.window_params, SCREEN)

	def update_sprite_locations(self, new_agent_block_pos):
		# Update World Position
		self.world_sprites.update_world(new_agent_block_pos)

	def execute_action(self, action):
		
		# print("Action {}".format(action))
			
		# Get Current State

		world = self.world_sprites
		agent = world.agent
		agent_block_pos = agent.get_block_pos()

		print(agent_block_pos)

		action_values = self.actions[action]
		new_agent_block_pos = [agent_block_pos[0] + action_values[0], agent_block_pos[1] + action_values[1]]

		if new_agent_block_pos[0] < 0:
			new_agent_block_pos[0] = 0
		if new_agent_block_pos[1] < 0:
			new_agent_block_pos[1] = 0
		if new_agent_block_pos[0] >= self.BLOCK_WIDTH-1:
			new_agent_block_pos[0] = self.BLOCK_WIDTH-1
		if new_agent_block_pos[1] >= self.BLOCK_HEIGHT-2:
			new_agent_block_pos[1] = self.BLOCK_HEIGHT-2

		if new_agent_block_pos[1] == self.goal_y:
			game_end = True
			self.win = True
			return game_end

		self.update_sprite_locations(new_agent_block_pos)
		collision = self.world_sprites.check_collisions()

		if collision:
			game_end = True
		else:
			game_end = False

		return game_end

		# # Use the agent's ac
		#tion to determine the next state and reward #
		# # Note: 'Stay Put' = 0, 'Up' = 0, 'Right' = 1, 'Down' = 2, 'Left' = 3 #
		# current_state = self.get_state_index(self.expl_x, self.expl_y, self.expl_z)
		# new_state = current_state
		# reward = 0
		# game_end = False

		# # if in terminal states, stay in terminal states
		# if (current_state in self.win) or (current_state in self.loss):
		# 	new_state = current_state
		# 	reward = 0
		# 	game_end = True

		# else:
		# 	temp_x = self.expl_x
		# 	temp_y = self.expl_y
		# 	temp_z = self.expl_z

		# 	# determine a potential next state
		# 	if action == 0:  # action is 'N'
		# 		if temp_y == 0:
		# 			temp_y = 0
		# 		else:
		# 			temp_y = temp_y - 1

		# 	elif action == 1:  # action is 'E'
		# 		if temp_x == 7:
		# 			temp_x = 7
		# 		else:
		# 			temp_x = temp_x + 1

		# 	elif action == 2:  # action is 'S'
		# 		if temp_y == 7:
		# 			temp_y = 7
		# 		else:
		# 			temp_y = temp_y + 1

		# 	else:  # action is 'W'
		# 		if temp_x == 0:
		# 			temp_x = 0
		# 		else:
		# 			temp_x = temp_x - 1

		# 	# recalculate the new state
		# 	new_state = self.get_state_index(temp_x, temp_y, temp_z)

		# 	# check to see if coins can be picked up
		# 	if new_state in self.coins:
		# 		temp_z = 1  # shift to second level grid space
		# 		new_state = self.get_state_index(temp_x, temp_y, temp_z)
		# 		reward = 15
		# 		game_end = False

		# 	elif new_state in self.mount:
		# 		temp_x = self.expl_x
		# 		temp_y = self.expl_y
		# 		temp_z = self.expl_z
		# 		new_state = self.get_state_index(temp_x, temp_y, temp_z)
		# 		reward = -1
		# 		game_end = False

		# 	elif new_state in self.loss:      # you lose
		# 		reward = -30
		# 		game_end = True

		# 	elif new_state in self.win:     # you won
		# 		reward = 30
		# 		game_end = True

		# 	else:
		# 		reward = -1
		# 		game_end = False

		# 	self.expl_x = temp_x
		# 	self.expl_y = temp_y
		# 	self.expl_z = temp_z

		# return new_state, reward, game_end


	def get_state_index(self, x, y, z):
		x_idx = x
		y_idx = 8 * y
		z_idx = 64 * z
		return x_idx + y_idx + z_idx   # ranges from 0 to 127


	def check_collisions(self):
		if pg.sprite.spritecollide(self.agent, self.car, False):
			print(f"Collision!{self.player.grid_pos}")
			return True
		return False
