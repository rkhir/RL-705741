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
		SCREEN.fill(WHITE)

		self.window_params = window_params
		self.WINDOW_WIDTH = window_params["WINDOW_WIDTH"] + window_params["BLOCK_SIZE"]
		self.WINDOW_HEIGHT = window_params["WINDOW_HEIGHT"] + window_params["BLOCK_SIZE"]
		self.BLOCK_WIDTH = window_params["BLOCK_WIDTH"] + window_params["BLOCK_SIZE"]
		self.BLOCK_HEIGHT = window_params["BLOCK_HEIGHT"] + window_params["BLOCK_SIZE"]


		self.score = 0
		self.frame = 0

		# self.status_height = 40
		# self.status_font = pg.font.Font(None, 36)

		# self.game_surface = pg.Surface((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
		# self.status_surface = pg.Surface((self.WINDOW_WIDTH, self.status_height))

		self.world_sprites = World_Sprites(window_params, SCREEN)

		# self.draw_grid()

	def update_sprite_locations(self):

		# Update Player Position Here

		# Update World Position
		self.world_sprites.update_world()

	# def execute_action(self, action):
		# Use the agent's action to determine the next state and reward #
		# Note: 'N' = 0, 'E' = 1, 'S' = 2, 'W' = 3 #

		# current_state = self.get_state_index(self.expl_x, self.expl_y, self.expl_z)
		# new_state = current_state
		# reward = 0
		# game_end = False

	# 	# if in terminal states, stay in terminal states
	# 	if (current_state in self.win) or (current_state in self.loss):
	# 		new_state = current_state
	# 		reward = 0
	# 		game_end = True

	# 	elif (current_state in self.mount) or (current_state in self.coins):
	# 		new_state = current_state
	# 		reward = -1000
	# 		game_end = True

	# 	else:
	# 		temp_x = self.expl_x
	# 		temp_y = self.expl_y
	# 		temp_z = self.expl_z

	# 		# determine a potential next state
	# 		if action == 0:  # action is 'N'
	# 			if temp_y == 0:
	# 				temp_y = 0
	# 			else:
	# 				temp_y = temp_y - 1

	# 		elif action == 1:  # action is 'E'
	# 			if temp_x == 7:
	# 				temp_x = 7
	# 			else:
	# 				temp_x = temp_x + 1

	# 		elif action == 2:  # action is 'S'
	# 			if temp_y == 7:
	# 				temp_y = 7
	# 			else:
	# 				temp_y = temp_y + 1

	# 		else:  # action is 'W'
	# 			if temp_x == 0:
	# 				temp_x = 0
	# 			else:
	# 				temp_x = temp_x - 1

	# 		# recalculate the new state
	# 		new_state = self.get_state_index(temp_x, temp_y, temp_z)

	# 		# check to see if coins can be picked up
	# 		if new_state in self.coins:
	# 			temp_z = 1  # shift to second level grid space
	# 			new_state = self.get_state_index(temp_x, temp_y, temp_z)
	# 			reward = 15
	# 			game_end = False

	# 		elif new_state in self.mount:
	# 			temp_x = self.expl_x
	# 			temp_y = self.expl_y
	# 			temp_z = self.expl_z
	# 			new_state = self.get_state_index(temp_x, temp_y, temp_z)
	# 			reward = -1
	# 			game_end = False

	# 		elif new_state in self.loss:      # you lose
	# 			reward = -30
	# 			game_end = True

	# 		elif new_state in self.win:     # you won
	# 			reward = 30
	# 			game_end = True

	# 		else:
	# 			reward = -1
	# 			game_end = False

	# 		self.expl_x = temp_x
	# 		self.expl_y = temp_y
	# 		self.expl_z = temp_z

	# 	return new_state, reward, game_end


	# def get_state_index(self, x, y, z):
	# 	x_idx = x
	# 	y_idx = 8 * y
	# 	z_idx = 64 * z
	# 	return x_idx + y_idx + z_idx   # ranges from 0 to 127


	def check_collisions(self):
		if pg.sprite.spritecollide(self.player, self.obstacles, False):
			print(f"Collision!{self.player.grid_pos}")
			return True
		return False
	
		# self.grid_image = load_image('lanes2.png').convert_alpha()
		# self.grid_image = pg.transform.scale(self.grid_image, (self.WINDOW_WIDTH, self.WINDOW_HEIGHT))

		# self.all_sprites = pg.sprite.Group()
		# self.all_sprites.add(self.player)

		# self.create_obstacles()
		