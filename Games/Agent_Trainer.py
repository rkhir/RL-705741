import sys
import time
import pygame as pg
from Environment.Environment import Highway_Environment


def train_agent(agent, exp_params, window_params):
	environment = Highway_Environment(window_params)
	for episode_number in range(0, exp_params["NUM_EPISODES"]):
		environment = generate_episode(agent, environment)



def generate_episode(agent, environment):

	frame = 0
	game_end = False

	environment.reset()

	while not game_end:
		
		current_action = agent.select_action()
		new_state_index, reward, game_end = environment.execute_action(current_action)
		
		time.sleep(.05)
	
		# new_state, reward, game_end = environment.execute_action(current_action)

		frame = frame + 1

	return environment

def select_action():

	# By default do not move
	current_action = 0

	# Detect Key Presses
	for event in pg.event.get():
		if event.type == pg.QUIT:
			return
		elif event.type == pg.KEYDOWN:  
			if event.key == pg.K_UP:
				current_action = 1
			elif event.key == pg.K_RIGHT:
				current_action = 2
			elif event.key == pg.K_DOWN:
				current_action = 3
			elif event.key == pg.K_LEFT:
				current_action = 4

	return current_action