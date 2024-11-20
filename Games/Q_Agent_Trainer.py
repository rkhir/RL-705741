import sys
import time
import numpy as np
import pygame as pg
from Agents.PPO.ppoAgent import PpoAgent
from environment.Environment import Highway_Environment

TIME_DELAY = 0.1
DISPLAY = True

def train_agent(environment, agent, exp_params):
	
	for episode_number in range(0, exp_params["NUM_EPISODES"]):

		print("Episode {}".format(episode_number))
		environment, agent, trajectory_path = generate_episode(environment, agent)

		final_state = trajectory_path[-1][0][0]

		agent.set_perc_state_actions_visited(episode_number)
		agent.set_episodes_won(episode_number, final_state)
		agent.set_episode_reward_sum(trajectory_path, episode_number)

		# if episode_number == 950:
		# 	DISPLAY = True

	return agent


def generate_episode(environment, agent):
	frame = 0
	game_end = False
	trajectory_path = []

	current_state = environment.reset()
	while not game_end:
		# Drain event queue to not overload pygame - will freeze if not
		drain_event_queue()

		action = agent.select_action(current_state)
		state_action = (current_state, action)

		new_state, reward, game_end = environment.execute_action(action)

		agent.update_q(current_state, action, new_state, reward)

		trajectory_path.append((state_action, reward))
		agent.set_state_action_visited(current_state, action)

		current_state = new_state

		frame = frame + 1

		if DISPLAY:
			pg.display.update()
			time.sleep(TIME_DELAY)

	return environment, agent, trajectory_path


def process_state(state_string, n_obstacles, highway_h, highway_w):
	state_size = n_obstacles + 2
	state = np.zeros(state_size, dtype=np.float32)

	for i in range(n_obstacles):
		state[i] = np.int64(state_string[i])
		state[i] = state[i]/highway_w

	state[-2] = np.int64(state_string[-2])/highway_w
	state[-1] = np.int64(state_string[-1])/highway_h

	return state


def train_ppo(environment: Highway_Environment, window_params, batch_size=60,):
	n_actions = 5
	n_obstacles = environment.world_sprites.num_vehicles
	agent = PpoAgent(n_actions=n_actions, input_dims=n_obstacles + 2, batch_size=batch_size)
	n_games = 20
	for i in range(n_games):
		observation = environment.reset()
		done = False
		score = 0
		observation = process_state(str(observation), n_obstacles, environment.world_sprites.HIGHWAY_HEIGHT,  environment.world_sprites.WINDOW_WIDTH)
		while not done:
			drain_event_queue()
			#print(observation)
			#print(type(observation))
			action, prob, val = agent.get_action(observation)

			next_observation, reward, done  = environment.execute_action(action)
			next_observation = process_state(str(next_observation), n_obstacles, environment.world_sprites.HIGHWAY_HEIGHT,  environment.world_sprites.WINDOW_WIDTH)

			agent.experience_q.add_experience(observation, action, prob, val,
											  reward, done)

			observation = next_observation
			score += reward

			if agent.experience_q.get_q_size() >= batch_size:
				agent.learn()

		if i % 100 == 0:
			window_params["DISPLAY"] = True


def drain_event_queue():
	# Drain Event Queue
	for event in pg.event.get():
		if event.type == pg.QUIT:
			return
