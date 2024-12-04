
import os
import time
import json

import numpy as np
import pygame as pg

from Results.Post_Processing import write_agent_results

TIME_DELAY = 0.09
DISPLAY = False


def train_q_agent(environment, agent, agent_number, exp_params):
    
    display = False
    for episode_number in range(0, exp_params["NUM_EPISODES"]):

        print("Episode {}".format(episode_number))
        display = toggle_display(display)
        environment, agent, trajectory_path = generate_episode(environment, agent, display)

        final_state = trajectory_path[-1][0][0]

        # Set Episode Metrics
        agent.set_perc_state_actions_visited(episode_number)
        agent.set_episodes_won(episode_number, final_state)
        agent.set_episode_reward_sum(trajectory_path, episode_number)

        toggle_display(display)

    agent.set_window_perc_win_avg()
    agent.set_window_reward_avg()

    write_agent_results(agent, agent_number, exp_params["OUTPUT_DIR"])


def generate_episode(environment, agent, display):
    
    frame = 0
    game_end = False
    trajectory_path = []

    current_state_str = environment.reset()
    current_state = int(current_state_str)
    while not game_end:
    
        # Drain event queue to not overload pygame - will freeze if not
        drain_event_queue()

        action = agent.select_action(current_state)
        state_action = (current_state, action)

        new_state_str, reward, game_end, car_distance = environment.execute_action(action)
        new_state = int(new_state_str)

        agent.update_q(current_state, action, new_state, reward)

        trajectory_path.append((state_action, reward))
        agent.set_state_action_visited(current_state, action)
        
        current_state = new_state

        environment.world_sprites.draw_status_bar(get_current_reward_sum(trajectory_path))
        frame = frame + 1

        display = toggle_display(display)
        if display:
            pg.display.update()     
            time.sleep(TIME_DELAY)

    # Append final state
    final_reward = 0
    state_action = (current_state, )
    trajectory_path.append((state_action, final_reward))

    return environment, agent, trajectory_path

def get_current_reward_sum(trajectory_path):
    reward_sum = 0
    for move in trajectory_path:
        reward_sum = reward_sum + move[1]
    return reward_sum

def drain_event_queue():
    # Drain Event Queue
    for event in pg.event.get():
        if event.type == pg.QUIT:
            return False

def toggle_display(display: bool):
    # Drain Event Queue
    for event in pg.event.get():
        if event.type == pg.KEYDOWN:
            if display:
                return False
            else:
                return True
    return display
