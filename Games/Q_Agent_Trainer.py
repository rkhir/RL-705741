import time
import pygame as pg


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


def drain_event_queue():
    # Drain Event Queue
    for event in pg.event.get():
        if event.type == pg.QUIT:
            return
