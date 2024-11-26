import time
import pygame as pg

from Agents.PPO.ppoAgent import PpoAgent, MetricsVisualizer
from environment.Environment import Highway_Environment
import numpy as np
import matplotlib.pyplot as plt
from Games.Q_Agent_Trainer import drain_event_queue


TIME_DELAY = 0.1
DISPLAY = False


def process_state(state_string, n_obstacles, highway_h, highway_w):
    state_size = n_obstacles + 2
    state = np.zeros(state_size, dtype=np.float32)

    for i in range(n_obstacles):
        state[i] = np.int64(state_string[i])
        state[i] = state[i] / highway_w

    #state[-2] = np.int64(state_string[-2]) / highway_w
    #state[-1] = np.int64(state_string[-1]) / highway_h

    agent_pos = state_string[n_obstacles:]
    state[-2] = np.int64(agent_pos[0]) / highway_w
    state[-1] = np.int64(agent_pos[1:]) / highway_h
    #print(f' final state {state}\noriginal state {state_string} ') #\n  gent pos {agent_pos} \n ===========)
    return state


def plot_learning_curve(x, scores, figure_file):
    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i - 100) : (i + 1)])
    plt.plot(x, running_avg)
    plt.title("Running average of previous 100 scores")
    plt.savefig(figure_file)


def train_ppo(
    environment: Highway_Environment,
    batch_size=30,
):
    n_actions = 5
    n_obstacles = environment.world_sprites.num_vehicles
    agent = PpoAgent(
        n_actions=n_actions, input_dims=n_obstacles + 2, batch_size=batch_size
    )
    episodes = 400
    learn_itr = 0
    eps_scores = []
    eps_avg_score = []

    for i in range(episodes):
        observation = environment.reset()
        done = False
        score = 0
        best_score = 0
        observation = process_state(
            str(observation),
            n_obstacles,
            environment.world_sprites.HIGHWAY_HEIGHT,
            environment.world_sprites.WINDOW_WIDTH,
        )
        eps_len = 0
        while not done:
            eps_len += 1
            drain_event_queue()

            action, prob, val = agent.get_action(observation)

            next_observation, reward, done = environment.execute_action(action)
            next_observation = process_state(
                str(next_observation),
                n_obstacles,
                environment.world_sprites.HIGHWAY_HEIGHT,
                environment.world_sprites.WINDOW_WIDTH,
            )

            agent.experience_q.add_experience(
                observation, action, prob, val, reward, done
            )

            observation = next_observation
            score += reward

            if agent.experience_q.get_q_size() >= batch_size:
                agent.learn()
                learn_itr += 1

            if DISPLAY:
                pg.display.update()
                time.sleep(TIME_DELAY)
            environment.world_sprites.draw_status_bar(score)
            if done:
                if reward <= -1:
                    is_win = 0
                else:
                    is_win = 1

                agent.agent_metrics.update_episode_metrics(
                    reward=score, length=eps_len, success=is_win
                )
        eps_scores.append(score)
        eps_avg_score.append(np.mean(eps_scores[-100:]))
        # mean_avg_score = np.mean(eps_avg_score)
        if score > best_score:
            best_score = score

        print(
            f"episode {i}, score { score}, mean running avg score {np.mean(eps_avg_score)}, best score {best_score} ,learning_steps {learn_itr}"
        )

    print(agent.agent_metrics.get_metric_summary())
    x = [i + 1 for i in range(len(eps_scores))]
    plot_learning_curve(x, eps_scores, "./learning_curve.png")
    vis = MetricsVisualizer(agent.agent_metrics)
    training_fig = vis.plot_training_curves()
    advanced_fig = vis.plot_advanced_metrics()
    win_rate = vis.plot_winning_rate()
    plt.show()
