import os
import json
import time

import numpy as np
import pygame as pg
import matplotlib.pyplot as plt

from Agents.PPO.ppoAgent import PpoAgent, MetricsVisualizer
from environment.Environment import Highway_Environment

from Games.Q_Agent_Trainer import drain_event_queue

def process_state(state_string, n_obstacles, highway_h, highway_w):
    state_size = n_obstacles + 2
    state = np.zeros(state_size, dtype=np.float32)

    for i in range(n_obstacles):
        state[i] = np.int64(state_string[i])
        state[i] = state[i] #/ highway_w

    #state[-2] = np.int64(state_string[-2]) / highway_w
    #state[-1] = np.int64(state_string[-1]) / highway_h

    agent_pos = state_string[n_obstacles:]
    state[-2] = np.int64(agent_pos[0]) #/ highway_w
    state[-1] = np.int64(agent_pos[1:]) #/ highway_h
    #print(f' final state {state}\noriginal state {state_string} ') #\n  gent pos {agent_pos} \n ===========)
    return state


def plot_learning_curve(x, scores, figure_file):
    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i - 100) : (i + 1)])
    plt.plot(x, running_avg)
    plt.title("Running average of previous 100 scores")
    plt.savefig(figure_file)


def train_ppo1(
    environment: Highway_Environment,
    config,
    method_name='aware'
):
    batch_size = config.get('batch_size', 30)
    n_actions = 5
    n_obstacles = environment.world_sprites.num_vehicles
    agent = PpoAgent(
        n_actions=n_actions, input_dims=n_obstacles + 2, batch_size=batch_size, n_epoches=int(config['n_epochs'])
    )

    if config['play']:
        agent.load_agents()

    TIME_DELAY = 0.1
    DISPLAY = config.get('display', False)

    episodes = config.get('episodes', 120)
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
            environment.world_sprites.HIGHWAY_BLOCK_HEIGHT,
            environment.world_sprites.BLOCK_WIDTH,
        )
        eps_len = 0
        n_steps = 0
        risky_moves = []
        eps_distances = []
        while not done: #and eps_len < 50:
            eps_len += 1
            n_steps +=1
            drain_event_queue()
            #with torch.no_grad():
            action, prob, val = agent.get_action(observation)

            next_observation, reward, done, car_distance = environment.aware(action)#(method_name, action)
            next_observation = process_state(
                str(next_observation),
                n_obstacles,
                environment.world_sprites.HIGHWAY_BLOCK_HEIGHT,
                environment.world_sprites.BLOCK_WIDTH,
            )
            if not config['play']:
                agent.experience_q.add_experience(
                    observation, action, prob, val, reward, done
                )
            is_risky = 0
            if car_distance[1]: #reward <= -20 and :
                is_risky = 1
            risky_moves.append(is_risky)
            eps_distances.append(car_distance[0])
            observation = next_observation
            score += reward

            if not config['play'] and agent.experience_q.get_q_size() >= batch_size:
                agent.learn()
                learn_itr += 1

            if DISPLAY:
                pg.display.update()
                time.sleep(TIME_DELAY)
            environment.world_sprites.draw_status_bar(score)
            if done:
                if reward <= 0:
                    is_win = 0
                else:
                    is_win = 1

                agent.agent_metrics.update_episode_metrics(
                    reward=score, length=eps_len, success=is_win, is_risky=risky_moves, eps_distances=eps_distances
                )
        eps_scores.append(score)
        eps_avg_score.append(np.mean(eps_scores[-100:]))
        # mean_avg_score = np.mean(eps_avg_score)
        if score > best_score:
            best_score = score

        print(
            f"episode {i}, score { score}, mean running avg score {np.mean(eps_avg_score)}, best score {best_score} ,learning_steps {learn_itr}"
        )
    if not config['play']:
        agent.save_agents()
    print(agent.agent_metrics.get_metric_summary())
    x = [i + 1 for i in range(len(eps_scores))]
    plot_learning_curve(x, eps_scores, "./learning_curve.png")
    num_lanes = config.get('car_lanes')
    experiment_name = str(config['ex_name']).replace('!', str(num_lanes))
    experiment_name = experiment_name.replace('*', str(episodes))
    experiment_name = experiment_name + '_' + method_name
    vis = MetricsVisualizer(agent.agent_metrics, experiment_name)
    win_rate = vis.plot_winning_rate()
    training_fig = vis.plot_training_curves()
    advanced_fig = vis.plot_advanced_metrics()
    #plt.show()
    return agent.agent_metrics.get_all(), experiment_name


def train_ppo(environment: Highway_Environment,
              config, window_size = 30,):

    methods_names = config['method_names']
    exp_names = []

    metrics = {}
    n_agents = config.get('n_agents', 1)
    for method in methods_names:
        metrics[method] = []
        for i_agent in range(n_agents):
            print(f'Starting {method} agent {i_agent}...')
            results, _ = train_ppo1(environment, config, method)
            metrics[method].append(results)
        exp_names.append((_, method))
        with open(os.path.join('PPO-results/'+_, f'{method}_{n_agents}_agents_metrics.json'), 'w') as file:
            json.dump(metrics[method], file, indent=4,)

    avg_metrics = {}
    for key, exp_name in zip(metrics.keys(), exp_names):
        _metrics = metrics[key]

        all_agents_win_rate = []

        all_agents_risky_moves = [np.sum(metric['episode_metrics']['is_risky_move']) for metric in _metrics]
        all_agents_risky_moves = np.sum(all_agents_risky_moves, axis=0)
        all_agents_risky_moves = np.convolve(all_agents_risky_moves, np.ones(window_size)/window_size, 'valid')

        all_agents_distances = [np.sum(metric['episode_metrics']['car_distance']) for metric in _metrics]
        all_agents_distances = np.sum(all_agents_distances, axis=0)
        all_agents_distances = np.convolve(all_agents_distances, np.ones(window_size)/window_size, 'valid')

        #all_agent_entropy = [metric['action_metrics']['action_entropy'] for metric in _metrics]
        #all_agent_entropy = np.sum(all_agent_entropy, axis=0)
        #all_agent_entropy = np.convolve(all_agent_entropy, np.ones(window_size)/window_size, 'valid')
        agent_risk = []
        agent_distance = []
        for agent_metric in _metrics:
            _eps_success = agent_metric['episode_metrics']['episode_success']
            win_rate = []
            for i in range(window_size, len(_eps_success) + 1):
                # Take last window_size elements and calculate their mean
                window = _eps_success[i - window_size:i]
                rate = sum(window) / window_size
                win_rate.append(rate)
            all_agents_win_rate.append(win_rate)

            risk_count = 0
            for eps_risk in agent_metric['episode_metrics']['is_risky_move']:
                risk_count += eps_risk
            agent_risk.append(risk_count)

            dis_count = 0

            for eps_dis in agent_metric['episode_metrics']['car_distance']:
                dis_count += eps_dis
            agent_distance.append(dis_count)
        all_agents_win_rate = np.sum(all_agents_win_rate, axis=0)
        all_agents_risky_moves = np.convolve(all_agents_win_rate, np.ones(window_size)/window_size, 'valid')

            # all agents risky moved
            #_eps_risks = metric['episode_metrics']['is_risky_move']
            #risky_moves = [sum(episode) for episode in _eps_risks]
            #all_agents_risky_moves.append(risky_moves)
            # all agents avg distances
            #_eps_car_distances = metric['episode_metrics']['car_distance']
            #avg_distances = [np.mean(episode_distances) for episode_distances in _eps_car_distances]
            #all_agents_distances.append(avg_distances)

        avg_metrics[key] = {
            'all_agent_entropy': all_agent_entropy,
            'all_agents_distances': all_agents_distances,
            'all_agents_win_rate': all_agents_win_rate,
            'all_agents_risky_moves': all_agents_risky_moves
        }
        with open(os.path.join('PPO-results/'+exp_name[0], f'{exp_name[1]}_{n_agents}_avg_metrics.json'), 'w') as file:
            json.dump(avg_metrics[key], file, indent=4,)


def plot_metrics(locations, window_size):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    metrics = {}
    for location in locations:
        with open(location, 'r') as file:
            key_name = os.path.basename(location)
            key_name = key_name.split('_')
            exp_metrics =  json.load(file)
            key_name = key_name.replace('_', ' ')
            json.load(file)

    for label, _metrics in metrics:
        _eps_success = _metrics['episode_metrics']['episode_success']
        win_rate = []
        for i in range(window_size, len(_eps_success) + 1):
            # Take last window_size elements and calculate their mean
            window = _eps_success[i - window_size:i]
            rate = sum(window) / window_size
            win_rate.append(rate)
        _eps_risks = _metrics['episode_metrics']['is_risky_move']
        risky_moves = [sum(episode) for episode in _eps_risks]
        #risky_moves_mv_avg = np.convolve(risky_moves, np.ones(window)/window, mode='valid')
        _eps_car_distances = _metrics['episode_metrics']['car_distance']
        avg_distances = [np.mean(episode_distances) for episode_distances in _eps_car_distances]
        avg_distances_mv_avg = np.convolve(avg_distances, np.ones(window_size)/window_size, mode='valid')

        axs[0, 0].plot(risky_moves, label= label)
        axs[0, 1].plot(avg_distances, label= label)
        axs[1, 0].plot(win_rate, label= label)

    axs[0, 0].set_title('Risky Moves per Episode')
    axs[0, 0].set_xlabel('Episode')
    axs[0, 0].set_ylabel('Number of Risky Moves')
    axs[0, 0].grid(True)
    axs[0, 0].legend()

    axs[0, 1].set_title('Avg Car (Manhattan) Distance per Episode')
    axs[0, 1].set_xlabel('Episode')
    axs[0, 1].set_ylabel('Avg Distance')
    axs[0, 1].grid(True)
    axs[0, 1].legend()

    axs[1, 0].set_title('Winning Rate over Epis')
    axs[1, 0].set_xlabel('Episode (Windows of {})'.format(window_size))
    axs[1, 0].set_ylabel('Win Rate')
    axs[1, 0].grid(True)
    axs[1, 0].legend()
    for _ in exp_names:
        plt.savefig(os.path.join('PPO-results/'+_, 'compare_metrics.png'))
    plt.show()
