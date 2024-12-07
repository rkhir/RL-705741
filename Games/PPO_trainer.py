import json
import time
import pygame as pg
from Agents.PPO.ppoAgent import PpoAgent, MetricsVisualizer
from environment.Environment import Highway_Environment
import numpy as np
import matplotlib.pyplot as plt
from Games.Q_Agent_Trainer import drain_event_queue
import os
import gc
import copy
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


def none_ware(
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
        while not done and eps_len < 90:
            eps_len += 1
            n_steps +=1
            drain_event_queue()
            #with torch.no_grad():
            action, prob, val = agent.get_action(observation)

            next_observation, reward, done, car_distance = environment.none_aware(action)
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
            if car_distance[1] and car_distance[0] <= 2:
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
                    reward=score, length=eps_len, success=is_win, is_risky=np.mean(np.array(risky_moves)), eps_distances=np.mean(np.array(eps_distances))
                )
                agent.agent_metrics.save_eps_entropy()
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


def aware(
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
    n_steps = 0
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
        risky_moves = []
        eps_distances = []

        while not done and eps_len < 90:
            eps_len += 1
            n_steps +=1
            drain_event_queue()
            #with torch.no_grad():
            action, prob, val = agent.get_action(observation)

            next_observation, reward, done, car_distance = environment.aware(action)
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
            if car_distance[1] and car_distance[0] <= 2:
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
                    reward=score, length=eps_len, success=is_win, is_risky=np.mean(np.array(risky_moves)), eps_distances=np.mean(np.array(eps_distances))
                )
        agent.agent_metrics.save_eps_entropy()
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
    gc.collect()
    #plt.show()
    return agent.agent_metrics.get_all(), experiment_name


def train_ppo(environment: Highway_Environment,
              config, window_size = 30,):

    methods_names = config['method_names']
    metrics = {}
    n_agents = config.get('n_agents', 1)
    for method in methods_names:
        metrics[method] = {}
        all_wins = []
        all_risky = []
        all_distances = []
        all_entropy = []
        all_actions = []
        for i_agent in range(n_agents):
            print(f'Starting {method} agent {i_agent}...')
            if method == 'aware':
                results, _ = aware(environment, config, method)
            else:
                results, _ = none_ware(environment, config, method)

            all_risky.append(results['episode_metrics']['is_risky_move'])
            all_distances.append(results['episode_metrics']['car_distance'])
            all_wins.append(results['episode_metrics']['episode_success'])
            all_actions.append(results['action_metrics']['all_eps_action_distributions'])
            all_entropy.append(np.array(results['training_metrics']["eps_entropy"]))
            gc.collect()
        metrics[method] = {
            'all_risky': all_risky,
            'all_distances': all_distances,
            'all_wins': all_wins,
            'all_entropy': all_entropy,
            'all_action_dist': all_actions,
            'exp_name': _
        }
        import copy
        date = convert_numpy(copy.deepcopy(metrics[method]))
        with open(os.path.join('PPO-results/'+_, f'{method}_{n_agents}_agents_metrics.json'), 'w') as file:
            json.dump(date, file, indent=4,)
    # get all avg metrics

    avg_metrics = {}
    for method_name in metrics.keys():
        agents_metrics = metrics[method_name]
        all_wins = convolve_multiple(agents_metrics['all_wins']) #[np.convolve(x, np.ones(window_size), "valid") / window_size for x in ]
        avg_win_percentages_across_agents = np.mean(all_wins, axis=0)

        all_entropy = convolve_multiple(agents_metrics['all_entropy'])
        avg_entropy_across_agents = np.mean(all_entropy, axis=0)

        all_risky = convolve_multiple(agents_metrics['all_risky']) #[np.convolve(x, np.ones(window_size), "valid") / window_size for x in agents_metrics['all_risky']]
        avg_risky_moves_agents = np.mean(all_risky, axis=0)

        all_distances = convolve_multiple(agents_metrics['all_distances']) #[np.convolve(x, np.ones(window_size), "valid") / window_size for x in agents_metrics['all_distances']]

        avg_distances_agents = np.mean(all_distances, axis=0)

        all_action_dist = agents_metrics['all_action_dist']
        max_steps = max(len(episode) for episode in all_action_dist)
        padded_data = np.full((len(all_action_dist), max_steps, 5), np.nan)
        for i, episode in enumerate(all_action_dist):
            padded_data[i, :len(episode)] = episode
        all_action_dist = padded_data
        avg_metrics[method_name] = {
            'all_distances': all_distances,
            'all_wins': all_wins,
            'all_risky': all_risky,
            'all_entropy': all_entropy,
            'avg_entropy_across_agents': avg_entropy_across_agents,
            'avg_risky_moves_agents': avg_risky_moves_agents,
            'avg_win_percentages_across_agents': avg_win_percentages_across_agents,
            'avg_distances_agents': avg_distances_agents,
            'all_action_dist': all_action_dist
        }
        exp_name = agents_metrics['exp_name']
        date = convert_numpy(copy.deepcopy(avg_metrics[method_name]))
        with open(os.path.join('PPO-results/'+exp_name, f'{method_name}_{n_agents}_avg_metrics.json'), 'w') as file:
            json.dump(date, file, indent=4,)


def convolve_multiple(arrays, window_size=30):
    arrays = [np.array(array) for array in arrays]
    max_size = max(array.shape[0] for array in arrays)
    padded_arrays = [np.pad(array, (0, max_size - array.shape[0]), mode='constant', constant_values=np.nan)
                     for array in arrays]
    stacked = np.stack(padded_arrays)
    mean_array = np.nanmean(stacked, axis=0)
    convolved = np.convolve(mean_array, np.ones(window_size) / window_size, mode='valid')
    return convolved, mean_array


def convert_numpy(data):
    if isinstance(data, dict):
        return {k: convert_numpy(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [convert_numpy(x) for x in data]
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, np.integer):
        return int(data)
    elif isinstance(data, np.floating):
        return float(data)
    return data
