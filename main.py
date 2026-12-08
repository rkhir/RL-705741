import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent
import json
from Environment.Environment import Highway_Environment
from Games.Q_Agent_Trainer import train_agent
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
torch.manual_seed(10)
np.random.seed(0)


from Plotting import (
    plot_percent_state_actions_visited_line_chart,
    plot_window_aggregates,
)
from Games.PPO_trainer import train_ppo


def load_config():
    config = {}
    with open('./Agents/PPO/config.json', 'r') as conf:
        config = json.load(conf)
    return config

agent_type = "Q-L"
config = load_config()

# Configurable Experiment Parameters
experiment_name = "Exp1"

# Configurable experiment parameters
exp_params = {}
exp_params["NUM_AGENTS"] = 3
exp_params["WINDOW_SIZE"] = 3
exp_params["NUM_EPISODES"] = 1000

# Configurable Window Parameters
window_params = {}
window_params["NUM_CAR_LANES"] = config.get('car_lanes')  # Controls Num Highway Y Blocks

# Ignore for now
plot_params = {}
plot_params["WINDOW_SIZE"] = exp_params["WINDOW_SIZE"]
percent_explore_plot_range = (0, exp_params["NUM_EPISODES"])
aggregates_plot_range = (0, plot_params)


def main():
    pg.init()
    environment = Highway_Environment(window_params)

    if agent_type == "manual_control":
        agent_class = Player()
    elif agent_type == "Q-Learning":
        agent_class = QAgent
        trained_agents = train_agents(agent_class, environment, exp_params)
        plot_percent_state_actions_visited_line_chart(
            trained_agents,
            percent_explore_plot_range,
            exp_params,
            experiment_name + "_Q",
            r"Q-Learning Agent % of State-Actions Visited",
            "Episode #",
            r"Percent of States Visited",
        )
    else:
        train_ppo(environment, config)


def train_agents(agent_class, environment, exp_params):
    trained_agents = []
    for agent_number in range(0, exp_params["NUM_AGENTS"]):
        agent = agent_class(exp_params, environment.state_params)
        trained_agent = train_agent(environment, agent, exp_params)
        trained_agents.append(trained_agent)
    return trained_agents


def plot_metrics(locations, window_size=30):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    fig.subplots_adjust(top=0.9)  # Make room for title

    metrics = {}
    wins = []
    for location, name in locations:
        with open(location, 'r') as file:
            agents_metrics = json.load(file)
            metrics[name] = agents_metrics
        _eps_success = agents_metrics['all_wins']
        _eps_risks = agents_metrics['all_risky']
        _all_entropy = agents_metrics['all_entropy']
        _eps_car_distances = agents_metrics['all_distances']

        _all_actions = agents_metrics['all_action_dist']

        color = None
        avg_colr = 'blue'
        if name == 'non-aware':
            color = 'orange'
            avg_colr = 'darkgoldenrod'
            name = 'Unaware'
        else:
            name = 'Aware'
        test = [np.mean(agent_wins) for agent_wins in _eps_success]
        wins.append((name, test))
        axs[0, 0].plot(_eps_risks, label=name, color= color)

        axs[0, 0].axhline(agents_metrics['avg_risky_moves_agents'],linestyle='--', color= avg_colr, label=f'mean {name}')

        axs[0, 1].plot(_eps_car_distances, label= name, color= color)
        axs[0, 1].axhline(agents_metrics['avg_distances_agents'], linestyle='--', color= avg_colr, label=f'mean {name}')

        axs[1, 0].plot(_eps_success, label= name, color= color)
        axs[1, 0].axhline(agents_metrics['avg_win_percentages_across_agents'], linestyle='--', color= avg_colr, label=f'mean {name}')

        axs[1, 1].plot(_all_entropy, label= name, color= color)
        axs[1, 1].axhline(agents_metrics['avg_entropy_across_agents'], linestyle='--', color= avg_colr, label=f'mean {name}')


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

    axs[1, 1].set_title('Mean action Entropy (Reward Aware/Unaware)')
    axs[1, 1].set_xlabel('Action in Episode')
    axs[1, 1].set_ylabel('Mean Entropy')
    axs[1, 1].grid(True)
    axs[1, 1].legend()

    fig.suptitle('Risk-Aware Reward vs Risk Unaware Basic Reward  | Ten PPO Agents')
    plt.tight_layout()
    #for _ in exp_names:
    plt.savefig(os.path.join(os.path.dirname(locations[0][0]), 'compare_metrics.png'))
    plt.show()
    for name, agent_mean_win in wins:
        color = None
        if name == 'Unaware':
            color = 'g'
        plt.scatter(range(len(agent_mean_win)), agent_mean_win,color=color, label=name)
        #plt.scatter(range(len(mean_wins_q_agents)), mean_wins_q_agents, color='b', label= 'Q-Learning')
        plt.title(f'Risk Aware Reward/Unaware Mean Winning \n Percentage per Agent')
        plt.xlabel('Agent')
        plt.ylabel('Mean Winning %')
        plt.legend(loc='lower right')
        plt.grid(True)
        plt.savefig(os.path.join(os.path.dirname(locations[0][0]), 'meanWin_rate.png'))
    plt.show()


if __name__ == "__main__":
    #main()

    locations = [
        ('PPO-results/10_lanes_205_episodes_aware/aware_10_avg_metrics.json', 'aware'),
        ('PPO-results/10_lanes_205_episodes_none_aware/none_aware_10_avg_metrics.json', 'non-aware')
    ]
    plot_metrics(locations)
