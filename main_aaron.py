import pygame as pg
from Agents.Player import Player
from Agents.Tabular.QAgent import QAgent

from Environment.Environment import Highway_Environment
from Games.Q_Agent_Trainer import train_agent

from Plotting import (
    plot_percent_state_actions_visited_line_chart,
    plot_window_aggregates,
)
from Games.PPO_trainer import train_ppo

agent_type = "Q-Learning"


# Configurable Experiment Parameters
experiment_name = "Exp1"

# Configurable experiment parameters
exp_params = {}
exp_params["NUM_AGENTS"] = 2
exp_params["WINDOW_SIZE"] = 30
exp_params["NUM_EPISODES"] = 500
exp_params["AGENT_TYPE"] = agent_type

# Configurable Window Parameters
window_params = {}
window_params["NUM_CAR_LANES"] = 6  # Controls Num Highway Y Blocks

# Ignore for now
# plot_params = {}
# plot_params["WINDOW_SIZE"] = exp_params["WINDOW_SIZE"]
# plot_params["NUM_EPISODES"] = exp_params["NUM_EPISODES"]
# plot_params["NUM_AGENTS"] = exp_params["NUM_AGENTS"]

percent_explore_plot_range = (0, exp_params["NUM_EPISODES"])
aggregates_plot_range = (0, exp_params["NUM_EPISODES"]-exp_params["WINDOW_SIZE"])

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
        plot_window_aggregates(
            trained_agents,
            exp_params,
            aggregates_plot_range,
            experiment_name + "_Q",
            r"Q-Learning Agent Window Aggregates For Previous 30 Episodes",
        )



    # else:
    #     train_ppo(environment)


def train_agents(agent_class, environment, exp_params):
    trained_agents = []
    for agent_number in range(0, exp_params["NUM_AGENTS"]):
        agent = agent_class(exp_params, environment.state_params)
        trained_agent = train_agent(environment, agent, exp_params)
        trained_agents.append(trained_agent)
    return trained_agents


if __name__ == "__main__":
    main()
