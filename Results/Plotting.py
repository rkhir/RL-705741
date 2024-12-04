import os
import json

import pandas as pd
import numpy as np
import seaborn as sns

import matplotlib.pyplot as plt

from scipy import stats

from matplotlib.ticker import MultipleLocator, AutoMinorLocator

from statsmodels.stats.weightstats import ztest as ztest


exp_config_file = os.path.join(os.getcwd(), "Results\\10_Lanes\\PPO\\experiment_params.json")

# aggregates_plot_range = (0, exp_params["NUM_EPISODES"]-exp_params["WINDOW_SIZE"])

plt.rcParams["figure.constrained_layout.use"] = True


def main():

    # Read Experiment Configuration from File
    with open(exp_config_file) as json_file:
        exp_params = json.load(json_file)
    
    expl_plot_range = (0, exp_params["num_episodes"])

    # Win Percentage
    # Load Merged Agent Results from File
    win_file = os.path.join(os.getcwd(), "Results", exp_params["exp_name"],
                            exp_params["agent_type"], "Win_Perc.csv")
    
    win_df = pd.read_csv(win_file)

    agent_cols = win_df.columns[1:]
    win_df = pd.melt(win_df, id_vars='Episode_Number', var_name="Agent_Num", 
                     value_vars=agent_cols, value_name='y_val')

    y_label = "Windowed Win Percentage"

    filename = os.path.join(exp_params["output_dir"], "Win_Plot")
    plot_exploration(win_df, expl_plot_range, 
                     exp_params, filename, 
                     r"Win Percentage", y_label)

    # Cum Reward
    # Load Merged Agent Results from File
    reward_file = os.path.join(os.getcwd(), "Results", exp_params["exp_name"],
                            exp_params["agent_type"], "Cum_Reward.csv")
    
    reward_df = pd.read_csv(reward_file)

    agent_cols = reward_df.columns[1:]
    reward_df = pd.melt(reward_df, id_vars='Episode_Number', var_name="Agent_Num", 
                        value_vars=agent_cols, value_name='y_val')

    y_label = "Windowed Cumulative Reward"

    filename = os.path.join(exp_params["output_dir"], "Reward_Plot")
    plot_exploration(reward_df, expl_plot_range, 
                     exp_params, filename, 
                     r"Episode Rewards", y_label)


    # # Load Merged Agent Results from File
    # exploration_file = os.path.join(os.getcwd(), "Results", exp_params["exp_name"],
    #                                 exp_params["AGENT_TYPE"], "States_Explored.csv")

    # expl_df = pd.read_csv(exploration_file)

    # agent_cols = expl_df.columns[1:]
    # expl_df = pd.melt(expl_df, id_vars='Episode_Number', var_name="Agent_Num", 
    #                   value_vars=agent_cols, value_name='y_val')

    # y_label = "Percent of State-Actions Explored"

    # plot_exploration(expl_df, expl_plot_range, 
    #                  exp_params, "Expl_Plot", 
    #                  r"Percent of States Visited", y_label)

    #  # Read Experiment Configuration from File
    # with open(exp_config_file) as json_file:
    #     exp_params = json.load(json_file)


def plot_exploration(expl_df, episode_range, 
                     params, filename, plot_name, y_label):

    fig, axs = plt.subplots(1, figsize=(15, 10))

    sns.lineplot(data=expl_df, x="Episode_Number", y="y_val", errorbar=('ci', 95))

    fig.suptitle(plot_name, fontname="Times New Roman", fontsize=32)
    fig.supxlabel("Episode Number", fontname="Times New Roman", fontsize=24)
    fig.supylabel("Percent of State-Actions Explored", fontname="Times New Roman", fontsize=24)

    axs.set_title(y_label, fontsize=24)
    # axs.xaxis.set_major_locator(MultipleLocator(10))
    # axs.yaxis.set_major_locator(MultipleLocator(.2))
    # axs.yaxis.set_minor_locator(MultipleLocator(.1))
    axs.tick_params(axis="both", which="major", labelsize=18)
    axs.tick_params(axis="both", which="minor", labelsize=18)

    axs.grid(color="black", linestyle="--", which="major", axis="both", linewidth=0.3)

    axs.legend(loc="lower right")

    plt.savefig(filename + ".png")



# def plot_exploration(expl_df, episode_range, 
#                      params, filename, plot_name):

#     agent_cols = expl_df.columns[1:]
#     expl_df["Agent_Avg"] = expl_df[agent_cols].sum(axis=1) / len(agent_cols)

#     print(expl_df)
#     fig, axs = plt.subplots(1, figsize=(15, 10))

#     # Calcuate mean and store all agents in single np array
#     percent_states_visited_agents = np.zeros(
#         (params["NUM_EPISODES"], params["NUM_AGENTS"]), dtype="float64"
#     )


#     # Get agent CI values at each point
#     percent_stats_ci = np.zeros(params["NUM_EPISODES"], dtype="float64")
#     for row_number in range(0, params["NUM_EPISODES"]):
#         percent_stats_ci[row_number] = (1.96 * np.std(percent_states_visited_agents[row_number, :])
#                                         / np.sqrt(len(percent_states_visited_agents[row_number, :]))
#         )

#     axs.plot(
#         percent_states_visited[episode_range[0] : episode_range[1], 0],
#         avg_expl[episode_range[0] : episode_range[1]],
#         label="All Agents Avg",
#         color="black",
#     )
#     axs.fill_between(
#         percent_states_visited[episode_range[0] : episode_range[1], 0],
#         (
#             avg_expl[episode_range[0] : episode_range[1]]
#             - percent_stats_ci[episode_range[0] : episode_range[1]]
#         ),
#         (
#             avg_expl[episode_range[0] : episode_range[1]]
#             + percent_stats_ci[episode_range[0] : episode_range[1]]
#         ),
#         color="blue",
#         alpha=0.5,
#     )

#     fig.suptitle(plot_name, fontname="Times New Roman", fontsize=32)
#     fig.supxlabel("Episode Number", fontname="Times New Roman", fontsize=24)
#     fig.supylabel("Percent of State-Actions Explored", fontname="Times New Roman", fontsize=24)

#     axs.set_title("Frogger State Action Percentages Explored", fontsize=24)
#     # axs.xaxis.set_major_locator(MultipleLocator(10))
#     # axs.yaxis.set_major_locator(MultipleLocator(.2))
#     # axs.yaxis.set_minor_locator(MultipleLocator(.1))
#     axs.tick_params(axis="both", which="major", labelsize=18)
#     axs.tick_params(axis="both", which="minor", labelsize=18)

#     axs.grid(color="black", linestyle="--", which="major", axis="both", linewidth=0.3)

#     axs.legend(loc="lower right")

#     plt.savefig(filename + "_Visits.png")


def plot_window_aggregates(trained_agents, params, episode_range, filename, plot_name):
    window_x_axis = params["NUM_EPISODES"] - params["WINDOW_SIZE"] + 1
    window_perc_win_avg = np.zeros((window_x_axis, 1), dtype="float64")
    window_reward_avg = np.zeros((window_x_axis, 1), dtype="float64")

    fig, axs = plt.subplots(2, figsize=(15, 10))

    perc_win_agents = np.zeros(
        (params["NUM_EPISODES"], params["NUM_AGENTS"]), dtype="float64"
    )
    cum_reward_agents = np.zeros(
        (params["NUM_EPISODES"], params["NUM_AGENTS"]), dtype="float64"
    )
    for agent_number, agent in enumerate(trained_agents):
        window_perc_win_avg = window_perc_win_avg + agent.window_perc_win_avg
        window_reward_avg = window_reward_avg + agent.window_reward_avg

        perc_win_agents[
            : len(agent.window_perc_win_avg), agent_number
        ] = agent.window_perc_win_avg[:, 1]
        cum_reward_agents[
            : len(agent.window_reward_avg), agent_number
        ] = agent.window_reward_avg[:, 1]

    window_perc_win_avg = window_perc_win_avg / len(trained_agents)
    window_reward_avg = window_reward_avg / len(trained_agents)

    # Get agent CI values at each point
    percent_wins_ci = np.zeros(params["NUM_EPISODES"], dtype="float64")
    cum_reward_ci = np.zeros(params["NUM_EPISODES"], dtype="float64")
    for row_number in range(0, params["NUM_EPISODES"]):
        percent_wins_ci[row_number] = (
            1.96
            * np.std(perc_win_agents[row_number, :])
            / np.sqrt(len(perc_win_agents[row_number, :]))
        )
        cum_reward_ci[row_number] = (
            1.96
            * np.std(cum_reward_agents[row_number, :])
            / np.sqrt(len(cum_reward_agents[row_number, :]))
        )

    axs[0].plot(
        window_perc_win_avg[episode_range[0] : episode_range[1], 0],
        window_perc_win_avg[episode_range[0] : episode_range[1], 1],
        label="All Agents Avg",
    )
    axs[0].fill_between(
        window_perc_win_avg[episode_range[0] : episode_range[1], 0],
        (
            window_perc_win_avg[episode_range[0] : episode_range[1], 1]
            - percent_wins_ci[episode_range[0] : episode_range[1]]
        ),
        (
            window_perc_win_avg[episode_range[0] : episode_range[1], 1]
            + percent_wins_ci[episode_range[0] : episode_range[1]]
        ),
        color="blue",
        alpha=0.5,
    )

    axs[1].plot(
        window_reward_avg[episode_range[0] : episode_range[1], 0],
        window_reward_avg[episode_range[0] : episode_range[1], 1],
        label="All Agents Avg",
    )
    axs[1].fill_between(
        window_reward_avg[episode_range[0] : episode_range[1], 0],
        (
            window_reward_avg[episode_range[0] : episode_range[1], 1]
            - cum_reward_ci[episode_range[0] : episode_range[1]]
        ),
        (
            window_reward_avg[episode_range[0] : episode_range[1], 1]
            + cum_reward_ci[episode_range[0] : episode_range[1]]
        ),
        color="blue",
        alpha=0.5,
    )

    fig.suptitle(plot_name, fontname="Times New Roman", fontsize=32)

    axs[0].set_ylabel("Win Rate", fontname="Times New Roman", fontsize=24)
    axs[0].xaxis.set_major_locator(MultipleLocator(10))
    axs[0].yaxis.set_major_locator(MultipleLocator(0.2))
    axs[0].yaxis.set_minor_locator(MultipleLocator(0.1))
    axs[0].tick_params(axis="both", which="major", labelsize=18)
    axs[0].tick_params(axis="both", which="minor", labelsize=18)

    axs[1].set_ylabel("Cumulative Reward", fontname="Times New Roman", fontsize=24)
    axs[1].xaxis.set_major_locator(MultipleLocator(10))
    axs[1].yaxis.set_major_locator(MultipleLocator(20))
    axs[1].yaxis.set_minor_locator(MultipleLocator(10))
    axs[1].tick_params(axis="both", which="major", labelsize=18)
    axs[1].tick_params(axis="both", which="minor", labelsize=18)

    axs[0].set_title(
        "Percentage of previous 30 episodes won over all 10 agents", fontsize=24
    )
    axs[1].set_title(
        "Average of previous 30 episode rewards received over all 10 agents",
        fontsize=24,
    )

    for ax in axs:
        ax.grid(
            color="black", linestyle="--", which="major", axis="both", linewidth=0.3
        )
        ax.grid(
            color="black", linestyle="--", which="minor", axis="both", linewidth=0.3
        )

    fig.supxlabel("Episode #", fontname="Times New Roman", fontsize=24)

    plt.savefig(filename + "_Window.png")

    return window_perc_win_avg, window_reward_avg, perc_win_agents, cum_reward_agents




# plot_params = {}
# plot_params["WINDOW_SIZE"] = exp_params["WINDOW_SIZE"]
# plot_params["NUM_EPISODES"] = exp_params["NUM_EPISODES"]
# plot_params["NUM_AGENTS"] = exp_params["NUM_AGENTS"]


# plot_percent_state_actions_visited_line_chart(
#     trained_agents,
#     percent_explore_plot_range,
#     exp_params,
#     experiment_name + "_Q",
#     r"Q-Learning Agent % of State-Actions Visited",
#     "Episode #",
#     r"Percent of States Visited",
# )
# plot_window_aggregates(
#     trained_agents,
#     exp_params,
#     aggregates_plot_range,
#     experiment_name + "_Q",
#     r"Q-Learning Agent Window Aggregates For Previous 30 Episodes",
# )


if __name__ == "__main__":
    main()