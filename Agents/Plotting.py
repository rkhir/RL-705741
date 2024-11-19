import numpy as np
import matplotlib.pyplot as plt 
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)

from scipy import stats

from statsmodels.stats.weightstats import ztest as ztest

def plot_percent_state_actions_visited_line_chart(trained_agents, episode_range, params, filename, plot_name, x_label, y_label):
    
    plt.rcParams['figure.constrained_layout.use'] = True

    avg_percent_state_actions_visited1 = np.zeros(params["num_episodes"], dtype="float64")
    avg_percent_state_actions_visited2 = np.zeros(params["num_episodes"], dtype="float64")
    
    fig, axs = plt.subplots(2, figsize = (15, 10))

    # Calcuate mean and store all agents in single np array
    percent_states_visited1_agents = np.zeros((params["num_episodes"], params["num_agents"]), dtype="float64")
    percent_states_visited2_agents = np.zeros((params["num_episodes"], params["num_agents"]), dtype="float64")
    for agent_number, agent in enumerate(trained_agents):

        percent_states_visited1 = agent.perc_state_actions_visited1
        percent_states_visited2 = agent.perc_state_actions_visited2

        avg_percent_state_actions_visited1 = avg_percent_state_actions_visited1 + percent_states_visited1[:, 1]
        avg_percent_state_actions_visited2 = avg_percent_state_actions_visited2 + percent_states_visited2[:, 1]

        percent_states_visited1_agents[:, agent_number] = agent.perc_state_actions_visited1[:, 1]
        percent_states_visited2_agents[:, agent_number] = agent.perc_state_actions_visited2[:, 1]

    avg_percent_state_actions_visited1 = avg_percent_state_actions_visited1[:]/len(trained_agents)
    avg_percent_state_actions_visited2 = avg_percent_state_actions_visited2[:]/len(trained_agents)

    # Get agent CI values at each point
    percent_stats_ci1 = np.zeros(params["num_episodes"], dtype="float64")
    percent_stats_ci2 = np.zeros(params["num_episodes"], dtype="float64")
    for row_number in range(0, params["num_episodes"]):
        percent_stats_ci1[row_number] = 1.96*np.std(percent_states_visited1_agents[row_number, :])/np.sqrt(len(percent_states_visited1_agents[row_number, :]))
        percent_stats_ci2[row_number] = 1.96*np.std(percent_states_visited2_agents[row_number, :])/np.sqrt(len(percent_states_visited2_agents[row_number, :]))

    axs[0].plot(percent_states_visited1[episode_range[0]:episode_range[1], 0], avg_percent_state_actions_visited1[episode_range[0]:episode_range[1]], label = "All Agents Avg", color='black')
    axs[0].fill_between(percent_states_visited1[episode_range[0]:episode_range[1], 0], (avg_percent_state_actions_visited1[episode_range[0]:episode_range[1]]-percent_stats_ci1[episode_range[0]:episode_range[1]]), 
                        (avg_percent_state_actions_visited1[episode_range[0]:episode_range[1]]+percent_stats_ci1[episode_range[0]:episode_range[1]]), color='blue', alpha=0.5)

    # axs[0].plot(percent_states_visited1[episode_range[0]:episode_range[1], 0], avg_percent_state_actions_visited1[episode_range[0]:episode_range[1]] + percent_stats_ci1[episode_range[0]:episode_range[1]], label = "All Agents Avg +95% CI")
    # axs[0].plot(percent_states_visited1[episode_range[0]:episode_range[1], 0], avg_percent_state_actions_visited1[episode_range[0]:episode_range[1]] - percent_stats_ci1[episode_range[0]:episode_range[1]], label = "All Agents Avg -95% CI")

    axs[1].plot(percent_states_visited2[episode_range[0]:episode_range[1], 0], avg_percent_state_actions_visited2[episode_range[0]:episode_range[1]], label = "All Agents Avg", color='black')
    axs[1].fill_between(percent_states_visited2[episode_range[0]:episode_range[1], 0], (avg_percent_state_actions_visited2[episode_range[0]:episode_range[1]]-percent_stats_ci2[episode_range[0]:episode_range[1]]), 
                        (avg_percent_state_actions_visited2[episode_range[0]:episode_range[1]]+percent_stats_ci2[episode_range[0]:episode_range[1]]), color='blue', alpha=0.5)
    
    # axs[1].plot(percent_states_visited2[episode_range[0]:episode_range[1], 0], avg_percent_state_actions_visited2[episode_range[0]:episode_range[1]] + percent_stats_ci2[episode_range[0]:episode_range[1]], label = "All Agents Avg +95% CI")
    # axs[1].plot(percent_states_visited2[episode_range[0]:episode_range[1], 0], avg_percent_state_actions_visited2[episode_range[0]:episode_range[1]] - percent_stats_ci2[episode_range[0]:episode_range[1]], label = "All Agents Avg -95% CI")

    fig.suptitle(plot_name, fontname="Times New Roman", fontsize=32)
    fig.supxlabel(x_label, fontname="Times New Roman", fontsize=24)
    fig.supylabel(y_label, fontname="Times New Roman", fontsize=24)

    # axs[0].set_title("All Agents: State-Actions 0-63: Pre Coins Received", fontsize=24)
    # axs[0].tick_params(axis='both', which='major', labelsize=18)
    # axs[0].xaxis.set_major_locator(MultipleLocator(50))
    # axs[0].yaxis.set_major_locator(MultipleLocator(.2))
    # axs[0].yaxis.set_minor_locator(MultipleLocator(.1))
    # axs[0].tick_params(axis='both', which='minor', labelsize=18)

    # axs[1].set_title("All Agents: State-Actions 64-127: Post Coins Received", fontsize=24)
    # axs[1].tick_params(axis='both', which='major', labelsize=18)
    # axs[1].xaxis.set_major_locator(MultipleLocator(50))
    # axs[1].yaxis.set_major_locator(MultipleLocator(.2))
    # axs[1].yaxis.set_minor_locator(MultipleLocator(.1))
    # axs[1].tick_params(axis='both', which='minor', labelsize=18)

    axs[0].set_title("Agent Avg: State-Actions 0-63: Pre Coins Received", fontsize=24)    
    axs[0].xaxis.set_major_locator(MultipleLocator(10))
    axs[0].yaxis.set_major_locator(MultipleLocator(.2))
    axs[0].yaxis.set_minor_locator(MultipleLocator(.1))
    axs[0].tick_params(axis='both', which='major', labelsize=18)
    axs[0].tick_params(axis='both', which='minor', labelsize=18)

    axs[1].set_title("Agent Avg: State-Actions 64-127: Post Coins Received", fontsize=24)
    axs[1].xaxis.set_major_locator(MultipleLocator(10))
    axs[1].yaxis.set_major_locator(MultipleLocator(.2))
    axs[1].yaxis.set_minor_locator(MultipleLocator(.1))
    axs[1].tick_params(axis='both', which='major', labelsize=18)
    axs[1].tick_params(axis='both', which='minor', labelsize=18)

    for ax in axs:
        ax.grid(color = 'black', linestyle = '--', which='major', axis='both', linewidth = 0.3)
        ax.grid(color = 'black', linestyle = '--', which='minor', axis='both', linewidth = 0.3)

    axs[0].legend(loc='lower right')
    axs[1].legend(loc='lower right')

    plt.savefig(filename + '_Visits.png')
    # np.savetxt(plot_name + '1.txt', avg_percent_state_actions_visited1)
    # np.savetxt(plot_name + '2.txt', avg_percent_state_actions_visited2)

    return avg_percent_state_actions_visited1, avg_percent_state_actions_visited2, percent_states_visited1_agents, percent_states_visited2_agents

def plot_window_aggregates(trained_agents, params, episode_range, filename, plot_name):

    window_x_axis = params["num_episodes"] - params["window_size"] + 1
    window_perc_win_avg =  np.zeros((window_x_axis, 1), dtype="float64")
    window_reward_avg = np.zeros((window_x_axis, 1), dtype="float64")

    fig, axs = plt.subplots(2, figsize = (15, 10))

    perc_win_agents = np.zeros((params["num_episodes"], params["num_agents"]), dtype="float64")
    cum_reward_agents = np.zeros((params["num_episodes"], params["num_agents"]), dtype="float64")
    for agent_number, agent in enumerate(trained_agents):
        
        window_perc_win_avg = window_perc_win_avg + agent.window_perc_win_avg
        window_reward_avg = window_reward_avg + agent.window_reward_avg

        perc_win_agents[:len(agent.window_perc_win_avg), agent_number] = agent.window_perc_win_avg[:, 1]
        cum_reward_agents[:len(agent.window_reward_avg), agent_number] = agent.window_reward_avg[:, 1]

    window_perc_win_avg = window_perc_win_avg/len(trained_agents)
    window_reward_avg = window_reward_avg/len(trained_agents)

    # Get agent CI values at each point
    percent_wins_ci = np.zeros(params["num_episodes"], dtype="float64")
    cum_reward_ci = np.zeros(params["num_episodes"], dtype="float64")
    for row_number in range(0, params["num_episodes"]):
        percent_wins_ci[row_number] = 1.96*np.std(perc_win_agents[row_number, :])/np.sqrt(len(perc_win_agents[row_number, :]))
        cum_reward_ci[row_number] = 1.96*np.std(cum_reward_agents[row_number, :])/np.sqrt(len(cum_reward_agents[row_number, :]))

    axs[0].plot(window_perc_win_avg[episode_range[0]:episode_range[1], 0], window_perc_win_avg[episode_range[0]:episode_range[1], 1], label = "All Agents Avg")
    axs[0].fill_between(window_perc_win_avg[episode_range[0]:episode_range[1], 0], (window_perc_win_avg[episode_range[0]:episode_range[1], 1]-percent_wins_ci[episode_range[0]:episode_range[1]]), 
                        (window_perc_win_avg[episode_range[0]:episode_range[1], 1]+percent_wins_ci[episode_range[0]:episode_range[1]]), color='blue', alpha=0.5)

    axs[1].plot(window_reward_avg[episode_range[0]:episode_range[1], 0], window_reward_avg[episode_range[0]:episode_range[1], 1], label = "All Agents Avg")
    axs[1].fill_between(window_reward_avg[episode_range[0]:episode_range[1], 0], (window_reward_avg[episode_range[0]:episode_range[1], 1]-cum_reward_ci[episode_range[0]:episode_range[1]]), 
                        (window_reward_avg[episode_range[0]:episode_range[1], 1]+cum_reward_ci[episode_range[0]:episode_range[1]]), color='blue', alpha=0.5)

    fig.suptitle(plot_name, fontname="Times New Roman", fontsize=32)

    axs[0].set_ylabel("Win Rate", fontname="Times New Roman", fontsize=24)
    axs[0].xaxis.set_major_locator(MultipleLocator(10))
    axs[0].yaxis.set_major_locator(MultipleLocator(.2))
    axs[0].yaxis.set_minor_locator(MultipleLocator(.1))
    axs[0].tick_params(axis='both', which='major', labelsize=18)
    axs[0].tick_params(axis='both', which='minor', labelsize=18)

    axs[1].set_ylabel("Cumulative Reward", fontname="Times New Roman", fontsize=24)
    axs[1].xaxis.set_major_locator(MultipleLocator(10))
    axs[1].yaxis.set_major_locator(MultipleLocator(20))
    axs[1].yaxis.set_minor_locator(MultipleLocator(10))
    axs[1].tick_params(axis='both', which='major', labelsize=18)
    axs[1].tick_params(axis='both', which='minor', labelsize=18)

    axs[0].set_title("Percentage of previous 30 episodes won over all 10 agents", fontsize=24)
    axs[1].set_title("Average of previous 30 episode rewards received over all 10 agents", fontsize=24)

    for ax in axs:
        ax.grid(color = 'black', linestyle = '--', which='major', axis='both', linewidth = 0.3)
        ax.grid(color = 'black', linestyle = '--', which='minor', axis='both', linewidth = 0.3)

    fig.supxlabel("Episode #", fontname="Times New Roman", fontsize=24)

    plt.savefig(filename + '_Window.png')
    # np.savetxt(plot_name + '_winperc.txt', window_perc_win_avg)
    # np.savetxt(plot_name + '_rewards.txt', window_reward_avg)

    return window_perc_win_avg, window_reward_avg, perc_win_agents, cum_reward_agents
