import numpy as np


class QAgent:
    alpha = 0.1
    gamma = 0.9
    epsilon = 0.2
    window_size = 2

    anneal_epsilon = False
    beta = 1 * 10**-3

    def __init__(self, params, state_params):
        self.num_episodes = params["NUM_EPISODES"]
        self.window_size = params["WINDOW_SIZE"]

        self.state = 0
        self.next_state = 0
        self.reward = 0
        self.action = 0
        self.turn = 0
        self.num_episodes_won = 0

        self.number_of_actions = 5

        self.goal_y_val = state_params["goal_y_value"]
        self.num_of_states = state_params["total_num_states"]
        self.total_used_states = state_params["total_used_states"]

        self.reset()

    def get_number_of_states(self):
        return self.num_of_states

    def get_number_of_actions(self):
        return self.number_of_actions

    def reset(self):
        self.q = np.zeros((self.num_of_states, self.number_of_actions), dtype="float64")

        self.cum_episode_reward = np.zeros((self.num_episodes, 2), dtype="float64")
        self.episode_wins = np.zeros((self.num_episodes, 2), dtype="float64")
        self.percent_wins = np.zeros((self.num_episodes, 2), dtype="float64")
        self.states_actions_visited = np.zeros(
            (self.num_of_states, self.number_of_actions), dtype="float64"
        )

        window_x_axis = self.num_episodes - self.window_size + 1
        self.window_reward_avg = np.zeros((window_x_axis, 2), dtype="float64")
        self.window_perc_win_avg = np.zeros((window_x_axis, 2), dtype="float64")

        self.perc_state_actions_visited = np.zeros(
            (self.num_episodes, 2), dtype="float64"
        )

    # Epsilon Greedy Action Selection
    def select_action(self, state):
        self.turn += 1
        self.state = state
        actions = self.q[state,]
        action = self.e_greedy(actions)
        self.action = action
        return action

    def e_greedy(self, actions):
        a_star_idx = np.argmax(actions)
        rng = np.random.default_rng()
        if self.epsilon <= rng.random():
            return a_star_idx
        else:
            b = actions.size
            idx = rng.integers(low=0, high=b)
            return idx

    # This was an annealing experiment, could potentially bring this back
    # def update_epsilon(self, episode_number):
    #     self.epsilon = self.epsilon*math.exp(-self.beta*episode_number)

    def update_q(self, current_state, action, new_state, reward):
        current_q_value = self.q[current_state][action]
        next_state_action_qvals = self.q[new_state]

        max_next_action = np.argmax(next_state_action_qvals)
        max_next_q = next_state_action_qvals[max_next_action]

        current_q = current_q_value + self.alpha * (
            reward + self.gamma * max_next_q - current_q_value
        )

        self.q[current_state][action] = current_q

    def set_state_action_visited(self, state, action):
        if self.states_actions_visited[state][action] != 1:
            self.states_actions_visited[state][action] = 1

    def set_perc_state_actions_visited(self, episode):
        self.perc_state_actions_visited[episode][0] = episode
        self.perc_state_actions_visited[episode][1] = np.sum(
            self.states_actions_visited[:][:][:][:][:][:]
        ) / (self.number_of_actions * (self.total_used_states))

    def set_episodes_won(self, episode, final_state):
        self.episode_wins[episode][0] = episode
        if int(str(final_state)[-1]) == self.goal_y_val:
            self.episode_wins[episode][1] = 1
        else:
            self.episode_wins[episode][1] = 0

    def set_episode_reward_sum(self, trajectory, episode):
        reward_sum = 0
        for move in trajectory:
            reward_sum = reward_sum + move[1]

        self.cum_episode_reward[episode][1] = reward_sum

    def set_window_reward_avg(self):
        # Get list of episode rewards and reverse
        episode_rewards = self.cum_episode_reward[:, 1]

        reversed_rewards = list(episode_rewards)
        reversed_rewards.reverse()

        # Window average over "next" 30 episodes. Reverse to convert back to previous episodes.
        window_rewards = np.convolve(
            reversed_rewards, np.ones(self.window_size, dtype=int), "valid"
        ).tolist()
        window_rewards.reverse()

        # Store results in numpy array
        self.window_reward_avg[:, 0] = np.arange(
            self.window_size - 1, self.num_episodes
        )
        self.window_reward_avg[:, 1] = np.array(window_rewards) / self.window_size

    def set_window_perc_win_avg(self):
        # Get list of episode rewards and reverse
        episode_wins = self.episode_wins[:, 1]

        reversed_wins = list(episode_wins)
        reversed_wins.reverse()

        # Window average over "next" 30 episodes. Reverse to convert back to previous episodes.
        window_wins = np.convolve(
            reversed_wins, np.ones(self.window_size, dtype=int), "valid"
        ).tolist()
        window_wins.reverse()

        # Store results in numpy array
        self.window_perc_win_avg[:, 0] = np.arange(
            self.window_size - 1, self.num_episodes
        )
        self.window_perc_win_avg[:, 1] = np.array(window_wins) / self.window_size
