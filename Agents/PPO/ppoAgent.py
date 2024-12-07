import random
import os
from typing import Any, List
from collections import deque
from dataclasses import dataclass
import numpy as np
import torch
import torch as T
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
import matplotlib.pyplot as plt
import seaborn as sns
import json


def layer_init(layer, std = np.sqrt(2), bias_const = 0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorNetwork(nn.Module):
    def __init__(
        self, n_actions, inputs, alpha, fc1_dims=128, fc2_dims=128, save_dir="tmp/ppo"
    ):
        super(ActorNetwork, self).__init__()

        os.makedirs(save_dir, exist_ok=True)
        self.save_file_path = os.path.join(save_dir, "actor_network_ppo")
        self.actor = nn.Sequential(
            nn.Linear(inputs, fc1_dims),
            nn.ReLU(),
            nn.Linear(fc1_dims, fc2_dims),
            nn.ReLU(),
            nn.Linear(fc2_dims, n_actions),
            nn.Softmax(dim=-1),
        )
        self.optimizer = optim.Adam(self.parameters(), lr=alpha)
        self.device = T.device("cuda:0" if T.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, states):
        dist = self.actor(states)
        return Categorical(dist)

    def save_state(self):
        T.save(self.state_dict(), self.save_file_path)

    def load_state(self):
        self.load_state_dict(T.load(self.save_file_path))


class MetricsVisualizer:
    def __init__(self, metrics, experiment_name):
        self.metrics = metrics
        self.experiment_name = experiment_name
        #for name in experiment_names:
        self.experiment_path = os.path.join('PPO-results', experiment_name)
        os.makedirs(self.experiment_path, exist_ok=True)

    def plot_winning_rate(self, window_size=30):

        results = self.metrics.episode_metrics['episode_success']
        win_rates = []
        for i in range(window_size, len(results) + 1):
            # Take last window_size elements and calculate their mean
            window = results[i - window_size:i]
            win_rate = sum(window) / window_size
            win_rates.append(win_rate)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

        ax1.plot(win_rates)
        ax1.set_title('Winning Rate over Time')
        ax1.set_xlabel('Episode (Windows of {})'.format(window_size))
        ax1.set_ylabel('Win Rate')
        ax1.grid(True)
        _eps_risks = self.metrics.episode_metrics['is_risky_move']

        risky_moves = [np.sum(episode) for episode in _eps_risks]
        ax2.plot(_eps_risks)
        ax2.set_title('Risky Moves per Episode')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Number of Risky Moves')
        ax2.grid(True)
        ax2.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.experiment_path, 'winning_rate.png'))
        return fig

    def plot_training_curves(self, window=100):
        fig, axs = plt.subplots(3, 2, figsize=(15, 10))

        # Rewards
        rewards = self.metrics.episode_metrics["episode_rewards"]
        smoothed_rewards = np.convolve(rewards, np.ones(window) / window, mode="valid")
        axs[0, 0].plot(smoothed_rewards)
        axs[0, 0].set_title("Average Episode Reward")
        axs[0, 0].grid(True)

        # Losses
        axs[0, 1].plot(self.metrics.training_metrics["critic_losses"], label="Critic")
        axs[0, 1].set_title("Losses")
        axs[0, 1].legend()
        axs[0, 1].grid(True)

        # Value Estimates
        axs[1, 0].plot(self.metrics.training_metrics["value_estimates"])
        axs[1, 0].set_title("Value Estimates")
        axs[1, 0].grid(True)

        # Action Distribution
        action_dist = np.array(self.metrics.action_metrics["action_distributions"])
        sns.heatmap(action_dist.T, ax=axs[1, 1], cmap="Blues")
        axs[1, 1].set_title("Action Distribution Over Time")
        #axs[1, 1].grid(True)
        plt.tight_layout()

        axs[2, 0].set_title("Actor Losses overtime")
        axs[2, 0].plot(self.metrics.training_metrics["actor_losses"], label="Actor")
        axs[2, 0].legend()
        axs[2, 0].grid(True)
        plt.savefig(os.path.join(self.experiment_path, 'training_curves.png'))

        return fig

    def plot_advanced_metrics(self):
        fig, axs = plt.subplots(2, 2, figsize=(15, 10))

        # Entropy
        axs[0, 0].plot(self.metrics.training_metrics["eps_entropy"])
        axs[0, 0].set_title("Policy Entropy")
        axs[0, 0].grid(True)

        # Advantage Distribution
        advantages = self.metrics.training_metrics["advantages"]
        axs[0, 1].hist(advantages, bins=50)
        axs[0, 1].set_title("Advantage Distribution")
        axs[0, 1].grid(True)

        # Episode Lengths
        axs[1, 0].plot(self.metrics.episode_metrics["episode_lengths"])
        axs[1, 0].set_title("Episode Lengths")
        axs[1, 0].grid(True)

        # Probability Ratios
        axs[1, 1].hist(self.metrics.training_metrics["prob_ratios"], bins=50)
        axs[1, 1].set_title("Probability Ratios")
        axs[1, 1].grid(True)
        plt.savefig(os.path.join(self.experiment_path, 'advances_metrics.png'))

        plt.tight_layout()
        return fig


class CriticNetwork(nn.Module):
    def __init__(self, inputs, alpha, fc1_dims=128, fc2_dims=128, save_dir="tmp/ppo"):
        super(CriticNetwork, self).__init__()
        os.makedirs(save_dir, exist_ok=True)
        self.save_file_path = os.path.join(save_dir, "critic_network_ppo")
        self.critic = nn.Sequential(
            nn.Linear(inputs, fc1_dims),
            nn.ReLU(),
            nn.Linear(fc1_dims, fc2_dims),
            nn.ReLU(),
            nn.Linear(fc2_dims, 1),
        )

        self.optimizer = optim.Adam(self.parameters(), lr=alpha)
        self.device = T.device("cuda:0" if T.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, states):
        return self.critic(states)

    def save_state(self):
        T.save(self.state_dict(), self.save_file_path)

    def load_state(self):
        self.load_state_dict(T.load(self.save_file_path))


@dataclass
class Experience:
    state: np.ndarray
    action: Any
    prob: float
    value: float
    reward: float
    done: bool


class ExperienceQueue:
    def __init__(self, batch_size, queue_size=None):
        self.batch_size = batch_size
        self.queue_size = queue_size
        if queue_size:
            self.buffer = deque(maxlen=queue_size)
        else:
            self.buffer = deque()

    def get_batch(self):
        states = np.array([exp.state for exp in self.buffer])
        action = np.array([exp.action for exp in self.buffer])
        values = np.array([exp.value for exp in self.buffer])
        probs = np.array([exp.prob for exp in self.buffer])
        rewards = np.array([exp.reward for exp in self.buffer])
        dones = np.array([exp.done for exp in self.buffer])

        n_states = len(states)
        batch_start = range(0, n_states, self.batch_size)
        indices = range(n_states)
        _batches = [indices[i: i + self.batch_size] for i in batch_start]
        np.random.shuffle(_batches)
        return (
            _batches,
            np.array(states),
            np.array(action),
            np.array(values),
            np.array(probs),
            np.array(rewards),
            np.array(dones),
        )

    def add_experience(self, state, action, probs, value, reward, done):
        exp = Experience(
            state, action, float(probs), float(value), float(reward), bool(done)
        )
        self.buffer.append(exp)

    def reset_queues(self):
        self.buffer.clear()

    def get_q_size(self):
        return len(self.buffer)


class PPOMetrics:
    def __init__(self):
        self.episode_metrics = {
            "episode_rewards": np.array([]),
            "episode_lengths": np.array([]),
            "episode_success": np.array([]),
            "is_risky_move": np.array([]),
            "car_distance": np.array([])
        }

        self.training_metrics = {
            "actor_losses": [],
            "critic_losses": [],
            "total_losses": [],
            "entropy": [],
            "value_estimates": [],
            "advantages": [],
            "prob_ratios": [],
            'eps_entropy': []
        }

        self.action_metrics = {
            "action_distributions": [],
            "action_probs": [],
            "action_entropy": [],
            'mean_eps_action_distributions': np.array((5,)),
            'all_eps_action_distributions' : []
        }

        self.state_metrics = {"state_values": [], "state_value_error": []}

    def update_episode_metrics(self, reward, length, is_risky, eps_distances, success=None):
        self.episode_metrics["episode_rewards"] = np.append(self.episode_metrics["episode_rewards"], [reward] )
        self.episode_metrics["episode_lengths"] = np.append(self.episode_metrics["episode_lengths"], [length] )
        self.episode_metrics["episode_success"] = np.append(self.episode_metrics["episode_success"], [success] )
        self.episode_metrics["is_risky_move"] = np.append(self.episode_metrics["is_risky_move"], [is_risky] )
        self.episode_metrics['car_distance'] = np.append(self.episode_metrics['car_distance'], [eps_distances])

    def update_training_metrics(
        self,
        actor_loss,
        critic_loss,
        total_loss,
        entropy,
        values,
        advantages,
        prob_ratios,
    ):
        self.training_metrics["actor_losses"].append(actor_loss)
        self.training_metrics["critic_losses"].append(critic_loss)
        self.training_metrics["total_losses"].append(total_loss)
        self.training_metrics["entropy"].append(entropy)
        self.training_metrics["value_estimates"].append(values.mean().item())
        self.training_metrics["advantages"].append(advantages.mean().item())
        self.training_metrics["prob_ratios"].append(prob_ratios.mean().item())

    def save_eps_entropy(self):
        is_nan = np.mean( self.action_metrics["action_entropy"])
        if is_nan:
            self.training_metrics['eps_entropy'].append(np.mean( self.action_metrics["action_entropy"]))
            self.action_metrics["action_entropy"] = []
        self.action_metrics['all_eps_action_distributions'].append(
            self.action_metrics['mean_eps_action_distributions']/np.sum(self.action_metrics['mean_eps_action_distributions']))

    def update_action_metrics(self, action_dist, action_prob, entropy):
        self.action_metrics["action_distributions"].append(np.array(action_dist))
        self.action_metrics["action_probs"].append(action_prob)
        self.action_metrics["action_entropy"].append(entropy)
        self.action_metrics['mean_eps_action_distributions'] = np.add(self.action_metrics['mean_eps_action_distributions'], action_dist)/2

    def get_metric_summary(self, window_size=100):
        #recent_rewards = self.episode_metrics["episode_rewards"][-window_size:]
        if len(self.episode_metrics["episode_rewards"][-window_size:]):
            recent_rewards = self.episode_metrics["episode_rewards"][-window_size:]
        else:
            recent_rewards = self.episode_metrics["episode_rewards"]

        return {
            "mean_reward": np.mean(recent_rewards),
            "std_reward": np.std(recent_rewards),
            "max_reward": np.max(recent_rewards),
            "min_reward": np.min(recent_rewards),
            "mean_length": np.mean(
                self.episode_metrics["episode_lengths"][-window_size:]
            ),
            "mean_actor_loss": np.mean(
                self.training_metrics["actor_losses"][-window_size:]
            ),
            "mean_critic_loss": np.mean(
                self.training_metrics["critic_losses"][-window_size:]
            ),
            "mean_entropy": np.mean(self.training_metrics["entropy"][-window_size:]),
            "mean_eps_re": np.sum(self.episode_metrics["episode_success"]),
        }

    def save_metrics(self, exp_path):
        experiment_path = os.path.join(exp_path, 'raw_metrics.json')
        all_metrics = {
            'episode_metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v
                                for k,v in self.episode_metrics.items()},
            'action_metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v
                                for k,v in self.action_metrics.items()},
            'training_metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v
                                for k,v in self.training_metrics.items()},
            'state_metrics': {k: v.tolist() if isinstance(v, np.ndarray) else v
                                for k,v in self.state_metrics.items()}
        }
        with open(experiment_path, 'w') as file:
            json.dump(all_metrics, file, indent=4,)

    def get_all(self):
        #def convert_numpy(data):
        #    if isinstance(data, dict):
        #        return {k: convert_numpy(v) for k, v in data.items()}
        #    elif isinstance(data, list):
        #        return [convert_numpy(x) for x in data]
        #    elif isinstance(data, np.ndarray):
        #        return data.tolist()
        #    elif isinstance(data, np.integer):
        #        return int(data)
        #    elif isinstance(data, np.floating):
        #        return float(data)
        #    return data

        return {
            'episode_metrics': self.episode_metrics,
            'action_metrics': self.action_metrics,
            'training_metrics': self.training_metrics,
            'state_metrics': self.state_metrics
        }

class PpoAgent:
    def __init__(
        self,
        n_actions,
        input_dims,
        gamma=0.99,
        alpha=0.0005,
        _lambda=0.95,
        policy_clip=0.2,
        batch_size=64,
        n_epoches=10,
        value_coef=0.5,
        entropy_coef=0.01,
    ):
        self.gamma = gamma
        self.policy_clip = policy_clip
        self.n_epochs = n_epoches
        self._lambda = _lambda
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef

        self.actor = ActorNetwork(n_actions, input_dims, alpha)
        self.critic = CriticNetwork(input_dims, alpha)
        self.batch_size = batch_size
        self.experience_q = ExperienceQueue(batch_size=batch_size)
        self.agent_metrics = PPOMetrics()

    def add_experience(self, state, action, probs, values, reward, done):
        self.experience_q.add_experience(state, action, probs, values, reward, done)

    def load_agents(self,):
        self.actor.load_state()
        self.critic.load_state()

    def save_agents(self):
        self.critic.save_state()
        self.actor.save_state()

    def get_action(self, observation):
        state = T.tensor(np.array(observation), dtype=T.float32).to(self.actor.device)

        dist = self.actor(state)
        value = self.critic(state)
        action = dist.sample()

        probs = T.squeeze(dist.log_prob(action)).item()
        action = T.squeeze(action).item()
        value = T.squeeze(value).item()
        self.agent_metrics.update_action_metrics(
            action_dist=dist.probs.detach().cpu().numpy().tolist(),
            action_prob=probs,
            entropy=dist.entropy().mean().item(),
        )

        return action, probs, value

    def calc_loss(self, critic_loss, actor_loss, entropy):
        return actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy

    def learn(self):
        for _ in range(self.n_epochs):
            (
                batches,
                states,
                actions,
                old_values,
                old_probs,
                rewards,
                dones,
            ) = self.experience_q.get_batch()

            advantages = np.zeros(len(rewards), dtype=np.float32)

            # this is for GAE policy: starting with state-action (s, a) and following pi thereafter
            for t in range(len(rewards) - 1):
                # start with 1 as the equation shows no discount for the first td error
                discount = 1
                a_t = 0
                for k in range(t, len(rewards) - 1):
                    # td = R_t + (gamma * oldV_(t+1) - old_V_(t)) if terminal the discounted term will be zero
                    td_error = (
                        rewards[k]
                        + self.gamma * old_values[k + 1] * (1 - int(dones[k]))
                        - old_values[k]
                    )
                    # the advantage the cumulative sum of the discounted TD error
                    a_t += discount * td_error
                    # (gamma * lambda)^k
                    discount *= self.gamma * self._lambda
                # positive a: The action was better than expected
                # negative a: The action was worse than expected
                # value of a : How much better/worse than expected
                # to be logged later for ppo loss
                advantages[t] = a_t

            advantages = T.tensor(advantages).to(self.actor.device)
            values = T.tensor(old_values).to(self.actor.device)

            # process each batch
            for batch in batches:
                states_batch = T.tensor(states[batch], dtype=T.float).to(
                    self.actor.device
                )
                old_probs_batch = T.tensor(old_probs[batch]).to(self.actor.device)
                actions_batch = T.tensor(actions[batch]).to(self.actor.device)

                # get new action distributions and values
                # actor predict
                dist = self.actor(states_batch)
                # what the critic predicts the values to be based on its current weights
                critic_value = self.critic(states_batch)

                # get new action probabilities
                # this is to get the new probs for actions already been taken
                # but on the new updated weights
                # since the banc his randomized, weights will change
                new_probs = dist.log_prob(actions_batch)
                prob_ratio = (new_probs - old_probs_batch).exp()

                # Calculate PPO losses
                # this is the heart of the PPO
                # this should prevent the policy to get updated aggressively
                # it bounds the updated between [1-epsilon, 1 + epsilon] inclusive depending on the A value
                # L(s, a, theta_k, theta) = min(pi_theta(a|s)/pi_theta_k(a|s) , g(epsilon, A)) * Advantage_theta_k(s,a)
                # g(epsilon, A) ={
                # 	(1 - epsilon) * A (A >= 0)
                # 	(1 + epsilon) * A (A < 0)
                # }
                weighted_probs = advantages[batch] * prob_ratio
                weighted_clipped_probs = advantages[batch] * T.clamp(
                    prob_ratio, 1 - self.policy_clip, 1 + self.policy_clip
                )

                # we update the actor's weights by the advantage loss (negative because we want to maximize)
                # weighted: from the equation we have to multiply the ratio by the Advantage magnitude
                actor_loss = -T.min(weighted_probs, weighted_clipped_probs).mean()

                # critic loss (MSE between new value and reward + discounted next value)
                returns = advantages[batch] + values[batch]
                critic_loss = (returns - critic_value) ** 2
                critic_loss = critic_loss.mean()

                # total loss
                # for the critic: every state prediction will be decreased/increased by this amount
                # todo: should we include entropy to increase exploration?
                # the 0.5 is just balance the actor and the critic contribution for the loss
                # the first is ratio loss, and the latter is MSE its naturally larger
                total_loss = self.calc_loss(critic_loss, actor_loss, dist.entropy().mean()) #actor_loss + 0.5 * critic_loss # #actor_loss + 0.5 * critic_loss # #

                # update weights
                # clear gradients
                self.actor.optimizer.zero_grad()
                self.critic.optimizer.zero_grad()
                # calculate the gradients
                total_loss.backward()
                # apply changes
                self.actor.optimizer.step()
                self.critic.optimizer.step()

                self.agent_metrics.update_training_metrics(
                    actor_loss=actor_loss.item(),
                    critic_loss=critic_loss.item(),
                    total_loss=total_loss.item(),
                    entropy=dist.entropy().mean().item(),
                    values=critic_value,
                    advantages=advantages[batch],
                    prob_ratios=prob_ratio,
                )

        # Clear memory after updating
        self.experience_q.reset_queues()


if __name__ == "__main__":
    q = ExperienceQueue(5, 10)
    for i in range(100):
        print(i)
        q.add_experience(i * 1, i * 2, i / 2, i * 0.7, i, random.randint(0, 1))
    batches, vals = q.get_batch()
    print(batches)
    print(vals)
