# Highway crossing with reinforcement learning

Course project for Johns Hopkins EN.705.741 (Reinforcement Learning), fall 2024, by a team of two.

An agent has to cross a multi-lane highway without being hit. We built the environment from
scratch in Pygame and trained two kinds of agent on it: tabular Q-learning and PPO
(implemented from scratch in PyTorch). The main experiment compares two reward designs for PPO.

![Risk-aware vs basic reward, ten PPO agents](PPO-results/10_lanes_205_episodes_aware/compare_metrics.png)

## The environment

- A grid world with a configurable number of car lanes (`car_lanes` in `Agents/PPO/config.json`).
  Cars move across their lanes; the agent starts at the bottom and wins by reaching the top row.
- Five actions: stay, up, right, down, left.
- The state is the x position of every car plus the agent's x and y position.
- An episode ends on a collision or on reaching the goal.

Code: `Environment/Environment.py` (rules and rewards) and `Environment/World_Sprites.py` (sprites and movement).

## The agents

**PPO** (`Agents/PPO/ppoAgent.py`): separate actor and critic networks, an experience queue,
generalized advantage estimation, a clipped policy objective with a value loss and an entropy
bonus, and per-episode metrics (win rate, risky moves, distance to the nearest car, action entropy).

**Tabular Q-learning** (`Agents/Tabular/QAgent.py`): an epsilon-greedy baseline. The state space
grows quickly with the number of lanes, so it was run on 1 to 6 lanes.

## The experiment: two reward designs

Both are step functions in `Environment/Environment.py`.

| Name in code | Reward |
|---|---|
| `none_aware` (basic) | -1 per move, -40 on a collision, a large positive reward at the goal |
| `aware` (risk-aware) | The same terminal rewards, plus shaping on every step: a penalty when the nearest car is close and approaching, a small bonus for keeping distance, and a small term that favors progress toward the goal |

For each design we trained several independent PPO agents and averaged their curves. The figure
above is from ten agents per design on a 10-lane highway, 205 episodes each. The risk-aware reward
learned faster and reached a higher win rate (mean about 0.66 against about 0.50), and its agents
kept a larger average distance from cars.

Raw metrics and plots for every run are in `PPO-results/`; Q-learning results are in `Results/`.

## Running it

```
pip install -r requirements.txt
python main.py
```

As committed, `main.py` redraws the comparison figure from the saved metrics. To train instead,
call `main()` at the bottom of the file. `agent_type` at the top selects the agent
(`"Q-Learning"`, `"manual_control"`, anything else trains PPO), and `Agents/PPO/config.json` sets
the number of lanes, episodes and agents, and which reward designs to run.

## Layout

```
Agents/        PPO and Q-learning agents, PPO config
Environment/   highway environment and sprites
Games/         training loops for PPO and Q-learning
PPO-results/   metrics and plots for each PPO run
Results/       Q-learning results and post-processing
archive/       an earlier agent that did not work, kept for reference
```

## Who did what

The commit history has the detail. In short: the environment, the PPO agent and its training
and metrics, and the Q-learning agent came from one of us; the Q-learning trainer, the results
files and the plotting came from the other.
