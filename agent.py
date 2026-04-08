import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
import torch
from experience_reply import ReplayMemory
import itertools
import yaml
import torch.nn as nn
import torch.optim as optim
import random
import os
import argparse

# Device setup (GPU if available, else CPU)
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  # Mac only
    device = "mps"
else:
    device = "cpu"

print("Using device:", device)

# Directory to save logs and models
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent():
    def __init__(self, param_set):
        self.param_set = param_set

        # Load parameters from YAML
        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
        params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.mini_batch_size = params["mini_batch_size"]
        self.replay_memory_size = params["replay_memory_size"]

        self.network_sync_rate = params["network_sync_rate"]
        self.reward_threshold = params["reward_threshold"]

        self.loss_fnx = nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{param_set}_clean.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{param_set}.pt")

    def run(self, istraining=True, render=False, start_episode=0, test_episodes=1):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states = env.observation_space.shape[0]
        num_action = env.action_space.n

        policy_dqn = DQN(num_states, num_action).to(device)

        if istraining:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_action).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps = 0
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            best_reward = float('-inf')
        else:
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy_dqn.eval()

        for episode in itertools.count(start=start_episode):
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float32).to(device)
            episode_reward = 0
            terminated = False

            while not terminated and episode_reward < self.reward_threshold:
                if istraining and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action, dtype=torch.long).to(device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(0)).argmax()

                next_state, reward, terminated, _, _ = env.step(action.item())

                episode_reward += reward

                reward = torch.tensor(reward, dtype=torch.float32).to(device)
                next_state = torch.tensor(next_state, dtype=torch.float32).to(device)

                if istraining:
                    memory.append((state.clone(), action.clone(), reward.clone(), next_state.clone(), terminated))

                if istraining and len(memory) > self.mini_batch_size:
                    mini_batch = memory.sample(self.mini_batch_size)
                    self.optimize(mini_batch, policy_dqn, target_dqn)
                    steps += 1

                state = next_state.clone()

            print(f"Episode {episode+1} with total Reward: {episode_reward}")

            if istraining:
                epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)

                if episode_reward > best_reward:
                    log_msg = f"best reward: {episode_reward} for episode {episode+1}"
                    with open(self.LOG_FILE, "a") as log_file:
                        log_file.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

                if steps > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps = 0
            
            # For testing, run only specified number of episodes
            if not istraining and episode >= start_episode + test_episodes - 1:
                break

        # env.close()  # Runs indefinitely until manually stopped

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, rewards, next_states, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations, dtype=torch.float32).to(device)

        with torch.no_grad():
            target_q_values = rewards + (1 - terminations) * self.gamma * target_dqn(next_states).max(1)[0]

        current_q_values = policy_dqn(states).gather(1, actions.unsqueeze(1)).squeeze()
        loss = self.loss_fnx(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or Test Model")
    parser.add_argument('hyperparameters', help='Key in parameters.yaml')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--start-episode', type=int, default=0, help='Start episode number for testing')
    parser.add_argument('--test-episodes', type=int, default=1, help='Number of test episodes to run')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(istraining=True, render=False)
    else:
        dql.run(istraining=False, render=True, start_episode=args.start_episode, test_episodes=args.test_episodes)