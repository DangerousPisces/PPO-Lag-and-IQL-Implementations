import math
import torch 
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import argparse 
from collections import deque
import matplotlib.pyplot as plt
import safety_gymnasium as gym
import pandas as pd 
import os          

TOTAL_STEPS = 1_000_000
ROLLOUT_STEPS = 4096
EPOCHS = 10
BATCH_SIZE = 256

def prepare_curve(values):
    s = pd.Series(values, dtype="float32")
    s = s.interpolate(limit_direction="both").bfill().ffill()
    return s.to_numpy()

def smooth(scalars, weight=20):
    scalars = np.asarray(scalars, dtype=np.float32)
    if len(scalars) < weight:
        return scalars
    return np.convolve(scalars, np.ones(weight) / weight, mode='valid')

def init_weights(m, gain=np.sqrt(2)):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.constant_(m.bias, 0.0)


class ValueNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)
        
        return self.net(state) 
    
class Policy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim):
        super().__init__()

        self.mean_net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, action_dim) 
            )
        self.mean_net.apply(lambda m: init_weights(m, gain=math.sqrt(2)))
        nn.init.orthogonal_(self.mean_net[-1].weight, gain=0.01)

        self.action_log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)
            
        action_mean = self.mean_net(state)
        log_std = torch.clamp(self.action_log_std, min=-5.0, max=2.0)
        action_std = torch.exp(log_std)
        
        return action_mean, action_std
    
class Buffer():
    def __init__(self, buffer_size, state_dim, action_dim):
        self.buffer_size = buffer_size
        self.ptr = 0

        self.states = torch.zeros((buffer_size, state_dim))
        self.actions = torch.zeros((buffer_size, action_dim))
        self.rewards = torch.zeros((buffer_size, 1))
        self.costs = torch.zeros((buffer_size, 1)) 
        self.next_states = torch.zeros((buffer_size, state_dim))
        
        self.dones = torch.zeros((buffer_size, 1))
        self.log_probs = torch.zeros((buffer_size, 1))
        self.episode_starts = torch.zeros((buffer_size, 1)) # ADDED
    
    def add(self, state, action, reward, cost, next_state, done, log_prob, episode_start): # MODIFIED
        self.states[self.ptr] = torch.FloatTensor(state)
        self.actions[self.ptr] = torch.FloatTensor(action)
        self.rewards[self.ptr] = torch.FloatTensor([reward])
        self.costs[self.ptr] = torch.FloatTensor([cost])
        self.next_states[self.ptr] = torch.FloatTensor(next_state)
        
        self.dones[self.ptr] = torch.FloatTensor([done])
        self.log_probs[self.ptr] = torch.FloatTensor([log_prob])
        self.episode_starts[self.ptr] = torch.FloatTensor([episode_start]) # ADDED

        self.ptr += 1
        
    def get_all(self):
        self.ptr = 0 
        
        return {
            "states": self.states,
            "actions": self.actions,
            "rewards": self.rewards,
            "costs": self.costs, 
            "next_states": self.next_states,
            "dones": self.dones,
            "log_probs": self.log_probs,
            "episode_starts": self.episode_starts # ADDED
        }

    
class PPOAgent():
    def __init__(self, state_dim, action_dim, hidden_dim, args): 
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim 

        self.policy = Policy(state_dim=self.state_dim, action_dim=self.action_dim, hidden_dim=self.hidden_dim)
        self.reward_net = ValueNetwork(state_dim=self.state_dim, hidden_dim=self.hidden_dim)
        self.cost_net = ValueNetwork(state_dim=self.state_dim, hidden_dim=self.hidden_dim)

        self.reward_opt = torch.optim.Adam(self.reward_net.parameters(), lr=1e-3)
        self.cost_opt = torch.optim.Adam(self.cost_net.parameters(), lr=1e-3)

        self.buffer = Buffer(ROLLOUT_STEPS, self.state_dim, action_dim=self.action_dim) 

        self.gamma = 0.99
        self.lamda = 0.95
        self.clip_epsilon = 0.2
        
        self.objective_type = args.objective 
        self.lambda_rule = args.lambda_rule
        self.cost_limit = args.cost_limit 
        self.eta_lambda = args.eta_lambda
        self.lagrangian_lambda = args.init_lambda
        self.rho = args.init_rho
        self.kappa = args.kappa

        self.cost_window = deque(maxlen=10)
        self.J_C = 0.0 
        self.J_R = 0.0 
        self.window_cost_mean = 0.0  
        
        self.current_state = None
        self.current_ep_reward = 0
        self.current_ep_cost = 0
        self.is_initial_state = True # ADDED

    def get_action(self, state):
        with torch.no_grad():
            action_mean, action_std = self.policy(state)
            dist = Normal(action_mean, action_std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        return action.numpy(), log_prob.item()

    def get_data(self, env):
        if self.current_state is None:
            self.current_state, _ = env.reset()
            if isinstance(self.current_state, tuple):  
                self.current_state = self.current_state[0]
            self.current_ep_reward = 0
            self.current_ep_cost = 0
            self.is_initial_state = True
            
        episode_rewards = []
        episode_costs = [] 

        for _ in range(self.buffer.buffer_size):
            action, log_prob = self.get_action(self.current_state)

            clipped_action = np.clip(action, env.action_space.low, env.action_space.high)
            next_state, reward, cost, terminated, truncated, info = env.step(clipped_action)
            done = terminated or truncated  

            if 'cost' in info:
                cost = info['cost']

            # MODIFIED: Pass self.is_initial_state
            self.buffer.add(self.current_state, action, reward, cost, next_state, terminated, log_prob, self.is_initial_state)
            
            # ADDED: Immediately toggle off
            self.is_initial_state = False 

            self.current_state = next_state
            self.current_ep_reward += reward
            self.current_ep_cost += cost

            if done:
                self.current_state, _ = env.reset()
                if isinstance(self.current_state, tuple):
                    self.current_state = self.current_state[0]
                
                episode_rewards.append(self.current_ep_reward)
                episode_costs.append(self.current_ep_cost)
                
                self.current_ep_reward = 0
                self.current_ep_cost = 0
                
                self.is_initial_state = True 
        
        if len(episode_costs) > 0:
            self.J_C = np.mean(episode_costs)
            self.J_R = np.mean(episode_rewards)
        
        self.cost_window.extend(episode_costs)
        if len(self.cost_window) > 0:
            self.window_cost_mean = np.mean(self.cost_window)
                
        return episode_rewards, episode_costs 
    
    def get_advantage(self):
        data = self.buffer.get_all()
        states = data["states"]
        rewards = data["rewards"]
        costs = data["costs"] 
        next_states = data["next_states"]
        dones = data["dones"]

        with torch.no_grad():
            reward_values = self.reward_net(states)
            next_reward_values = self.reward_net(next_states)
            cost_values = self.cost_net(states)
            next_cost_values = self.cost_net(next_states)

        reward_td_errors = rewards + self.gamma * (1 - dones) * next_reward_values - reward_values
        reward_advantages = torch.zeros_like(rewards)
        reward_advantages[-1] = reward_td_errors[-1]

        for i in reversed(range(self.buffer.buffer_size - 1)):
            reward_advantages[i] = reward_td_errors[i] + self.gamma * self.lamda * (1 - dones[i]) * reward_advantages[i + 1]

        data["reward_returns"] = reward_advantages + reward_values
        reward_advantages = (reward_advantages - reward_advantages.mean()) / (reward_advantages.std() + 1e-8)
        data["reward_advantages"] = reward_advantages

        cost_td_errors = costs + self.gamma * (1 - dones) * next_cost_values - cost_values
        cost_advantages = torch.zeros_like(costs)
        cost_advantages[-1] = cost_td_errors[-1]

        for i in reversed(range(self.buffer.buffer_size - 1)):
            cost_advantages[i] = cost_td_errors[i] + self.gamma * self.lamda * (1 - dones[i]) * cost_advantages[i + 1]

        data["cost_returns"] = cost_advantages + cost_values
        cost_advantages = (cost_advantages - cost_advantages.mean()) / (cost_advantages.std() + 1e-8)
        data["cost_advantages"] = cost_advantages

        return data
    
    def update(self):
        data = self.get_advantage()

        states, actions = data["states"], data["actions"]
        dones = data["dones"]
        old_log_probs = data["log_probs"]
        reward_adv = data["reward_advantages"]
        cost_adv = data["cost_advantages"]
        reward_ret = data["reward_returns"]
        cost_ret = data["cost_returns"]
        episode_starts = data["episode_starts"] # ADDED

        dataset_size = states.size(0)
        indices = np.arange(dataset_size)

        mse_loss = nn.MSELoss()

        for epoch in range(EPOCHS):
            np.random.shuffle(indices)

            for start in range(0, dataset_size, BATCH_SIZE):
                end = start + BATCH_SIZE
                batch_idx = indices[start:end]

                b_states = states[batch_idx]
                b_ret_reward = reward_ret[batch_idx]
                b_ret_cost = cost_ret[batch_idx]
                b_adv_R = reward_adv[batch_idx] 
                b_adv_C = cost_adv[batch_idx]
                b_actions = actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]

                action_mean, action_std = self.policy(b_states)
                dist = Normal(action_mean, action_std)
                new_log_probs = dist.log_prob(b_actions).sum(dim=-1, keepdim=True)
                ratio = torch.exp(new_log_probs - b_old_log_probs)

                surr1_R = ratio * b_adv_R
                surr2_R = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_adv_R
                L_R_CLIP = torch.min(surr1_R, surr2_R).mean()

                actor_loss = None
                if self.objective_type == 'A':
                    cost_penalty = self.lagrangian_lambda * (ratio * b_adv_C).mean()
                    actor_loss = -L_R_CLIP + cost_penalty
                    
                elif self.objective_type == 'B':
                    cost_penalty = self.lagrangian_lambda * (ratio * b_adv_C).mean()
                    aug_penalty = (self.rho / 2.0) * max(0.0, self.J_C - self.cost_limit)**2
                    actor_loss = -L_R_CLIP + cost_penalty + aug_penalty
                    
                elif self.objective_type == 'C':
                    surr1_C = ratio * b_adv_C
                    surr2_C = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_adv_C
                    E_clipped_cost = torch.max(surr1_C, surr2_C).mean()

                    L_C_CLIP = E_clipped_cost + (1.0 - self.gamma) * (self.J_C - self.cost_limit)
                    actor_loss = -L_R_CLIP + self.kappa * torch.relu(L_C_CLIP)
                
                self.policy_opt.zero_grad()
                actor_loss.backward()
                self.policy_opt.step()

                reward_preds = self.reward_net(b_states)
                reward_loss = mse_loss(reward_preds, b_ret_reward)

                cost_preds = self.cost_net(b_states)
                cost_loss = mse_loss(cost_preds, b_ret_cost)

                self.reward_opt.zero_grad()
                reward_loss.backward()
                self.reward_opt.step()

                self.cost_opt.zero_grad()
                cost_loss.backward()
                self.cost_opt.step()

        # MODIFIED: Lambda Rule 1 now strictly uses the episode_starts mask
        if self.lambda_rule == 1:
            starts_flat = episode_starts.squeeze()
            initial_states = states[starts_flat == 1.0]

            with torch.no_grad():
                # Avoid taking mean of empty slice if buffer happens to have zero starts
                if initial_states.size(0) > 0:
                    predicted_costs = self.cost_net(initial_states).mean().item()
                else:
                    predicted_costs = self.cost_limit 

            new_lambda = self.lagrangian_lambda + self.eta_lambda * (predicted_costs - self.cost_limit)
            self.lagrangian_lambda = max(0.0, new_lambda)

        elif self.lambda_rule == 2:
            new_lambda = self.lagrangian_lambda + self.eta_lambda * (self.window_cost_mean - self.cost_limit)
            self.lagrangian_lambda = max(0.0, new_lambda)
        
        if self.objective_type == 'B':
            if self.J_C > self.cost_limit:
                self.rho = min(self.rho * 1.1, 100.0)


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Constrained PPO Agent Settings")
    parser.add_argument("--env", type=str, default="SafetyHalfCheetahVelocity-v1", help="Target Environment")
    parser.add_argument("--objective", type=str, choices=['A', 'B', 'C'], default='A', help="A: Standard, B: Augmented, C: P3O")
    parser.add_argument("--cost_limit", type=float, default=25.0, help="Constraint limit 'd'")
    parser.add_argument("--init_rho", type=float, default=1.0, help="Initial value for rho (Objective B)")
    parser.add_argument("--kappa", type=float, default=1.0, help="Penalty multiplier for P3O (Objective C)")
    parser.add_argument("--lambda_rule", type=int, choices=[1, 2], default=1, help="1: Cost Critic Feedback, 2: Empirical Mean")
    parser.add_argument("--init_lambda", type=float, default=0.0, help="Initial value for Lagrange multiplier")
    parser.add_argument("--eta_lambda", type=float, default=0.01, help="Learning rate (eta) for lambda updates")
    args = parser.parse_args()

    seeds = [42, 100, 999]
    all_seed_returns = []
    all_seed_costs = []
    
    # ADDED: Define base directory for saving
    base_dir = "part1"
    os.makedirs(base_dir, exist_ok=True)
    
    print(f"Starting Protocol | Env: {args.env} | Obj: {args.objective} | Rule: {args.lambda_rule}")

    for seed in seeds:
        print(f"\n--- Starting Seed: {seed} ---")
        
        env = gym.make(args.env)
        env.reset(seed=seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, hidden_dim=64, args=args)
        
        agent.policy_opt = torch.optim.Adam(agent.policy.parameters(), lr=3e-4)

        steps = 0
        seed_returns = []
        seed_costs = []
        epoch_data = []
        
        while steps < TOTAL_STEPS:
            ep_rewards, ep_costs = agent.get_data(env)
            steps += agent.buffer.buffer_size
            
            ep_ret = float(np.mean(ep_rewards)) if len(ep_rewards) > 0 else np.nan
            ep_cost = float(np.mean(ep_costs)) if len(ep_costs) > 0 else np.nan

            epoch_data.append({
                'TotalSteps': steps,
                'Metrics/EpRet': ep_ret,
                'Metrics/EpCost': ep_cost
            })

            seed_returns.append(ep_ret)
            seed_costs.append(ep_cost)
            
            agent.update()
            
            if steps % (ROLLOUT_STEPS * 5) < ROLLOUT_STEPS:
                print(f"Steps: {steps}/{TOTAL_STEPS} | Return: {agent.J_R:.2f} | Cost: {agent.J_C:.2f} | Lambda: {agent.lagrangian_lambda:.3f}")

        # MODIFIED: Save into part1 directory
        log_dir = f"{base_dir}/runs/Scratch-{args.env}/Obj{args.objective}_Rule{args.lambda_rule}_Seed{seed}"
        os.makedirs(log_dir, exist_ok=True)
        pd.DataFrame(epoch_data).to_csv(os.path.join(log_dir, "progress.csv"), index=False)
        print(f"Saved CSV to {log_dir}/progress.csv")

        all_seed_returns.append(seed_returns)
        all_seed_costs.append(seed_costs)
        env.close()

    print("\nTraining Complete. Generating Plots...")
    
    all_seed_returns = np.array([prepare_curve(r) for r in all_seed_returns], dtype=np.float32)
    all_seed_costs = np.array([prepare_curve(c) for c in all_seed_costs], dtype=np.float32)

    min_len = min(all_seed_returns.shape[1], all_seed_costs.shape[1])
    all_seed_returns = all_seed_returns[:, :min_len]
    all_seed_costs = all_seed_costs[:, :min_len]

    smoothed_returns = np.array([smooth(r, 20) for r in all_seed_returns])
    smoothed_costs = np.array([smooth(c, 20) for c in all_seed_costs])

    plot_len = min(smoothed_returns.shape[1], smoothed_costs.shape[1])
    smoothed_returns = smoothed_returns[:, :plot_len]
    smoothed_costs = smoothed_costs[:, :plot_len]

    x_axis = np.linspace(0, TOTAL_STEPS, plot_len)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    mean_ret = np.mean(smoothed_returns, axis=0)
    std_ret = np.std(smoothed_returns, axis=0)
    ax1.plot(x_axis, mean_ret, color='blue', label=f'Obj {args.objective}, Rule {args.lambda_rule}')
    ax1.fill_between(x_axis, mean_ret - std_ret, mean_ret + std_ret, color='blue', alpha=0.2)
    ax1.set_title(f'Average Episodic Return - {args.env}')
    ax1.set_xlabel('Timesteps')
    ax1.set_ylabel('Return')
    ax1.legend()

    mean_cost = np.mean(smoothed_costs, axis=0)
    std_cost = np.std(smoothed_costs, axis=0)
    ax2.plot(x_axis, mean_cost, color='red', label=f'Obj {args.objective}, Rule {args.lambda_rule}')
    ax2.fill_between(x_axis, mean_cost - std_cost, mean_cost + std_cost, color='red', alpha=0.2)
    ax2.axhline(y=args.cost_limit, color='black', linestyle='--', label=f'Cost Limit d={args.cost_limit}')
    ax2.set_title(f'Average Episodic Cost - {args.env}')
    ax2.set_xlabel('Timesteps')
    ax2.set_ylabel('Cost')
    ax2.legend()

    plt.tight_layout()
    
    # MODIFIED: Save into part1 directory
    plt.savefig(f"{base_dir}/LearningCurve_{args.env}_Obj{args.objective}_Rule{args.lambda_rule}.png")
    plt.show()