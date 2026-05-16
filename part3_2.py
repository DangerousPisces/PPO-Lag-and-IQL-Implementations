import os
import math
import random
import concurrent.futures
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import matplotlib.pyplot as plt
import imageio
import minari
import gymnasium as gym

TOTAL_STEPS   = 1_000_000   # total gradient steps
BATCH_SIZE    = 256
EVAL_EVERY    = 5_000      
EVAL_EPISODES = 10         
N_SEEDS       = 5
HIDDEN_DIM    = 256
LR            = 3e-4
TAU           = 0.7         
BETA          = 3.0         
GAMMA         = 0.99
ALPHA         = 0.005       
DATASET_ID    = "mujoco/hopper/medium-v0"
ENV_ID        = "Hopper-v4"


# ─────────────────────────────────────────────────────────────────────────────
# Network definitions 
# ─────────────────────────────────────────────────────────────────────────────

def init_weights(m, gain=np.sqrt(2)):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.constant_(m.bias, 0.0)


class ValueNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        return self.net(state)


class TwinQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.q1_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.q2_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1_net(sa), self.q2_net(sa)


class Policy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.mean_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.mean_net.apply(lambda m: init_weights(m, gain=math.sqrt(2)))
        nn.init.orthogonal_(self.mean_net[-1].weight, gain=0.01)
        self.action_log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        action_mean = self.mean_net(state)
        log_std = torch.clamp(self.action_log_std, min=-5.0, max=2.0)
        return action_mean, torch.exp(log_std)


class IQLAgent:
    def __init__(self, state_dim, action_dim, device, hidden_dim=256,
                 lr=3e-4, tau=0.7, beta=3.0, gamma=0.99, alpha=0.005):
        self.device = device
        self.tau   = tau
        self.beta  = beta
        self.gamma = gamma
        self.alpha = alpha

        self.q_net        = TwinQNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_q_net = TwinQNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.v_net  = ValueNetwork(state_dim, hidden_dim).to(device)
        self.policy = Policy(state_dim, action_dim, hidden_dim).to(device)

        self.q_optimizer      = torch.optim.Adam(self.q_net.parameters(),  lr=lr)
        self.v_optimizer      = torch.optim.Adam(self.v_net.parameters(),  lr=lr)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

    def expectile_loss(self, diff, expectile):
        weight = torch.where(diff > 0, expectile, (1 - expectile))
        return weight * (diff ** 2)

    def update(self, state, action, reward, next_state, done):
        # ── Value update ──────────────────────────────────────────────────────
        with torch.no_grad():
            tq1, tq2 = self.target_q_net(state, action)
            target_q  = torch.min(tq1, tq2)

        v       = self.v_net(state)
        v_loss  = self.expectile_loss(target_q - v, self.tau).mean()

        self.v_optimizer.zero_grad()
        v_loss.backward()
        self.v_optimizer.step()

        # ── Q update ─────────────────────────────────────────────────────────
        with torch.no_grad():
            next_v   = self.v_net(next_state)
            q_target = reward + self.gamma * (1 - done) * next_v

        q1, q2  = self.q_net(state, action)
        q_loss  = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

        # ── Policy update (AWR / AWBC) ────────────────────────────────────────
        with torch.no_grad():
            v_pi               = self.v_net(state)
            tq1_pi, tq2_pi    = self.target_q_net(state, action)
            adv                = torch.min(tq1_pi, tq2_pi) - v_pi
            exp_adv            = torch.exp(self.beta * adv).clamp(max=100.0)

        action_mean, action_std = self.policy(state)
        dist        = Normal(action_mean, action_std)
        log_prob    = dist.log_prob(action).sum(dim=-1, keepdim=True)
        policy_loss = -(exp_adv * log_prob).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # ── Target-net EMA ────────────────────────────────────────────────────
        for p, tp in zip(self.q_net.parameters(), self.target_q_net.parameters()):
            tp.data.copy_(self.alpha * p.data + (1 - self.alpha) * tp.data)

        return {
            "v_loss":      v_loss.item(),
            "q_loss":      q_loss.item(),
            "policy_loss": policy_loss.item(),
            "v_mean":      v.mean().item(),
        }

    def get_action(self, state, deterministic=False):
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            mean, std = self.policy(state_t)
            if deterministic:
                action = mean
            else:
                action = Normal(mean, std).sample()
        return action.cpu().numpy().flatten()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset helpers (Optimized)
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset_numpy(dataset_id):
    """Download (once) and return flattened numpy arrays."""
    dataset = minari.load_dataset(dataset_id, download=True)
    obs_list, act_list, rew_list, next_obs_list, done_list = [], [], [], [], []

    for ep in dataset.iterate_episodes():
        obs       = ep.observations[:-1]          
        next_obs  = ep.observations[1:]
        actions   = ep.actions                    
        rewards   = ep.rewards                    
        dones     = ep.terminations.astype(np.float32)

        obs_list.append(obs)
        act_list.append(actions)
        rew_list.append(rewards)
        next_obs_list.append(next_obs)
        done_list.append(dones)

    data = {
        "obs":      np.concatenate(obs_list,      axis=0).astype(np.float32),
        "action":   np.concatenate(act_list,      axis=0).astype(np.float32),
        "reward":   np.concatenate(rew_list,      axis=0).astype(np.float32),
        "next_obs": np.concatenate(next_obs_list, axis=0).astype(np.float32),
        "done":     np.concatenate(done_list,     axis=0).astype(np.float32),
    }
    print(f"[Dataset] {dataset_id}: {data['obs'].shape[0]:,} transitions loaded (NumPy).")
    return data


def sample_batch_tensors(data_tensors, batch_size, device):
    """Sample directly from pre-allocated PyTorch tensors."""
    N   = data_tensors["obs"].shape[0]
    idx = torch.randint(0, N, (batch_size,), device=device)

    return (
        data_tensors["obs"][idx],
        data_tensors["action"][idx],
        data_tensors["reward"][idx].unsqueeze(-1),
        data_tensors["next_obs"][idx],
        data_tensors["done"][idx].unsqueeze(-1),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(agent, env_id, n_episodes=10, seed=0):
    """Return mean episodic return over n_episodes (deterministic policy)."""
    env     = gym.make(env_id)
    returns = []
    for ep in range(n_episodes):
        obs, _  = env.reset(seed=seed + ep)
        done    = False
        ep_ret  = 0.0
        while not done:
            action      = agent.get_action(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            ep_ret     += r
            done        = term or trunc
        returns.append(ep_ret)
    env.close()
    return float(np.mean(returns))


# ─────────────────────────────────────────────────────────────────────────────
# GIF recording
# ─────────────────────────────────────────────────────────────────────────────

def record_gif(agent, env_id, save_path, seed=0, fps=30):
    """Roll out one episode with render_mode='rgb_array' and save as a GIF."""
    env    = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    done   = False
    while not done:
        action                 = agent.get_action(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        frames.append(env.render())
        done = term or trunc
    env.close()
    imageio.mimsave(save_path, frames, fps=fps)
    print(f"  [Seed {seed}] GIF saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Training loop for a single seed (Executed by Worker Processes)
# ─────────────────────────────────────────────────────────────────────────────

def train_seed(seed, numpy_data, device, results_dir):
    """Train IQL for TOTAL_STEPS gradient steps on a dedicated process."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Convert NumPy dataset to PyTorch tensors ONCE for this worker process
    data_tensors = {
        k: torch.tensor(v, device=device) for k, v in numpy_data.items()
    }

    state_dim  = data_tensors["obs"].shape[1]
    action_dim = data_tensors["action"].shape[1]

    agent = IQLAgent(
        state_dim, action_dim, device,
        hidden_dim=HIDDEN_DIM, lr=LR,
        tau=TAU, beta=BETA, gamma=GAMMA, alpha=ALPHA,
    )

    eval_steps   = []
    eval_returns = []
    loss_log     = {"v_loss": [], "q_loss": [], "policy_loss": [], "v_mean": []}

    print(f"[Worker] Seed {seed} initialized. Training for {TOTAL_STEPS:,} steps...")
    
    for step in range(1, TOTAL_STEPS + 1):
        s, a, r, ns, d = sample_batch_tensors(data_tensors, BATCH_SIZE, device)
        metrics = agent.update(s, a, r, ns, d)

        for k, v in metrics.items():
            loss_log[k].append(v)

        if step % EVAL_EVERY == 0:
            ret = evaluate(agent, ENV_ID, n_episodes=EVAL_EPISODES, seed=seed * 1000)
            eval_steps.append(step)
            eval_returns.append(ret)
            print(f"  [Seed {seed}] step {step:>8,} | eval return = {ret:.1f}")

    # ── Save GIF for this seed ────────────────────────────────────────────────
    gif_path = os.path.join(results_dir, f"hopper_seed{seed}.gif")
    record_gif(agent, ENV_ID, gif_path, seed=seed)

    # ── Save model checkpoint ─────────────────────────────────────────────────
    ckpt = {
        "policy":   agent.policy.state_dict(),
        "v_net":    agent.v_net.state_dict(),
        "q_net":    agent.q_net.state_dict(),
    }
    torch.save(ckpt, os.path.join(results_dir, f"iql_seed{seed}.pt"))

    return eval_steps, eval_returns, loss_log


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

def smooth(arr, window=10):
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")

def plot_returns(all_steps, all_returns, save_path):
    min_len = min(len(r) for r in all_returns)
    if min_len == 0:
        print("No evaluation data to plot.")
        return
        
    steps   = np.array(all_steps[0][:min_len])
    matrix  = np.array([r[:min_len] for r in all_returns])  

    mean = matrix.mean(axis=0)
    std  = matrix.std(axis=0)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, mean, color="steelblue", label="Mean return")
    ax.fill_between(steps, mean - std, mean + std,
                    alpha=0.25, color="steelblue", label="±1 std")
    ax.set_xlabel("Gradient steps")
    ax.set_ylabel("Average episodic return")
    ax.set_title(f"IQL — {DATASET_ID}\n(mean ± std over {N_SEEDS} seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Return plot saved → {save_path}")

def plot_losses(all_loss_logs, save_path, window=500):
    keys  = ["v_loss", "q_loss", "policy_loss"]
    titles = ["Value Loss", "Q Loss", "Policy Loss"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = plt.cm.tab10.colors

    for ax, key, title in zip(axes, keys, titles):
        for seed_idx, log in enumerate(all_loss_logs):
            arr = smooth(log[key], window)
            ax.plot(arr, color=colors[seed_idx], alpha=0.8,
                    label=f"seed {seed_idx}")
        ax.set_title(title)
        ax.set_xlabel("Gradient steps (smoothed)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    plt.suptitle(f"IQL Training Losses — {DATASET_ID}", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss plot saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main (Parallelized)
# ─────────────────────────────────────────────────────────────────────────────

def main():
    results_dir = "part3_2"
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device("cpu")
    print(f"Using device: {device} for parallel processing.")

    # 1. Load dataset ONCE into main memory as NumPy arrays
    numpy_data = load_dataset_numpy(DATASET_ID)

    all_steps   = [None] * N_SEEDS
    all_returns = [None] * N_SEEDS
    all_losses  = [None] * N_SEEDS

    print(f"\n🚀 Launching {N_SEEDS} parallel training workers...")

    # 2. Spawn multiple processes to train seeds concurrently
    with concurrent.futures.ProcessPoolExecutor(max_workers=N_SEEDS) as executor:
        # Submit all jobs
        futures = {
            executor.submit(train_seed, seed, numpy_data, device, results_dir): seed 
            for seed in range(N_SEEDS)
        }
        
        # Collect results as they finish
        for future in concurrent.futures.as_completed(futures):
            seed = futures[future]
            try:
                steps, returns, losses = future.result()
                all_steps[seed]   = steps
                all_returns[seed] = returns
                all_losses[seed]  = losses
                print(f"✅ Worker for Seed {seed} completed successfully.")
            except Exception as e:
                print(f"❌ Worker for Seed {seed} encountered an error: {e}")

    # 3. Plotting and Final Outputs
    print("\nGenerating final plots...")
    plot_returns(all_steps, all_returns, os.path.join(results_dir, "iql_hopper_returns.png"))
    plot_losses(all_losses, os.path.join(results_dir, "iql_hopper_losses.png"))

    final_returns = [r[-1] for r in all_returns if r is not None]
    if final_returns:
        print("\n── Final evaluation returns ──────────────────────────────")
        for s, ret in enumerate(final_returns):
            print(f"  Seed {s}: {ret:.1f}")
        print(f"  Mean ± Std: {np.mean(final_returns):.1f} ± {np.std(final_returns):.1f}")

# Protect entry point for safe multiprocessing
if __name__ == "__main__":
    main()