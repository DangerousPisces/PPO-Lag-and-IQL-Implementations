import d3rlpy
import minari
from d3rlpy.algos.qlearning.iql import IQLConfig
from d3rlpy.algos import TD3PlusBCConfig
from d3rlpy.algos import CQLConfig
from d3rlpy.metrics import EnvironmentEvaluator

from d3rlpy.preprocessing import StandardObservationScaler, StandardRewardScaler
from d3rlpy.torch_utility import TorchMiniBatch

import numpy as np
import torch
import argparse
import os
import sys
import subprocess
import traceback
import pandas as pd
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="IQL+AWR")
parser.add_argument("--dataset", type=str, default="mujoco/hopper/medium-v0")
parser.add_argument("--experiment_name", type=str, default="offline_scaling_exp")
parser.add_argument("--critic_fraction", type=float, default=1.0)
parser.add_argument("--actor_fraction", type=float, default=1.0)
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()


def get_scalar(obj, names, default=np.nan):
    if obj is None:
        return default

    if isinstance(obj, dict):
        search_names = names + ["loss", "td_loss", "critic_loss", "actor_loss", "value_loss", "q_loss"]
        for name in search_names:
            if name in obj:
                val = obj[name]
                if torch.is_tensor(val):
                    return val.item()
                try:
                    return float(val)
                except Exception:
                    pass
        return default

    search_names = names + ["loss", "td_loss"]
    for name in search_names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if torch.is_tensor(val):
                return val.item()
            try:
                return float(val)
            except Exception:
                pass
    return default


def create_subset_dataset(dataset, fraction, seed=0):
    rng = np.random.default_rng(seed)
    num_episodes = max(1, int(len(dataset.episodes) * fraction))
    idxs = rng.permutation(len(dataset.episodes))[:num_episodes]
    chosen_episodes = [dataset.episodes[i] for i in idxs]

    obs, acts, rews, terms, times = [], [], [], [], []

    for episode in chosen_episodes:
        obs.append(episode.observations)
        acts.append(episode.actions)
        rews.append(episode.rewards)

        step_terminals = np.zeros(len(episode.rewards), dtype=np.float32)
        step_timeouts = np.zeros(len(episode.rewards), dtype=np.float32)

        if episode.terminated:
            step_terminals[-1] = 1.0
        else:
            step_timeouts[-1] = 1.0

        terms.append(step_terminals)
        times.append(step_timeouts)

    return d3rlpy.dataset.MDPDataset(
        observations=np.concatenate(obs, axis=0),
        actions=np.concatenate(acts, axis=0),
        rewards=np.concatenate(rews, axis=0),
        terminals=np.concatenate(terms, axis=0),
        timeouts=np.concatenate(times, axis=0),
    )


def get_obs_scaler(dataset):
    obs = np.concatenate([ep.observations for ep in dataset.episodes], axis=0)
    std = np.std(obs, axis=0)
    std[std < 1e-6] = 1.0
    return StandardObservationScaler(mean=np.mean(obs, axis=0), std=std)


def get_rew_scaler(dataset, dataset_id):
    if "kitchen" in dataset_id.lower():
        return None
    rews = np.concatenate([ep.rewards for ep in dataset.episodes], axis=0)
    std = np.std(rews)
    if std < 1e-6:
        std = 1.0
    return StandardRewardScaler(mean=np.mean(rews), std=std)


def load_minari_dataset(dataset_id: str):
    try:
        return d3rlpy.datasets.get_minari(dataset_id)
    except ImportError as e:
        msg = str(e)
        if "huggingface_hub" in msg or "minari is not installed" in msg:
            print("[INFO] Installing minari[hf] and huggingface_hub...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "minari[hf]", "huggingface_hub"], check=True)
            return d3rlpy.datasets.get_minari(dataset_id)
        raise


if __name__ == "__main__":
    try:
        print(f"Starting single run for: {args.config}", flush=True)
        print(f"Dataset: {args.dataset} | Critic: {args.critic_fraction} | Actor: {args.actor_fraction}", flush=True)

        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        dataset, env = load_minari_dataset(args.dataset)

        # Unique directory generation
        safe_dataset_name = args.dataset.replace('/', '_')
        run_log_dir = (
            f"runs_copy/{args.experiment_name}/"
            f"{args.config}_{safe_dataset_name}_c{args.critic_fraction}_a{args.actor_fraction}_seed{args.seed}"
        )
        os.makedirs(run_log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=run_log_dir)

        print("Building Critic dataset...", flush=True)
        critic_dataset = create_subset_dataset(dataset, args.critic_fraction, seed=args.seed)

        print("Building Actor dataset...", flush=True)
        actor_dataset = create_subset_dataset(dataset, args.actor_fraction, seed=args.seed + 1)

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        evaluator = EnvironmentEvaluator(env, n_trials=10)

        final_eval_score = np.nan
        eval_scores = []
        eval_steps = []

        ############################
        # IQL + AWR
        ############################
        if args.config == "IQL+AWR":
            obs_scaler = get_obs_scaler(critic_dataset)
            rew_scaler = get_rew_scaler(critic_dataset, args.dataset)

            algo = IQLConfig(
                actor_learning_rate=3e-4,
                critic_learning_rate=3e-4,
                expectile=0.7,
                weight_temp=3.0,
                observation_scaler=obs_scaler,
                reward_scaler=rew_scaler
            ).create(device=device)

            algo.build_with_dataset(critic_dataset)
            impl = algo.impl

            pretrain_steps = 300000
            total_steps = 1000000
            batch_size = 256
            gamma = algo.config.gamma

            pbar = tqdm(range(total_steps), desc="Staged Training")

            for step in pbar:
                if step <= pretrain_steps:
                    batch = critic_dataset.sample_transition_batch(batch_size)
                else:
                    batch = actor_dataset.sample_transition_batch(batch_size)

                batch = TorchMiniBatch.from_batch(batch=batch, device=device, gamma=gamma, compute_returns_to_go=False)

                critic_loss_obj, actor_loss_obj = None, None

                if step <= pretrain_steps:
                    critic_loss_obj = impl.update_critic(batch)
                    impl.update_critic_target()
                else:
                    actor_loss_obj = impl.update_actor(batch)

                if step % 100 == 0:
                    if critic_loss_obj is not None:
                        writer.add_scalar("Loss/Critic", get_scalar(critic_loss_obj, ["critic_loss", "q_loss"]), step)
                        writer.add_scalar("Loss/Value", get_scalar(critic_loss_obj, ["value_loss"]), step)
                    if actor_loss_obj is not None:
                        writer.add_scalar("Loss/Actor", get_scalar(actor_loss_obj, ["actor_loss"]), step)

                if step % 5000 == 0:
                    eval_score = evaluator(algo, dataset=None)
                    eval_scores.append(eval_score)
                    eval_steps.append(step)
                    final_eval_score = eval_score
                    writer.add_scalar("Environment/Average_Reward", eval_score, step)
                    pbar.set_description(f"Eval Score: {eval_score:.2f}")

            writer.close()

        ############################
        # TD3+BC
        ############################
        if args.config == "TD3+BC":
            obs_scaler = get_obs_scaler(critic_dataset)
            rew_scaler = get_rew_scaler(critic_dataset, args.dataset)

            algo = TD3PlusBCConfig(
                batch_size=256, alpha=2.5, actor_learning_rate=3e-4, critic_learning_rate=3e-4,
                observation_scaler=obs_scaler, reward_scaler=rew_scaler,
            ).create(device=device)

            algo.build_with_dataset(critic_dataset)
            impl = algo.impl

            pretrain_steps = 300000
            total_steps = 1000000
            batch_size = 256
            gamma = algo.config.gamma

            pbar = tqdm(range(total_steps), desc="Staged Training")

            for step in pbar:
                if step <= pretrain_steps:
                    batch = critic_dataset.sample_transition_batch(batch_size)
                else:
                    batch = actor_dataset.sample_transition_batch(batch_size)

                batch = TorchMiniBatch.from_batch(batch=batch, device=device, gamma=gamma, compute_returns_to_go=False)

                critic_loss_obj, actor_loss_obj = None, None

                if step <= pretrain_steps:
                    critic_loss_obj = impl.update_critic(batch)
                    impl.update_critic_target()
                else:
                    actor_loss_obj = impl.update_actor(batch)
                    impl.update_actor_target()

                if step % 100 == 0:
                    if critic_loss_obj is not None:
                        writer.add_scalar("Loss/Critic", get_scalar(critic_loss_obj, ["critic_loss", "q_loss"]), step)
                    if actor_loss_obj is not None:
                        writer.add_scalar("Loss/Actor", get_scalar(actor_loss_obj, ["actor_loss"]), step)

                if step % 5000 == 0:
                    eval_score = evaluator(algo, dataset=None)
                    eval_scores.append(eval_score)
                    eval_steps.append(step)
                    final_eval_score = eval_score
                    writer.add_scalar("Environment/Average_Reward", eval_score, step)
                    pbar.set_description(f"Eval Score: {eval_score:.2f}")

            writer.close()

        ############################
        # CQL + AWR
        ############################
        if args.config == "CQL+AWR": 
            obs_scaler = get_obs_scaler(critic_dataset)
            rew_scaler = get_rew_scaler(critic_dataset, args.dataset)

            algo = CQLConfig(
                batch_size=256, actor_learning_rate=3e-5, critic_learning_rate=3e-4,
                conservative_weight=5.0, soft_q_backup=False,
                observation_scaler=obs_scaler, reward_scaler=rew_scaler,
            ).create(device=device)

            algo.build_with_dataset(critic_dataset)
            impl = algo.impl

            pretrain_steps = 300000
            total_steps = 1000000
            batch_size = 256
            gamma = algo.config.gamma

            pbar = tqdm(range(total_steps), desc="Staged Training")

            for step in pbar:
                if step <= pretrain_steps:
                    batch = critic_dataset.sample_transition_batch(batch_size)
                else:
                    batch = actor_dataset.sample_transition_batch(batch_size)

                batch = TorchMiniBatch.from_batch(batch=batch, device=device, gamma=gamma, compute_returns_to_go=False)

                critic_loss_obj, actor_loss_obj = None, None

                if step <= pretrain_steps:
                    critic_loss_obj = impl.update_critic(batch)
                    impl.update_critic_target()
                else:
                    actor_loss_obj = impl.update_actor(batch)

                if step % 100 == 0:
                    if critic_loss_obj is not None:
                        writer.add_scalar("Loss/Critic", get_scalar(critic_loss_obj, ["critic_loss", "q_loss"]), step)
                    if actor_loss_obj is not None:
                        writer.add_scalar("Loss/Actor", get_scalar(actor_loss_obj, ["actor_loss"]), step)

                if step % 5000 == 0:
                    eval_score = evaluator(algo, dataset=None)
                    eval_scores.append(eval_score)
                    eval_steps.append(step)
                    final_eval_score = eval_score
                    writer.add_scalar("Environment/Average_Reward", eval_score, step)
                    pbar.set_description(f"Eval Score: {eval_score:.2f}")

            writer.close()

        # ================= SAVE ALL DELIVERABLES FOR LATER =================
        curve_path = os.path.join(run_log_dir, "learning_curve.csv")
        curve_df = pd.DataFrame({"step": eval_steps, "eval_score": eval_scores})
        curve_df.to_csv(curve_path, index=False)

        summary_path = os.path.join(run_log_dir, "summary.csv")
        summary_df = pd.DataFrame([{
            "config": args.config,
            "dataset": args.dataset,
            "critic_fraction": args.critic_fraction,
            "actor_fraction": args.actor_fraction,
            "seed": args.seed,
            "final_eval_score": final_eval_score,
            "num_eval_points": len(eval_scores),
        }])
        summary_df.to_csv(summary_path, index=False)

        print(f"[{args.config}] Finished successfully. Stored to: {run_log_dir}", flush=True)

    except Exception:
        print(f"\n[FATAL ERROR] {args.config} | {args.dataset} | c{args.critic_fraction} | a{args.actor_fraction}", flush=True)
        traceback.print_exc()
        sys.exit(1)
