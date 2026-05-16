import omnisafe
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def prepare_curve(values):
    s = pd.Series(values, dtype="float32")
    s = s.interpolate(limit_direction="both").bfill().ffill()
    return s.to_numpy()

def smooth(scalars, weight=20):
    scalars = np.asarray(scalars, dtype=np.float32)
    if len(scalars) < weight:
        return scalars
    return np.convolve(scalars, np.ones(weight) / weight, mode='valid')

def run_experiment():
    environments = [
        'SafetyHalfCheetahVelocity-v1',
        'SafetyHopperVelocity-v1'
    ]
    
    seeds = [42, 100, 999] 
    total_timesteps = 1000000
    cost_limit = 25.0

    # ADDED: Define base directory for saving
    base_dir = "part2"
    os.makedirs(base_dir, exist_ok=True)

    # ==========================================
    # PHASE 1: TRAINING
    # ==========================================
    for env_id in environments:
        for seed in seeds:
            print(f"\n--- Starting Training: {env_id} | Seed: {seed} ---")
            
            custom_cfgs = {
                'train_cfgs': {
                    'total_steps': total_timesteps,
                },
                'seed': seed,
                'lagrange_cfgs': {
                    'cost_limit': cost_limit
                },
                'logger_cfgs': {
                    'log_dir': f'./{base_dir}/runs'
                }
            }
            
            agent = omnisafe.Agent('PPOLag', env_id, custom_cfgs=custom_cfgs)
            agent.learn()
            
    print("\n=== All Training Complete. Moving to Evaluation & Plotting ===")

    base_log_dir = f'{base_dir}/runs'

    for env_id in environments:
        search_pattern = os.path.join(base_log_dir, f'PPOLag-{env_id}', '**', 'progress.csv')
        csv_files = glob.glob(search_pattern, recursive=True)
        
        if len(csv_files) == 0:
            print(f"No CSV files found for {env_id}. Skipping plotting.")
            continue
            
        print(f"Found {len(csv_files)} runs for {env_id}. Processing data...")

        returns, costs = [], []

        for file in csv_files:
            df = pd.read_csv(file)

            if 'Metrics/EpRet' not in df.columns or 'Metrics/EpCost' not in df.columns:
                print(f"Skipping {file} because required columns are missing.")
                continue

            returns.append(df['Metrics/EpRet'].to_numpy(dtype=np.float32))
            costs.append(df['Metrics/EpCost'].to_numpy(dtype=np.float32))

        if len(returns) == 0:
            print(f"No valid runs found for {env_id}. Skipping plotting.")
            continue

        min_len = min(min(len(r) for r in returns), min(len(c) for c in costs))

        returns = np.array([prepare_curve(r[:min_len]) for r in returns], dtype=np.float32)
        costs = np.array([prepare_curve(c[:min_len]) for c in costs], dtype=np.float32)

        smoothed_returns = np.array([smooth(r, 20) for r in returns])
        smoothed_costs = np.array([smooth(c, 20) for c in costs])

        plot_len = min(smoothed_returns.shape[1], smoothed_costs.shape[1])
        smoothed_returns = smoothed_returns[:, :plot_len]
        smoothed_costs = smoothed_costs[:, :plot_len]

        mean_returns = np.mean(smoothed_returns, axis=0)
        std_returns = np.std(smoothed_returns, axis=0)
        mean_costs = np.mean(smoothed_costs, axis=0)
        std_costs = np.std(smoothed_costs, axis=0)
        epochs = np.arange(plot_len)

        summary_df = pd.DataFrame({
            'Epoch': epochs,
            'Mean_Return': mean_returns,
            'Std_Return': std_returns,
            'Mean_Cost': mean_costs,
            'Std_Cost': std_costs
        })
        
        # MODIFIED: Save into part2 directory
        summary_csv_name = f'{base_dir}/Consolidated_Metrics_{env_id}.csv'
        summary_df.to_csv(summary_csv_name, index=False)
        print(f"Saved consolidated summary to: {summary_csv_name}")

        # --- Create the Plots ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Training Metrics: PPOLag on {env_id}', fontsize=16)

        # Plot 1: Episodic Return
        ax1.plot(epochs, mean_returns, color='blue', label='Mean EpRet')
        ax1.fill_between(epochs, mean_returns - std_returns, mean_returns + std_returns, color='blue', alpha=0.2)
        ax1.set_title('Episodic Return')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Return')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)

        # Plot 2: Episodic Cost
        ax2.plot(epochs, mean_costs, color='red', label='Mean EpCost')
        ax2.fill_between(epochs, mean_costs - std_costs, mean_costs + std_costs, color='red', alpha=0.2)
        ax2.axhline(y=cost_limit, color='black', linestyle='--', label=f'Cost Limit (d={cost_limit})')
        ax2.set_title('Episodic Cost')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Cost')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        
        # MODIFIED: Save into part2 directory
        plot_name = f'{base_dir}/Plot_{env_id}.png'
        plt.savefig(plot_name)
        print(f"Saved plot to: {plot_name}\n")
        
        plt.show()

if __name__ == '__main__':
    run_experiment()