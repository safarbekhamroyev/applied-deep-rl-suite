"""Run all 6 Reinforcement Learning models sequentially and summarize metrics."""
import subprocess
import sys

MODEL_DIRS = [
    "01_robotic_arm_ppo_td3",
    "02_traffic_signal_dueling_ddqn",
    "03_building_energy_a2c",
    "04_cloud_autoscaling_cql_offline",
    "05_transfer_rl_multi_region_cloud",
    "06_safe_delivery_robot_hierarchical_shield",
]

if __name__ == "__main__":
    for m in MODEL_DIRS:
        print(f"\n>>> Running {m} ...")
        subprocess.run([sys.executable, "src/train.py"], cwd=m, check=True)
    print("\nAll 6 RL models completed successfully!")
