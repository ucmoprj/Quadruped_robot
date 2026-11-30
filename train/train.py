"""PPO training on the GPU (MuJoCo Warp + rsl_rl).

Usage (from the repository root):
    .venv-train/bin/python train/train.py --task train/tasks/stand.yaml --run_name stand
    .venv-train/bin/python train/train.py --task train/tasks/walk_flat.yaml --run_name walk_flat

Checkpoints (model_<iter>.pt) and TensorBoard logs go to train/logs/<run_name>/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quad_env import QuadVecEnv, load_task_config  # noqa: E402


def build_train_cfg(save_interval: int = 50) -> dict:
    """PPO and network settings (play.py rebuilds the same network from this)."""
    return {
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4, "clip_param": 0.2,
            "gamma": 0.99, "lam": 0.95, "value_loss_coef": 1.0, "entropy_coef": 0.01,
            "learning_rate": 1.0e-3, "max_grad_norm": 1.0, "schedule": "adaptive", "desired_kl": 0.01,
        },
        "actor": {
            "class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
        },
        "critic": {
            "class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu",
            "obs_normalization": True,
        },
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "num_steps_per_env": 24,
        "save_interval": save_interval,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--save_interval", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint to start from (same observation size)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_task_config(args.task)
    env = QuadVecEnv(cfg, num_envs=args.num_envs, device=args.device, seed=args.seed)

    run_name = args.run_name or f"{Path(args.task).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir = Path(__file__).parent / "logs" / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.task, log_dir / "task.yaml")  # play.py reads it back

    from rsl_rl.runners import OnPolicyRunner
    runner = OnPolicyRunner(env, build_train_cfg(args.save_interval), log_dir=str(log_dir), device=args.device)
    if args.resume:
        runner.load(args.resume, load_cfg={"actor": True, "critic": True}, strict=True)

    print(f"Task {Path(args.task).name} | {env.num_obs} inputs, {env.num_actions} actions | "
          f"{args.num_envs} envs | logs {log_dir}")
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    print(f"Done. Checkpoints in {log_dir}")


if __name__ == "__main__":
    main()
