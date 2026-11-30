"""Play a trained policy in the MuJoCo viewer, or score it without a window.

The physics runs in the same QuadVecEnv as training (one env on the GPU), so the
observation, action and servo-rate logic are exactly what the policy was trained with.
The viewer shows a CPU copy of the state. No time limit: the robot is only reset when it falls.

Usage (from the repository root):
    .venv-train/bin/python train/play.py --run train/logs/stand
    .venv-train/bin/python train/play.py --run train/logs/walk_flat --vx 0.15
    .venv-train/bin/python train/play.py --run train/logs/walk_flat --headless --duration 20

--run picks the newest model_<N>.pt in the folder (or pass --checkpoint).
Viewer keys (walk tasks): Up / Down = forward speed command ±0.025 m/s.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quad_env import QuadVecEnv, load_task_config  # noqa: E402
from train import build_train_cfg  # noqa: E402


def newest_checkpoint(run: Path) -> Path:
    ckpts = sorted(run.glob("model_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    if not ckpts:
        raise SystemExit(f"no model_*.pt in {run}")
    return ckpts[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="train/logs/<run_name> (uses its task.yaml and newest checkpoint)")
    ap.add_argument("--task", help="task yaml (default: <run>/task.yaml)")
    ap.add_argument("--checkpoint", help="model_<N>.pt (default: newest in --run)")
    ap.add_argument("--vx", type=float, default=None, help="forward speed command, m/s (walk tasks)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--duration", type=float, default=20.0, help="headless run time, s")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    run = Path(args.run) if args.run else None
    task = args.task or (run / "task.yaml")
    ckpt = Path(args.checkpoint) if args.checkpoint else newest_checkpoint(run)
    cfg = load_task_config(task)
    cfg["episode_length_s"] = 1e6  # playback: reset only on a fall

    env = QuadVecEnv(cfg, num_envs=1, device=args.device)
    vc = cfg["velocity_command"]
    if vc:
        env.play_command = args.vx if args.vx is not None else vc.get("play", sum(vc["range"]) / 2)
        env._sample_command(torch.arange(1, device=args.device))

    from rsl_rl.runners import OnPolicyRunner
    runner = OnPolicyRunner(env, build_train_cfg(), log_dir=None, device=args.device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=False, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    print(f"{ckpt} | task {Path(task).name} | {env.num_obs} inputs"
          + (f" | vx command {env.play_command:.3f} m/s" if vc else ""))

    m = env.model
    d = mujoco.MjData(m)
    viewer = None
    if not args.headless:
        import mujoco.viewer as mjviewer

        def key_cb(code):  # 265 up, 264 down
            if vc and code in (265, 264):
                env.play_command = float(np.clip(env.play_command + (0.025 if code == 265 else -0.025), 0.0, 0.3))
                env.vx_cmd[:] = env.play_command
                print(f"vx command {env.play_command:.3f} m/s")
        viewer = mjviewer.launch_passive(m, d, key_callback=key_cb)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = m.body("base").id
        viewer.cam.distance, viewer.cam.elevation = 0.9, -20

    obs = env.get_observations()
    steps = int(args.duration / env.control_dt)
    falls, t = 0, 0
    log = []
    start = env._qpos[0, :2].clone()
    while True:
        t0 = time.perf_counter()
        with torch.inference_mode():
            obs, _, done, extras = env.step(policy(obs))
        if bool(done[0]):
            falls += 1
            print(f"t={t * env.control_dt:.1f}s fell -> reset")
            start = env._qpos[0, :2].clone()
        log.append((env.s_vx[0].item(), env.s_height[0].item(), env.s_up_z[0].item(),
                    *env._sensor[0, env._gyro_sl].tolist(), env.s_contact[0].sum().item()))
        t += 1
        if viewer is not None:
            d.qpos[:] = env._qpos[0].cpu().numpy()
            d.qvel[:] = env._qvel[0].cpu().numpy()
            mujoco.mj_forward(m, d)
            viewer.sync()
            if not viewer.is_running():
                break
            dt = env.control_dt - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)
        elif t >= steps:
            break

    a = np.array(log)
    tilt = np.degrees(np.arccos(np.clip(a[:, 2], -1, 1)))
    dist = (env._qpos[0, :2] - start).norm().item()
    print(f"{t * env.control_dt:.1f} s | falls {falls} | mean vx {a[:, 0].mean():+.3f} m/s"
          + (f" (command {env.play_command:.3f})" if vc else "")
          + f" | distance since last reset {dist * 100:.0f} cm | height {a[:, 1].min() * 1000:.0f}-"
          f"{a[:, 1].max() * 1000:.0f} mm | tilt max {tilt.max():.1f} deg | "
          f"gyro rms {np.sqrt((a[:, 3:6] ** 2).mean(0)).round(2)} rad/s | feet down mean {a[:, 6].mean():.1f}")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
