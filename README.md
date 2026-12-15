# Quadruped Robot v0.6 — MuJoCo Simulation

MuJoCo model of the Quadruped v0.6 (10 servos, parallelogram knee linkage), a simulator that runs
the original gait code (`mujoco/orig_code/gait_logic/quadruped.py`, unmodified) on it, and GPU
reinforcement-learning training (stand, walk) with the trained models.

> **Robot design: "Quadruped Robot v0.6 - w/ code" by TomKnox**
> ([MakerWorld](https://makerworld.com/en/models/1940077-quadruped-robot-v0-6-w-code),
> [Printables](https://www.printables.com/model/1443108-quadruped-i)), shared under
> **Creative Commons Attribution-NonCommercial (CC BY-NC)**. The 3D parts, assembly guide, bill of
> materials and original code are the designer's work. This repository adds the MuJoCo model built from
> those parts, the simulation and the reinforcement-learning training. Not for commercial use.
> See [NOTICE.md](NOTICE.md) for what comes from the design and what was changed.

Every command has two versions: **DGX Spark** (Ubuntu, aarch64, bash) and **Windows** (x86-64, PowerShell).
Run all commands from the repository root (`Quadruped_robot/`).

## 1. Setup: simulation (`.venv`)

### DGX Spark

Tested on DGX Spark (GB10, Ubuntu aarch64, Python 3.12, MuJoCo 4.0.1).

```bash
sudo apt update
sudo apt install -y git python3-venv libgl1 libglfw3 libegl1   # OpenGL/GLFW viewer, EGL offscreen
git clone git@github.com:ucmoprj/Quadruped_robot.git
cd Quadruped_robot
python3 -m venv .venv
.venv/bin/pip install mujoco numpy
```

### Windows

Needs Python 3.12 (python.org installer, which includes the `py` launcher) and Git for Windows.

```powershell
git clone git@github.com:ucmoprj/Quadruped_robot.git
cd Quadruped_robot
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install mujoco numpy
```

If PowerShell refuses to run scripts, that only affects `Activate.ps1`. The commands here call
`.venv\Scripts\python` directly and do not need it.

## 2. Run the robot in MuJoCo (original gait code)

| | DGX Spark | Windows |
| --- | --- | --- |
| Open the model in the viewer | `.venv/bin/python -m mujoco.viewer --mjcf=mujoco/robot.xml` | `.venv\Scripts\python -m mujoco.viewer --mjcf=mujoco\robot.xml` |
| Walk with the viewer | `.venv/bin/python mujoco/sim_walk.py` | `.venv\Scripts\python mujoco\sim_walk.py` |
| Walk without a window | `.venv/bin/python mujoco/sim_walk.py --headless --vx 2 --duration 10` | `.venv\Scripts\python mujoco\sim_walk.py --headless --vx 2 --duration 10` |

On the Spark, the viewer needs a desktop session (local monitor, or a remote desktop such as NoMachine/VNC).
Over plain SSH, use `--headless`.

### Viewer keys

| Key | Action |
| --- | --- |
| Up / Down | forward / backward momentum (±0.5 per press, max ±4) |
| Left / Right | sideways momentum (±0.5 per press, max ±4) |

The robot starts standing still; press Up a few times to start walking.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--headless` | off | run without a window |
| `--duration` | `10.0` | headless run time (s) |
| `--vx` | `2.0` | headless target stride (momentum[0], cm) |
| `--vz` | `0.0` | headless target side step (momentum[1], cm) |
| `--dt` | `0.005` | sim seconds per gait index (40 indices = 1 step cycle) |

## 3. IMU (BNO085)

One BNO085 board, the same sensor as Robot_dog. The sensor names, their order and the axes all match Robot_dog,
so its IMU noise model and calibration procedure carry over.

| Item | Value |
| --- | --- |
| Mounting | flat on the inside floor of the belly, at the body center (x = 0, y = 0), screwed or on rigid standoffs, away from servos, the buck converter and battery wires |
| `imu` site (body frame) | `0 0 -0.059` m: belly top −61.0 mm + PCB 1.6 mm + chip half-height 0.55 mm |
| Axes | x = head, y = robot's left, z = up |
| Sensors (`sensordata` order) | `imu_gyro` (rad/s, 0–2), `imu_accel` (m/s², gravity included: level and still = 0, 0, +9.81; 3–5), `ground_truth_orientation` (w x y z, simulation only; 6–9) |
| Wiring (Raspberry Pi) | same I2C bus as the PCA9685 (PCA9685 = 0x40, BNO085 = 0x4A) |

`sim_walk.py` prints an IMU summary line at the end of a run (gyro RMS, peak accel, roll/pitch range).

The BNO085 uses I2C clock stretching, which the Raspberry Pi's I2C controller handles poorly. If reads fail,
set `dtparam=i2c_arm_baudrate=400000` in `/boot/firmware/config.txt`, or connect the BNO085 over UART-RVC or SPI.

If the board is mounted somewhere else, change the `imu` site position in both `mujoco/robot.xml` and
`mujoco/build_robot.py`. The accelerometer reading depends on where the sensor sits (see Robot_dog
`course/03a_imu_position_change.md`).

## 4. AI training (reinforcement learning, GPU)

PPO training on the GPU with MuJoCo Warp + rsl_rl (thousands of robots in parallel), in `train/`.
The policy sees only what the real robot has: the BNO085 IMU (gyro, accel, with noise, bias and up to
20 ms latency) and its own last 2 commands. There is no joint feedback and no camera.

| Task | File | Inputs | Goal |
| --- | --- | --- | --- |
| 1. Stand | `train/tasks/stand.yaml` | 26 | balance from a tilted, pushed start, stay quiet |
| 2. Walk (flat) | `train/tasks/walk_flat.yaml` | 29 (+ gait clock 2, speed command 1) | trot forward at 0.05-0.20 m/s |

Actions are 10 servo targets as offsets from the stand pose (the original code's `calibrate()` pose),
limited to 6 rad/s like a real servo.

Trained models are included in `train/models/` (`stand`, `walk_flat`), so you can play them without training.

### 4.1 Setup: training (`.venv-train`, once)

Training uses its own venv, because MuJoCo Warp needs MuJoCo 3.13. It needs an NVIDIA GPU with a
driver that supports CUDA 13.0 (driver 580 or newer).

DGX Spark:

```bash
python3 -m venv .venv-train
.venv-train/bin/pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
.venv-train/bin/pip install -r requirements-train.txt
.venv-train/bin/python -c "import torch, mujoco_warp, rsl_rl; print(torch.cuda.is_available())"   # True
```

Windows (Git for Windows is needed: `mujoco-warp` installs from GitHub):

```powershell
py -3.12 -m venv .venv-train
.venv-train\Scripts\python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
.venv-train\Scripts\python -m pip install -r requirements-train.txt
.venv-train\Scripts\python -c "import torch, mujoco_warp, rsl_rl; print(torch.cuda.is_available())"   # True
```

### 4.2 Train

DGX Spark:

```bash
.venv-train/bin/python train/train.py --task train/tasks/stand.yaml --iterations 500 --run_name stand
.venv-train/bin/python train/train.py --task train/tasks/walk_flat.yaml --iterations 1500 --run_name walk_flat
```

Windows:

```powershell
.venv-train\Scripts\python train\train.py --task train\tasks\stand.yaml --iterations 500 --run_name stand
.venv-train\Scripts\python train\train.py --task train\tasks\walk_flat.yaml --iterations 1500 --run_name walk_flat
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--num_envs` | `4096` | robots simulated in parallel (lower it if the GPU runs out of memory, e.g. 2048) |
| `--iterations` | `1500` | PPO iterations |
| `--run_name` | task + time | log folder `train/logs/<run_name>/` |
| `--resume` | none | start from a checkpoint (same task inputs) |

On the DGX Spark, one iteration with 4096 robots takes about 1.7 s: stand (500) ≈ 15 min, walk (1500) ≈ 45 min.
Checkpoints (`model_<N>.pt`, every 50 iterations) and TensorBoard logs go to `train/logs/<run_name>/`.

### 4.3 Watch training (TensorBoard)

| DGX Spark | Windows |
| --- | --- |
| `.venv-train/bin/tensorboard --logdir train/logs --bind_all` | `.venv-train\Scripts\tensorboard --logdir train\logs` |
| open `http://localhost:6006` (or `http://<spark-ip>:6006` from another PC) | open `http://localhost:6006` |

Useful curves: `Train/mean_reward`, `Train/mean_episode_length` (500 = full 10 s without falling),
`Episode/State/fall_rate`, `Episode/State/vx_error` (walk).

### 4.4 Run a trained model

DGX Spark:

```bash
# included models
.venv-train/bin/python train/play.py --run train/models/stand
.venv-train/bin/python train/play.py --run train/models/walk_flat --vx 0.12
# your own training run (newest checkpoint), also works while training is still running
.venv-train/bin/python train/play.py --run train/logs/walk_flat --vx 0.15
# no window: prints falls, speed vs. command, height, tilt, gyro RMS
.venv-train/bin/python train/play.py --run train/models/walk_flat --headless --duration 20
```

Windows:

```powershell
.venv-train\Scripts\python train\play.py --run train\models\stand
.venv-train\Scripts\python train\play.py --run train\models\walk_flat --vx 0.12
.venv-train\Scripts\python train\play.py --run train\logs\walk_flat --vx 0.15
.venv-train\Scripts\python train\play.py --run train\models\walk_flat --headless --duration 20
```

`--run` uses the folder's `task.yaml` and its newest `model_<N>.pt` (or pass `--checkpoint`).
Viewer keys (walk): Up / Down = speed command ±0.025 m/s. The robot is reset only when it falls.

Windows support: the packages used here all ship Windows wheels (torch cu130, warp-lang, mujoco), but
the Windows commands have not been run on a Windows machine yet. The DGX Spark commands are tested.

## 5. Tests and model building (optional)

These need extra packages:

```bash
.venv/bin/pip install pillow trimesh          # Windows: .venv\Scripts\python -m pip install pillow trimesh
```

For scripts that render images over SSH on the Spark, prefix them with `MUJOCO_GL=egl` (GPU offscreen rendering).
On Windows, use `.venv\Scripts\python mujoco\<script>.py`.

```bash
.venv/bin/python mujoco/test_leg.py     # sweep one leg's servos, check linkage loop error
.venv/bin/python mujoco/test_robot.py   # stand, squat, hip roll
.venv/bin/python mujoco/build_leg.py    # rebuild leg.xml from the STL files
.venv/bin/python mujoco/build_robot.py  # rebuild robot.xml + meshes/ from the STL files
```

The test scripts write images to `mujoco/snapshots/` (overwriting the existing ones), and the build
scripts overwrite `leg.xml`, `robot.xml` and `mujoco/meshes/`.

## Layout

| Path | Contents |
| --- | --- |
| `mujoco/robot.xml`, `mujoco/leg.xml` | full robot / single-leg MuJoCo models |
| `mujoco/sim_walk.py` | gait simulator / viewer |
| `mujoco/orig_code/` | original robot code (gait logic, controllers, video) |
| `train/` | RL environment (`quad_env.py`), `train.py`, `play.py`, task configs in `train/tasks/` |
| `train/models/` | trained models (`stand`, `walk_flat`) with their task config |
| `mujoco/snapshots/` | rendered test images |
| `Quadruped+Robot+v0.6+-+w_+code/` | STL parts |
| `0002-1000_*.pdf` | BOM and assembly guide |
