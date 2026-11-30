# Quadruped Robot v0.6 — MuJoCo Simulation

MuJoCo model of the Quadruped v0.6 (10 servos, parallelogram knee linkage) and a simulator that runs
the original gait code (`mujoco/orig_code/gait_logic/quadruped.py`, unmodified) on it.

## Quick start on NVIDIA DGX Spark (Ubuntu, aarch64)

Tested on DGX Spark (GB10, Ubuntu aarch64, Python 3.12, MuJoCo 4.0.1). MuJoCo ships aarch64 wheels,
so `pip install` works directly.

```bash
# 1. System packages (OpenGL/GLFW for the viewer, EGL for offscreen rendering)
sudo apt update
sudo apt install -y git python3-venv libgl1 libglfw3 libegl1

# 2. Clone and set up
git clone git@github.com:ucmoprj/Quadruped_robot.git
cd Quadruped_robot
python3 -m venv .venv
.venv/bin/pip install mujoco numpy

# 3. Open the robot model in the MuJoCo viewer (no gait, just the model)
.venv/bin/python -m mujoco.viewer --mjcf=mujoco/robot.xml

# 4. Run the walking simulation with the viewer (Up arrow to start walking)
.venv/bin/python mujoco/sim_walk.py
```

The viewer needs a desktop session on the Spark (local monitor, or a remote desktop such as NoMachine/VNC).
Over plain SSH with no display, run headless:

```bash
.venv/bin/python mujoco/sim_walk.py --headless --vx 2 --duration 10
```

For scripts that render images (`test_leg.py`, `test_robot.py`) over SSH, use GPU EGL rendering:

```bash
MUJOCO_GL=egl .venv/bin/python mujoco/test_robot.py
```

## Setup (other machines)

```bash
python3 -m venv .venv
.venv/bin/pip install mujoco numpy
```

## Run the simulation

Run from the repository root.

```bash
# Viewer: arrow keys set the walking momentum (like w/s/a/d in the original controller)
.venv/bin/python mujoco/sim_walk.py

# No window: scripted walk forward, prints distance travelled
.venv/bin/python mujoco/sim_walk.py --headless --vx 2 --duration 10
```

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

## Tests and model building (optional)

These need extra packages:

```bash
.venv/bin/pip install pillow trimesh
```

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
| `mujoco/snapshots/` | rendered test images |
| `Quadruped+Robot+v0.6+-+w_+code/` | STL parts |
| `0002-1000_*.pdf` | BOM and assembly guide |
