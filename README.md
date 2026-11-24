# Quadruped Robot v0.6 — MuJoCo Simulation

MuJoCo model of the Quadruped v0.6 (10 servos, parallelogram knee linkage) and a simulator that runs
the original gait code (`mujoco/orig_code/gait_logic/quadruped.py`, unmodified) on it.

## Setup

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
