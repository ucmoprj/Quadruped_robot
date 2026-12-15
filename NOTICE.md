# Notice: robot design credit and license

## The robot design is not ours

The robot in this repository is **"Quadruped Robot v0.6 - w/ code" by TomKnox**.
TomKnox designed the robot: its 3D-printed parts, the assembly, the bill of materials and the original
control code.

- MakerWorld: https://makerworld.com/en/models/1940077-quadruped-robot-v0-6-w-code
- Printables (listed there as "Quadruped I"): https://www.printables.com/model/1443108-quadruped-i
- Support the designer: https://ko-fi.com/tomknox

The designer's listing says the design is based on an earlier open-source project, "Diy quadruped robot"
on GrabCAD.

## License of the design: Creative Commons Attribution-NonCommercial (CC BY-NC)

The MakerWorld listing shares the design under **Creative Commons Attribution-NonCommercial**.
Check the listing for the exact license version and terms. Under this license:

- **Attribution**: credit TomKnox, link to the original listing, name the license, and say what was changed.
- **NonCommercial**: the design files and anything made from them may **not be used for commercial purposes**.

This applies to everything in this repository that comes from, or is made from, the design.

## What in this repository comes from the design

| Path | What it is |
| --- | --- |
| `Quadruped+Robot+v0.6+-+w_+code/`, `Quadruped+Robot+v0.6+-+w_+code.zip` | the original STL parts, as downloaded |
| `0002-1000 Quadruped v0.6 Assembly Guide.pdf`, `0002-1000_Quadruped_BOM_v0.6.pdf` | the original assembly guide and bill of materials |
| `quadruped-robot-main.zip`, `mujoco/orig_code/` | the original robot code, as downloaded. No license file came with it |
| `mujoco/meshes/` | **changed**: the original STL parts, moved, rotated, mirrored and scaled to metres for MuJoCo |
| `mujoco/robot.xml`, `mujoco/leg.xml` | **made from the design**: MuJoCo models whose part shapes and leg linkage come from the STL parts |

## What this repository adds

Made for this repository, not by the designer:

- the MuJoCo models and the scripts that build them from the STL parts (`mujoco/build_leg.py`, `mujoco/build_robot.py`)
- the simulation runner (`mujoco/sim_walk.py`) and tests (`mujoco/test_leg.py`, `mujoco/test_robot.py`)
- the IMU setup, the reinforcement-learning environment and training (`train/`), and the trained models (`train/models/`)

The models and the trained policies are built on the design, so they are shared under the same
non-commercial terms.
