"""Load leg.xml, sweep both servos, report loop-closure error, save snapshots."""
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
model = mujoco.MjModel.from_xml_path(os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "leg.xml"))
data = mujoco.MjData(model)
print(f"nbody={model.nbody} njnt={model.njnt} nu={model.nu} neq={model.neq} total mass={model.body_subtreemass[0]:.3f} kg")

foot = model.site("FR_foot").id
knee = model.joint("FR_knee").qposadr[0]
sh = model.joint("FR_shoulder").qposadr[0]
el = model.joint("FR_elbow").qposadr[0]


def loop_err():
    mujoco.mj_forward(model, data)
    return np.abs(data.efc_pos[data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]).max() if data.nefc else 0.0


print("rest pose loop error [m]:", loop_err())
out = os.path.join(HERE, "snapshots")
os.makedirs(out, exist_ok=True)
try:
    r = mujoco.Renderer(model, 480, 640)
except Exception as e:  # no GL
    r = None
    print("renderer unavailable:", e)

cam = mujoco.MjvCamera()
cam.lookat[:] = [-0.02, 0, 0.22]
cam.distance, cam.azimuth, cam.elevation = 0.55, 90, -5   # look from the right side (-Y)
opt = mujoco.MjvOption()

poses = [(0.0, 0.0), (0.6, 0.0), (-0.6, 0.0), (0.0, 0.8), (0.0, -0.8), (0.6, 0.6), (-0.6, -0.6), (0.6, -0.6)]
for i, (a, b) in enumerate(poses):
    data.ctrl[:] = [a, b]
    worst = 0
    for _ in range(1500):
        mujoco.mj_step(model, data)
        worst = max(worst, loop_err())
    fp = data.site_xpos[foot]
    print(f"ctrl sh={a:+.2f} el={b:+.2f} -> q_sh={data.qpos[sh]:+.3f} q_el={data.qpos[el]:+.3f} "
          f"knee={data.qpos[knee]:+.3f} foot=({fp[0]:+.3f},{fp[2]:.3f}) max loop err={worst*1000:.2f} mm")
    if r:
        r.update_scene(data, cam, opt)
        import PIL.Image
        PIL.Image.fromarray(r.render()).save(os.path.join(out, f"leg_{i}.png"))
