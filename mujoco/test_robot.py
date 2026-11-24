"""Drop robot.xml on the floor, hold the stand pose, then do a squat + hip roll; save snapshots."""
import os
import numpy as np
import mujoco
import PIL.Image

HERE = os.path.dirname(os.path.abspath(__file__))
m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "robot.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
print(f"nq={m.nq} nu={m.nu} neq={m.neq} mass={m.body_subtreemass[1]:.3f} kg")

eq_rows = lambda: np.abs(d.efc_pos[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY])
act = {m.actuator(i).name: i for i in range(m.nu)}
r = mujoco.Renderer(m, 600, 800)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 0.75, 140, -20
out = os.path.join(HERE, "snapshots")
os.makedirs(out, exist_ok=True)


def run(sec, ctrl_fn, tag):
    worst = 0.0
    for _ in range(int(sec / m.opt.timestep)):
        ctrl_fn(d.time)
        mujoco.mj_step(m, d)
        e = eq_rows()
        worst = max(worst, e.max() if e.size else 0)
    z = d.qpos[2]
    rp = np.degrees(np.array([np.arctan2(2 * (d.qpos[3] * d.qpos[4] + d.qpos[5] * d.qpos[6]),
                                         1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)),
                              np.arcsin(2 * (d.qpos[3] * d.qpos[5] - d.qpos[6] * d.qpos[4]))]))
    print(f"[{tag:9s}] t={d.time:4.1f}s base z={z * 1000:6.1f} mm roll/pitch={rp.round(1)} deg "
          f"x={d.qpos[0] * 1000:+.1f} mm  max loop err={worst * 1000:.2f} mm  contacts={d.ncon}")
    cam.lookat[:] = d.qpos[:3] + [0, 0, -0.05]
    r.update_scene(d, cam)
    PIL.Image.fromarray(r.render()).save(os.path.join(out, f"robot_{tag}.png"))


def stand(t):
    d.ctrl[:] = 0


def squat(t):
    a = 0.35 * min(t - 3, 1)
    for leg in ("FR", "FL", "RR", "RL"):
        d.ctrl[act[leg + "_shoulder"]] = a        # femur back/up
        d.ctrl[act[leg + "_elbow"]] = -a          # keeps tibia angle -> knee bends 2a


def roll(t):
    squat(4)
    d.ctrl[act["FR_hip"]] = d.ctrl[act["FL_hip"]] = 0.25 * np.sin(2 * np.pi * 0.5 * (t - 6))


run(3.0, stand, "stand")
run(3.0, squat, "squat")
run(2.0, roll, "hip_roll")
