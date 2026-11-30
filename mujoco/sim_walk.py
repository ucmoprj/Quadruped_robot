"""
Stage 3: run the ORIGINAL gait code (orig_code/gait_logic/quadruped.py, unmodified)
on the MuJoCo model.

How: `adafruit_servokit` and `bezier` are replaced by small stand-ins before the
original module is imported.  Every `kit.servo[ch].angle = deg` the original code
writes is converted to a MuJoCo joint target with the inverse of the offsets used in
Quadruped.inverse_positioning(), so the sim sees the ideal IK angles.

Usage
  python sim_walk.py                      # viewer, arrow keys = momentum (like w/s/a/d)
  python sim_walk.py --headless --vx 2    # scripted walk, prints distance travelled
Options: --dt seconds per gait index (40 indices = 1 step cycle), --duration, --vx, --vz
"""
import argparse
import math
import os
import sys
import time
import types

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "orig_code"))

# rest-pose segment directions used when building robot.xml (joint angle 0)
FEMUR_DEG, TIBIA_DEG = -120.0, -60.0

# ---------------------------------------------------------------- stand-ins
class _Bezier:
    """minimal replacement for bezier.Curve(nodes, degree).evaluate_multi(s)"""

    def __init__(self, nodes, degree):
        self.n = np.asarray(nodes, float)
        self.d = degree

    def evaluate_multi(self, s):
        s = np.asarray(s, float)
        b = np.stack([math.comb(self.d, i) * s ** i * (1 - s) ** (self.d - i) for i in range(self.d + 1)])
        return self.n @ b


# servo channel -> (actuator, kind, side)   [Motor enum in quadruped.py]
CHANNELS = {
    0: ("FR_shoulder", "shoulder", "R"), 1: ("FR_elbow", "elbow", "R"), 2: ("FR_hip", "hip", "R"),
    3: ("FL_shoulder", "shoulder", "L"), 4: ("FL_elbow", "elbow", "L"), 5: ("FL_hip", "hip", "L"),
    6: ("RR_shoulder", "shoulder", "R"), 7: ("RR_elbow", "elbow", "R"),
    8: ("RL_shoulder", "shoulder", "L"), 9: ("RL_elbow", "elbow", "L"),
}


def servo_deg_to_joint(kind, side, deg):
    """Hardware servo angle (0..180) -> MuJoCo joint angle [rad].

    quadruped.py:  right: S = 180 - ts + 10,  E = 130 - te + 20,  H = 90 - tz
                   left : S = ts - 10,        E = 50 + te - 20,   H = 90 + tz
    with ts = -femur_angle, te = -tibia_angle (deg, x forward / y up), tz = hip roll
    (positive = foot outward).  Sim: femur = FEMUR_DEG - q_sh, tibia = TIBIA_DEG - q_el.
    """
    if kind == "shoulder":
        ts = 190.0 - deg if side == "R" else deg + 10.0
        return math.radians(FEMUR_DEG + ts)
    if kind == "elbow":
        te = 150.0 - deg if side == "R" else deg - 30.0
        return math.radians(TIBIA_DEG + te)
    tz = 90.0 - deg if side == "R" else deg - 90.0
    return math.radians(-tz if side == "R" else tz)   # +X roll moves the foot to +Y (left)


class _Servo:
    def __init__(self, kit, ch):
        self.kit, self.ch, self._a = kit, ch, None

    def set_pulse_width_range(self, lo, hi):
        pass

    @property
    def angle(self):
        return self._a

    @angle.setter
    def angle(self, deg):
        if deg is None:
            return
        if not 0 <= deg <= 180:          # real ServoKit raises ValueError here
            self.kit.out_of_range += 1
            deg = min(max(deg, 0.0), 180.0)
        self._a = deg
        if self.ch in CHANNELS and self.kit.sim is not None:
            name, kind, side = CHANNELS[self.ch]
            self.kit.sim.set_target(name, servo_deg_to_joint(kind, side, deg))


class ServoKit:
    sim = None  # set by SimRobot

    def __init__(self, channels=16):
        self.out_of_range = 0
        self.servo = [_Servo(self, i) for i in range(channels)]
        ServoKit.instance = self


sys.modules["adafruit_servokit"] = types.SimpleNamespace(ServoKit=ServoKit)
sys.modules["bezier"] = types.SimpleNamespace(Curve=_Bezier)

from gait_logic.quadruped import Quadruped  # noqa: E402  (original, unmodified)


# ---------------------------------------------------------------- simulator
class SimRobot:
    def __init__(self, dt_index, viewer=None, servo_speed=8.0):
        self.m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "robot.xml"))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("stand").id)
        mujoco.mj_forward(self.m, self.d)
        self.target = self.d.ctrl.copy()
        self.servo_speed = servo_speed  # rad/s
        self.act = {self.m.actuator(i).name: i for i in range(self.m.nu)}
        self.substeps = max(1, round(dt_index / self.m.opt.timestep))
        self.viewer = viewer
        self.clipped = 0
        self.gyro = self.d.sensor("imu_gyro").data     # rad/s, body frame (BNO085 at the "imu" site)
        self.accel = self.d.sensor("imu_accel").data   # m/s², gravity included: level & still = (0, 0, +9.81)
        self.quat = self.d.sensor("ground_truth_orientation").data  # w x y z, sim only (not a sensor reading)
        ServoKit.sim = self

    def set_target(self, name, q):
        i = self.act[name]
        lo, hi = self.m.actuator_ctrlrange[i]
        if not lo <= q <= hi:
            self.clipped += 1
        self.target[i] = np.clip(q, lo, hi)

    def step(self):
        """advance one gait index; the commanded angle moves at most SERVO_SPEED
        (hobby-servo speed, ~0.13 s / 60 deg) like a real servo would"""
        t0 = time.perf_counter()
        dmax = self.servo_speed * self.m.opt.timestep
        for _ in range(self.substeps):
            self.d.ctrl[:] += np.clip(self.target - self.d.ctrl, -dmax, dmax)
            mujoco.mj_step(self.m, self.d)
        if self.viewer is not None:
            self.viewer.sync()
            dt = self.substeps * self.m.opt.timestep - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--dt", type=float, default=0.005, help="sim seconds per gait index")
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--vx", type=float, default=2.0, help="target momentum[0] (stride, cm)")
    ap.add_argument("--vz", type=float, default=0.0, help="target momentum[1] (side step, cm)")
    args = ap.parse_args()

    keys = {"x": 0.0, "z": 0.0}

    def key_cb(code):  # GLFW codes: 265 up, 264 down, 263 left, 262 right
        step = 0.5
        if code == 265: keys["x"] = min(keys["x"] + step, 4)
        if code == 264: keys["x"] = max(keys["x"] - step, -4)
        if code == 263: keys["z"] = max(keys["z"] - step, -4)
        if code == 262: keys["z"] = min(keys["z"] + step, 4)
        print(f"momentum x={keys['x']:+.1f} z={keys['z']:+.1f}")

    viewer = None
    sim = SimRobot(args.dt)
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=key_cb)
        viewer.cam.trackbodyid = sim.m.body("base").id
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.distance, viewer.cam.elevation = 0.8, -20
        sim.viewer = viewer

    robot = Quadruped()
    robot.calibrate()
    for _ in range(int(1.0 / args.dt)):   # settle in calibrate pose
        sim.step()

    start = sim.d.qpos[:3].copy()
    log = []

    def controller(momentum):
        """called once per gait index by Quadruped.move()"""
        sim.step()
        t = sim.d.time
        if args.headless:
            ramp = min(1.0, t / 2.0)
            momentum[0], momentum[1] = args.vx * ramp, args.vz * ramp
        else:
            momentum[0], momentum[1] = keys["x"], keys["z"]
        log.append((t, *sim.d.qpos[:3], *sim.gyro, *sim.accel, *sim.quat))
        done = (args.headless and t > args.duration) or (viewer is not None and not viewer.is_running())
        if done:
            momentum[3] = 1
        return momentum

    robot.move(controller)

    p = sim.d.qpos[:3] - start
    q = sim.d.qpos[3:7]
    up_z = 1 - 2 * (q[1] ** 2 + q[2] ** 2)      # body z-axis . world z
    z = np.array([r[3] for r in log])
    print(f"sim time {sim.d.time:.1f}s | displacement x={p[0] * 100:+.1f} cm y={p[1] * 100:+.1f} cm | "
          f"body height {z.min() * 1000:.0f}-{z.max() * 1000:.0f} mm | upright={up_z:.3f} | "
          f"servo cmds out of 0-180: {ServoKit.instance.out_of_range} | clipped to joint range: {sim.clipped}")
    imu = np.array([r[4:10] for r in log])
    gyro, acc = imu[:, :3], imu[:, 3:]
    w, x, y, zq = np.array([r[10:14] for r in log]).T                       # ground_truth_orientation
    roll = np.degrees(np.arctan2(2 * (w * x + y * zq), 1 - 2 * (x * x + y * y)))  # left side up = +
    pitch = -np.degrees(np.arcsin(np.clip(2 * (w * y - zq * x), -1, 1)))         # nose up = +
    print(f"IMU (BNO085 site) | gyro rms x/y/z {np.sqrt((gyro ** 2).mean(0)).round(2)} rad/s | "
          f"accel peak {np.linalg.norm(acc, axis=1).max():.1f} m/s² | "
          f"roll {roll.min():+.1f}..{roll.max():+.1f} deg, pitch {pitch.min():+.1f}..{pitch.max():+.1f} deg")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
