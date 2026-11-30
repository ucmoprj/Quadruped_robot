"""GPU-parallel RL environment for the Quadruped v0.6 (MuJoCo Warp + rsl_rl).

Stages 1-2 of the training plan: stand, and walk forward on flat ground.
The same class serves both; the task yaml switches the parts on:

    stand.yaml      no gait clock, no velocity command        -> 26 inputs
    walk_flat.yaml  gait clock + forward speed command         -> 29 inputs

Observation (only what the real robot has: one BNO085 IMU, no joint feedback):
    gyro 3 (rad/s)  +  accel 3 (m/s², level and still = 0, 0, +9.81)   with noise, bias, latency
    raw action history: last 2 network outputs x 10 servos = 20
    [walk] gait clock sin/cos 2   (not a sensor: the robot runs the same clock)
    [walk] forward speed command x VX_CMD_OBS_SCALE 1

Action (10 values, order = actuators in robot.xml):
    servo target = stand pose + action_scale x clip(action, ±action_clip),
    then rate limited (max_command_rate, like a real servo) and clamped to the joint range.
    The stand pose is the original code's calibrate() "middle position" (shoulders 0.175 rad, rest 0).

Rewards are only computed in simulation. They may use things the robot cannot sense
(true height, velocity, foot contact) because they never enter the observation.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
import yaml
from rsl_rl.env import VecEnv
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = ROOT / "mujoco" / "robot.xml"

LEGS = ["FR", "FL", "RR", "RL"]           # foot order everywhere below
STAND_CTRL = {"FR_shoulder": 0.175, "FL_shoulder": 0.175, "RR_shoulder": 0.175, "RL_shoulder": 0.175}
CONTROL_DECIMATION = 10                   # 2 ms physics x 10 = 20 ms = 50 Hz control
N_HISTORY = 2                             # past actions in the observation
FOOT_RADIUS = 0.012                       # m, foot sphere in robot.xml
CONTACT_MARGIN = 0.004                    # m, foot counts as on the ground below radius + margin
VX_CMD_OBS_SCALE = 10.0                   # 0.1 m/s -> 1.0 in the observation

DEFAULTS = {
    "episode_length_s": 10.0,
    "target_height": 0.184,               # m, base height in the stand pose (settled in sim)
    "height_scale": 0.02,
    "fall_height": 0.10,                  # m, base below this = fallen (torso box bottom ~ base - 65 mm)
    "fall_upright": 0.6,
    "action_scale": {"hip": 0.15, "shoulder": 0.3, "elbow": 0.3},   # rad per unit action
    "action_clip": 3.0,
    "max_command_rate": 6.0,              # rad/s, ~35 kg hobby servo at 6-7 V is 0.13-0.17 s / 60 deg
    "init_noise": {"tilt": 0.05, "lin_vel": 0.1, "ang_vel": 0.3},   # rad, m/s, rad/s at reset
    "imu_noise": {"gyro_std": 0.005, "accel_std": 0.05, "gyro_bias": 0.01, "accel_bias": 0.1,
                  "max_latency_steps": 1},
    "velocity_command": None,             # {range: [lo, hi] m/s, resample_s: s, play: m/s}
    "velocity_scale": 0.05,               # m/s error where velocity_track drops to 1/e
    "gait_clock": None,                   # {frequency_hz: f or [lo, hi], duty: 0.6, offsets: {FR: .., ...}}
    "target_clearance": 0.03,             # m, swing foot height at mid-swing
    "swing_height_tolerance": 0.01,       # m
    "reward_weights": {},
}


def load_task_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f)
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    unknown = set(cfg["reward_weights"]) - set(REWARDS)
    if unknown:
        raise ValueError(f"{path}: unknown reward terms {sorted(unknown)}; known: {sorted(REWARDS)}")
    needs_clock = {"gait_phase_contact", "gait_phase_swing_height"} & set(cfg["reward_weights"])
    if needs_clock and cfg["gait_clock"] is None:
        raise ValueError(f"{path}: {sorted(needs_clock)} need a gait_clock block")
    return cfg


def obs_dim(cfg: dict, n_act: int = 10) -> int:
    return 6 + N_HISTORY * n_act + (2 if cfg["gait_clock"] else 0) + (1 if cfg["velocity_command"] else 0)


def stand_state(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Settle the robot in the stand pose on the CPU: returns (qpos, ctrl). Base x, y = 0."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
    ctrl = np.zeros(model.nu)
    for name, q in STAND_CTRL.items():
        ctrl[model.actuator(name).id] = q
    data.ctrl[:] = ctrl
    for _ in range(int(1.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    qpos = data.qpos.copy()
    qpos[0:2] = 0.0
    return qpos, ctrl


# ----------------------------------------------------------------------------- rewards
# Each term takes the env and returns a (num_envs,) tensor. Weights come from the task yaml.

def _upright(e): return e.s_up_z
def _height(e): return torch.exp(-((e.s_height - e.cfg["target_height"]) / e.cfg["height_scale"]) ** 2)
def _alive(e): return torch.ones_like(e.s_height)
def _velocity_track(e): return torch.exp(-((e.s_vx - e.vx_cmd) / e.cfg["velocity_scale"]) ** 2)
def _lateral_penalty(e): return -e.s_vy ** 2
def _yaw_penalty(e): return -e.s_gyro[:, 2] ** 2
def _ang_vel_penalty(e): return -(e.s_gyro[:, :2] ** 2).sum(-1)              # roll and pitch rate
def _orientation_penalty(e): return -(1.0 - e.s_up_z ** 2)                    # sin²(tilt)
def _action_rate_penalty(e): return -((e.s_target - e.s_prev_target) ** 2).sum(-1)
def _raw_action_rate_penalty(e): return -((e.s_raw - e.s_prev_raw) ** 2).sum(-1)
def _torque_penalty(e): return -((e._force / e._force_limit) ** 2).sum(-1)
def _joint_vel_penalty(e): return -(e._qvel[:, e._act_dof] ** 2).sum(-1)
def _feet_air_time(e): return e.s_landing_air_time.sum(-1)


def _gait_phase_contact(e):
    stance = (e.s_foot_phase < e._duty).float()
    return (stance * e.s_contact + (1 - stance) * (1 - e.s_contact)).mean(-1)


def _gait_phase_swing_height(e):
    swing = (e.s_foot_phase >= e._duty).float()
    progress = ((e.s_foot_phase - e._duty) / (1 - e._duty)).clamp(0, 1)
    desired = FOOT_RADIUS + e.cfg["target_clearance"] * torch.sin(math.pi * progress)
    track = torch.exp(-((e.s_foot_z - desired) / e.cfg["swing_height_tolerance"]) ** 2)
    return (track * swing).sum(-1) / swing.sum(-1).clamp(min=1)


REWARDS = {
    "upright": _upright, "height": _height, "alive": _alive,
    "velocity_track": _velocity_track, "lateral_penalty": _lateral_penalty, "yaw_penalty": _yaw_penalty,
    "ang_vel_penalty": _ang_vel_penalty, "orientation_penalty": _orientation_penalty,
    "action_rate_penalty": _action_rate_penalty, "raw_action_rate_penalty": _raw_action_rate_penalty,
    "torque_penalty": _torque_penalty, "joint_vel_penalty": _joint_vel_penalty,
    "feet_air_time": _feet_air_time,
    "gait_phase_contact": _gait_phase_contact, "gait_phase_swing_height": _gait_phase_swing_height,
}


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


# ----------------------------------------------------------------------------- environment
class QuadVecEnv(VecEnv):
    def __init__(self, cfg: dict, num_envs: int = 4096, device: str = "cuda:0", seed: int = 0,
                 xml_path: Path = ROBOT_XML):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        m = self.model
        self.num_actions = m.nu
        self.num_obs = obs_dim(cfg, m.nu)
        self.control_dt = m.opt.timestep * CONTROL_DECIMATION
        self.max_episode_length = max(1, int(cfg["episode_length_s"] / self.control_dt))

        qpos0, ctrl0 = stand_state(m)
        data0 = mujoco.MjData(m)
        data0.qpos[:] = qpos0
        data0.ctrl[:] = ctrl0
        mujoco.mj_forward(m, data0)
        self.mjw_model = mjw.put_model(m)
        self.mjw_data = mjw.put_data(m, data0, nworld=num_envs)

        f32 = dict(device=device, dtype=torch.float32)
        self._qpos = wp.to_torch(self.mjw_data.qpos)
        self._qvel = wp.to_torch(self.mjw_data.qvel)
        self._ctrl = wp.to_torch(self.mjw_data.ctrl)
        self._sensor = wp.to_torch(self.mjw_data.sensordata)
        self._force = wp.to_torch(self.mjw_data.actuator_force)
        self._site_xpos = wp.to_torch(self.mjw_data.site_xpos)

        def sl(name):
            s = m.sensor(name)
            return slice(int(s.adr[0]), int(s.adr[0] + s.dim[0]))
        self._gyro_sl, self._accel_sl = sl("imu_gyro"), sl("imu_accel")
        self._foot_site = [m.site(f"{leg}_foot").id for leg in LEGS]
        self._torso_geom = m.geom("torso").id

        self._qpos0 = torch.as_tensor(qpos0, **f32)
        self._stand = torch.as_tensor(ctrl0, **f32)
        self._lo = torch.as_tensor(m.actuator_ctrlrange[:, 0], **f32)
        self._hi = torch.as_tensor(m.actuator_ctrlrange[:, 1], **f32)
        fl = m.actuator_forcerange[:, 1]
        self._force_limit = torch.as_tensor(np.where(fl > 0, fl, 1.0), **f32)
        self._act_dof = torch.as_tensor([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)], device=device)
        sc = cfg["action_scale"]
        self._scale = torch.as_tensor(
            [sc["hip"] if n.endswith("hip") else sc["shoulder"] if n.endswith("shoulder") else sc["elbow"]
             for n in (m.actuator(i).name for i in range(m.nu))], **f32)
        rate = cfg["max_command_rate"]
        self._max_step = None if rate is None else rate * self.control_dt

        n, na = num_envs, m.nu
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=device)
        self._hist = torch.zeros(n, N_HISTORY, na, **f32)
        self._prev_raw = torch.zeros(n, na, **f32)
        self._prev_target = self._stand.repeat(n, 1)
        self._air_time = torch.zeros(n, 4, **f32)
        self._prev_contact = torch.ones(n, 4, dtype=torch.bool, device=device)
        self._imu_bias = torch.zeros(n, 6, **f32)
        self._imu_latency = torch.zeros(n, dtype=torch.long, device=device)
        self._imu_prev = torch.zeros(n, 6, **f32)
        self.vx_cmd = torch.zeros(n, **f32)
        self._cmd_timer = torch.zeros(n, **f32)
        self._phase = torch.zeros(n, **f32)
        gc = cfg["gait_clock"]
        self._duty = gc["duty"] if gc else 0.5
        self._offsets = torch.as_tensor([gc["offsets"][leg] for leg in LEGS] if gc else [0.0] * 4, **f32)
        self.play_command = None  # set by play.py: fixed command, no resampling

        self._gen = torch.Generator(device=device)
        self._gen.manual_seed(seed)
        self._reset_idx(torch.arange(n, device=device))
        mjw.forward(self.mjw_model, self.mjw_data)
        self._update_state(torch.zeros(n, na, **f32), self._stand.repeat(n, 1))

    # ---- helpers ---------------------------------------------------------------
    def _rand(self, *shape, lo=-1.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(*shape, generator=self._gen, device=self.device)

    def _sample_command(self, ids):
        vc = self.cfg["velocity_command"]
        if vc is None:
            return
        if self.play_command is not None:
            self.vx_cmd[ids] = self.play_command
        else:
            lo, hi = vc["range"]
            self.vx_cmd[ids] = self._rand(len(ids), lo=lo, hi=hi)
        self._cmd_timer[ids] = 0.0

    def clock_frequency(self) -> torch.Tensor:
        f = self.cfg["gait_clock"]["frequency_hz"]
        if not isinstance(f, (list, tuple)):
            return torch.full_like(self.vx_cmd, float(f))
        lo, hi = self.cfg["velocity_command"]["range"]
        t = ((self.vx_cmd - lo) / (hi - lo)).clamp(0, 1)
        return f[0] + t * (f[1] - f[0])

    def _reset_idx(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        k = ids.numel()
        ni = self.cfg["init_noise"]
        qpos = self._qpos0.repeat(k, 1)
        yaw = self._rand(k, lo=-math.pi, hi=math.pi)
        roll, pitch = self._rand(k) * ni["tilt"], self._rand(k) * ni["tilt"]
        qz = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], -1)
        qy = torch.stack([torch.cos(pitch / 2), 0 * yaw, torch.sin(pitch / 2), 0 * yaw], -1)
        qx = torch.stack([torch.cos(roll / 2), torch.sin(roll / 2), 0 * yaw, 0 * yaw], -1)
        qpos[:, 3:7] = _quat_mul(qz, _quat_mul(qy, qx))
        qpos[:, 2] += 0.01  # drop from 1 cm so tilted starts do not put a foot into the floor
        self._qpos[ids] = qpos
        qvel = torch.zeros(k, self._qvel.shape[1], device=self.device)
        qvel[:, 0:3] = self._rand(k, 3) * ni["lin_vel"]
        qvel[:, 3:6] = self._rand(k, 3) * ni["ang_vel"]
        self._qvel[ids] = qvel
        self._ctrl[ids] = self._stand
        self._prev_target[ids] = self._stand
        self._hist[ids] = 0.0
        self._prev_raw[ids] = 0.0
        self._air_time[ids] = 0.0
        self._prev_contact[ids] = True
        imu = self.cfg["imu_noise"]
        bias_max = torch.tensor([imu["gyro_bias"]] * 3 + [imu["accel_bias"]] * 3, device=self.device)
        self._imu_bias[ids] = self._rand(k, 6) * bias_max
        self._imu_latency[ids] = torch.randint(0, imu["max_latency_steps"] + 1, (k,), generator=self._gen,
                                               device=self.device)
        self._imu_prev[ids] = float("nan")  # filled from the first reading
        self._phase[ids] = self._rand(k, lo=0.0, hi=1.0)
        self._sample_command(ids)
        self.episode_length_buf[ids] = 0

    def _update_state(self, raw, target):
        """Collect everything the rewards and the termination need (s_* attributes)."""
        q = self._qpos[:, 3:7]
        w, x, y, z = q.unbind(-1)
        self.s_up_z = 1 - 2 * (x * x + y * y)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        vx, vy = self._qvel[:, 0], self._qvel[:, 1]
        self.s_vx = torch.cos(yaw) * vx + torch.sin(yaw) * vy        # body-heading frame
        self.s_vy = -torch.sin(yaw) * vx + torch.cos(yaw) * vy
        self.s_height = self._qpos[:, 2]
        self.s_gyro = self._sensor[:, self._gyro_sl]
        self.s_raw, self.s_prev_raw = raw, self._prev_raw
        self.s_target, self.s_prev_target = target, self._prev_target
        foot_z = self._site_xpos[:, self._foot_site, 2]
        self.s_foot_z = foot_z
        contact = foot_z < FOOT_RADIUS + CONTACT_MARGIN
        landed = contact & ~self._prev_contact
        self.s_landing_air_time = self._air_time * landed
        self._air_time = (self._air_time + self.control_dt) * (~contact)
        self._prev_contact = contact
        self.s_contact = contact.float()
        self.s_foot_phase = (self._phase.unsqueeze(-1) + self._offsets) % 1.0

    def _get_obs(self) -> TensorDict:
        imu = self.cfg["imu_noise"]
        clean = torch.cat([self._sensor[:, self._gyro_sl], self._sensor[:, self._accel_sl]], -1)
        std = torch.tensor([imu["gyro_std"]] * 3 + [imu["accel_std"]] * 3, device=self.device)
        reading = clean + self._imu_bias + torch.randn(clean.shape, generator=self._gen, device=self.device) * std
        prev = torch.where(torch.isnan(self._imu_prev), reading, self._imu_prev)
        seen = torch.where((self._imu_latency > 0).unsqueeze(-1), prev, reading)
        self._imu_prev = reading
        parts = [seen, self._hist.reshape(self.num_envs, -1)]
        if self.cfg["gait_clock"]:
            a = 2 * math.pi * self._phase
            parts += [torch.sin(a).unsqueeze(-1), torch.cos(a).unsqueeze(-1)]
        if self.cfg["velocity_command"]:
            parts.append((self.vx_cmd * VX_CMD_OBS_SCALE).unsqueeze(-1))
        return TensorDict({"policy": torch.cat(parts, -1)}, batch_size=[self.num_envs])

    # ---- rsl_rl VecEnv interface ---------------------------------------------------
    def get_observations(self) -> TensorDict:
        return self._get_obs()

    def step(self, actions: torch.Tensor):
        clip = self.cfg["action_clip"]
        raw = actions.clamp(-clip, clip)
        target = self._stand + self._scale * raw
        if self._max_step is not None:
            target = self._prev_target + (target - self._prev_target).clamp(-self._max_step, self._max_step)
        target = torch.maximum(torch.minimum(target, self._hi), self._lo)
        self._ctrl.copy_(target)
        for _ in range(CONTROL_DECIMATION):
            mjw.step(self.mjw_model, self.mjw_data)

        if self.cfg["gait_clock"]:
            self._phase = (self._phase + self.clock_frequency() * self.control_dt) % 1.0
        self._update_state(raw, target)

        total = torch.zeros(self.num_envs, device=self.device)
        log = {}
        for name, w in self.cfg["reward_weights"].items():
            v = REWARDS[name](self)
            total = total + w * v
            log[f"Reward/{name}"] = v

        self._hist = torch.roll(self._hist, 1, dims=1)
        self._hist[:, 0] = raw
        self._prev_raw = raw
        self._prev_target = target
        self.episode_length_buf += 1

        fallen = (self.s_height < self.cfg["fall_height"]) | (self.s_up_z < self.cfg["fall_upright"])
        timed_out = self.episode_length_buf >= self.max_episode_length
        dones = fallen | timed_out

        log["State/height"] = self.s_height
        log["State/upright"] = self.s_up_z
        log["State/vx"] = self.s_vx
        log["State/vx_error"] = (self.s_vx - self.vx_cmd).abs()
        log["State/feet_in_contact"] = self.s_contact.sum(-1)
        log["State/fall_rate"] = fallen.float()

        if self.cfg["velocity_command"] and self.play_command is None:
            self._cmd_timer += self.control_dt
            resample = (self._cmd_timer >= self.cfg["velocity_command"]["resample_s"]).nonzero().squeeze(-1)
            self._sample_command(resample)

        reset_ids = dones.nonzero().squeeze(-1)
        if reset_ids.numel() > 0:
            self._reset_idx(reset_ids)
            mjw.forward(self.mjw_model, self.mjw_data)
            # foot state of reset envs: start from "all feet down"
            self._prev_contact[reset_ids] = True
        obs = self._get_obs()
        return obs, total, dones, {"time_outs": timed_out, "log": log}
