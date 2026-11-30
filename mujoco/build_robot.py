"""
Stage 2: full Quadruped v0.6 -> robot.xml

Re-uses the single-leg linkage geometry from build_leg.py (right leg) and mirrors it
for the left legs.  Front legs hang from a hip servo (roll axis along X); rear legs
are fixed to the body (10 servos total, like gait_logic/quadruped.py).

Body frame: X forward, Y left, Z up, origin = centre of the top cover's underside.
All body-layout numbers (mm) below are estimates from the assembly guide images.

Run:  python build_robot.py   -> robot.xml + meshes/
"""
import os
import numpy as np
import trimesh
import build_leg as L

HERE = L.HERE
MESH_DIR = L.MESH_DIR

# ----------------------------------------------------------------- layout (mm)
S_X_FRONT, S_X_REAR = 85.0, -85.0  # shoulder-servo axis X
S_Z = -12.0                         # shoulder-servo axis height below top cover
Y_HORN = 46.0                       # |Y| of the servo-horn plane (leg l = 0)
Y_HIP = 26.0                        # |Y| of the front hip-servo roll axis (code uses L = 2 cm)
SERVO_HALF = (20.0, 20.0, 10.0)     # 40 x 40(depth) x 20 mm servo body
SERVO_MASS = 0.066                  # kg, 35 kg.cm class servo
ELEC_MASS = 0.25                    # kg, Pi + LiPo + PCA9685 + buck + camera
LEGS = {  # name: (front?, side +1 left / -1 right)
    "FR": (True, -1), "FL": (True, +1), "RR": (False, -1), "RL": (False, +1)}


def mm(v):
    return " ".join(f"{x / 1000:.5f}" for x in v)


# ------------------------------------------------------------------- meshes
def export_leg_meshes():
    """R_* = right-leg parts in body-local frames, L_* = mirror image (y -> -y)."""
    lines = []
    for side, flip in (("R", 1.0), ("L", -1.0)):
        for body, lst in L.parts.items():
            o = L.BODY_ORIGIN[body]
            for tag, m in lst:
                mm_ = m.copy()
                mm_.apply_translation([-o[0], 0, -o[1]])
                mm_.apply_transform(np.diag([0.001, 0.001 * flip, 0.001, 1.0]))  # trimesh fixes winding
                fn = f"{side}_{tag}.stl"
                mm_.export(os.path.join(MESH_DIR, fn))
                lines.append(f'    <mesh name="{side}_{tag}" file="meshes/{fn}"/>')
    return lines


def body_mesh(name, stl, R, t):
    m = L.load(stl)
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float)
    T[:3, 3] = t
    m.apply_transform(T)
    m.apply_scale(0.001)
    m.export(os.path.join(MESH_DIR, name + ".stl"))
    return f'    <mesh name="{name}" file="meshes/{name}.stl"/>'


def export_body_meshes():
    P = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]          # STL z->X, x->Y, y->Z
    return [
        body_mesh("top_cover", "0002-0102 Top_Cover", P, [-148.5, -35.0, 0.0]),
        body_mesh("belly", "0002-0108 Belly", P, [-55.0, -35.0, -65.0]),
        # C-channel side covers: outer wall (STL x=32) faces outward
        body_mesh("side_cover_R", "0002-0101 Side_Cover", [[0, 0, -1], [-1, 0, 0], [0, 1, 0]], [55.0, -3.0, -61.0]),
        body_mesh("side_cover_L", "0002-0101 Side_Cover", [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [-55.0, 3.0, -61.0]),
    ]


# ---------------------------------------------------------------------- xml
def vis(side, body):
    return "".join(
        f'\n{"  " * 0}<geom class="visual" mesh="{side}_{tag}" material="{"tpu" if tag == "foot" else "pla"}"/>'
        for tag, _ in L.parts[body])


def servo_stack(side_sign):
    """two stacked servos behind the horn plane (in leg-root frame)"""
    y = side_sign * -(SERVO_HALF[1] + 4.0)   # inboard of horn plane
    S, E = L.S, L.E
    top = (S[0] + 10.0, y, S[1])
    low = (E[0] - 10.0, y, E[1])
    return "".join(
        f'\n<geom class="servo" pos="{mm(p)}" size="{mm(SERVO_HALF)}"/>' for p in (top, low))


def leg(name, side_sign):
    s = "L" if side_sign > 0 else "R"
    rel = lambda a, b: mm((a[0] - b[0], 0.0, a[1] - b[1]))
    S, K, T, B1, B2, E, C, F = (L.S, L.K, L.T_pin, L.B1, L.B2, L.E, L.C, L.FOOT_C)
    foot = mm((F[0] - K[0], side_sign * L.L_TIB_C, F[1] - K[1]))   # foot sits in the tibia mid-plane
    return f"""{servo_stack(side_sign)}
<body name="{name}_femur">
  <joint name="{name}_shoulder" class="servo"/>{vis(s, "femur")}
  <body name="{name}_tibia" pos="{rel(K, S)}">
    <joint name="{name}_knee" class="passive"/>{vis(s, "tibia")}
    <geom name="{name}_foot" class="foot" pos="{foot}"/>
    <site name="{name}_foot" pos="{foot}" size="0.004"/>
  </body>
</body>
<body name="{name}_bellcrank">
  <joint name="{name}_bellcrank" class="passive"/>{vis(s, "bellcrank")}
  <body name="{name}_link100" pos="{rel(B2, S)}">
    <joint name="{name}_link100" class="passive"/>{vis(s, "link100")}
  </body>
</body>
<body name="{name}_crank" pos="{rel(E, S)}">
  <joint name="{name}_elbow" class="servo"/>{vis(s, "crank")}
  <body name="{name}_link28" pos="{rel(C, E)}">
    <joint name="{name}_link28" class="passive"/>{vis(s, "link28")}
  </body>
</body>"""


def indent(txt, n):
    return "\n".join(("  " * n + ln) if ln.strip() else ln for ln in txt.strip("\n").split("\n"))


def build():
    assets = export_leg_meshes() + export_body_meshes()
    legs_xml, eq, act = [], [], []
    for name, (front, sgn) in LEGS.items():
        sx = S_X_FRONT if front else S_X_REAR
        root = f'<body name="{name}_leg" pos="{mm((0, sgn * (Y_HORN - Y_HIP), 0))}">' if front else \
               f'<body name="{name}_leg" pos="{mm((sx, sgn * Y_HORN, S_Z))}">'
        inner = indent(leg(name, sgn), 1)
        block = f"{root}\n{inner}\n</body>"
        if front:
            block = (f'<body name="{name}_hip" pos="{mm((sx, sgn * Y_HIP, S_Z))}">\n'
                     f'  <joint name="{name}_hip" class="hip"/>\n'
                     f'  <geom class="servo" pos="{mm((-34, 0, 0))}" size="{mm((20, 10, 20))}"/>\n'
                     f'{indent(block, 1)}\n</body>')
            act.append(f'    <position name="{name}_hip" joint="{name}_hip" class="hip"/>')
        legs_xml.append(indent(block, 3))
        z = lambda v: mm((v[0], 0, v[1]))
        eq.append(f'    <connect name="{name}_knee_loop" body1="{name}_link100" body2="{name}_tibia" '
                  f'anchor="{z(L.T_pin - L.B2)}"/>')
        eq.append(f'    <connect name="{name}_elbow_loop" body1="{name}_link28" body2="{name}_bellcrank" '
                  f'anchor="{z(L.B1 - L.C)}"/>')
        act.append(f'    <position name="{name}_shoulder" joint="{name}_shoulder" class="servo"/>')
        act.append(f'    <position name="{name}_elbow" joint="{name}_elbow" class="servo"/>')

    # stand height: foot sphere bottom touches the floor
    foot_z = S_Z + L.FOOT_C[1] - 12.0
    base_z = -foot_z / 1000 + 0.002

    defaults = f"""
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="1600" offheight="1200"/></visual>
  <default>
    <geom density="600"/>
    <equality solref="0.004 1"/>
    <default class="visual">
      <geom type="mesh" contype="0" conaffinity="0" group="2"/>
    </default>
    <default class="foot">
      <geom type="sphere" size="0.012" group="3" contype="2" conaffinity="1" rgba="0.1 0.1 0.1 0.4"
            friction="1.0 0.02 0.001" density="1100"/>
    </default>
    <default class="servo">
      <joint axis="0 1 0" range="-1.6 1.6" damping="0.05" armature="0.002"/>
      <geom type="box" contype="0" conaffinity="0" group="2" material="servo" mass="{SERVO_MASS}"/>
      <position kp="8" kv="0.3" forcerange="-3.4 3.4" ctrlrange="-1.6 1.6"/>
    </default>
    <default class="hip">
      <joint axis="1 0 0" range="-0.6 0.6" damping="0.05" armature="0.002"/>
      <position kp="8" kv="0.3" forcerange="-3.4 3.4" ctrlrange="-0.6 0.6"/>
    </default>
    <default class="passive">
      <joint axis="0 1 0" damping="0.002" armature="0.0002"/>
    </default>
  </default>
  <asset>
    <material name="pla" rgba="0.85 0.85 0.82 1"/>
    <material name="tpu" rgba="0.12 0.12 0.12 1"/>
    <material name="servo" rgba="0.12 0.15 0.55 1"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.3 0.35" rgb2="0.2 0.25 0.3" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.4 0.6 0.8" rgb2="0 0 0" width="512" height="512"/>
  </asset>
"""
    nq = 7 + 6 * len(LEGS) + sum(f for f, _ in LEGS.values())

    nl = "\n"
    xml = f"""<mujoco model="quadruped_v06">
  <!-- generated by build_robot.py - edit the script, not this file -->
{defaults}
  <asset>
{nl.join(assets)}
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="3 3 0.05" material="grid"/>
    <body name="base" pos="0 0 {base_z:.4f}">
      <freejoint name="root"/>
      <camera name="track" mode="trackcom" pos="0.15 -0.6 0.25" xyaxes="0.97 0.24 0 -0.1 0.4 0.91"/>
      <!-- BNO085 IMU (one board): flat on the inside floor of the belly, at the body center.
           belly top z = -61.0 mm + PCB 1.6 mm + chip half-height 0.55 mm -> chip center z = -59 mm.
           Axes = body frame: x HEAD, y LEFT, z UP (same as Robot_dog). -->
      <site name="imu" pos="0 0 -0.059" size="0.002" rgba="1 0.6 0 1"/>
      <geom name="IMU_board" type="box" size="0.0127 0.0089 0.0008" pos="0 0 -0.0602" mass="0"
            contype="0" conaffinity="0" group="2" rgba="0.12 0.55 0.39 1"/>
      <geom class="visual" mesh="top_cover" material="pla"/>
      <geom class="visual" mesh="belly" material="pla"/>
      <geom class="visual" mesh="side_cover_R" material="pla"/>
      <geom class="visual" mesh="side_cover_L" material="pla"/>
      <!-- electronics (Pi, LiPo, PCA9685, buck, camera) lumped mass -->
      <geom name="electronics" type="box" size="0.045 0.028 0.022" pos="0 0 -0.035" mass="{ELEC_MASS}"
            contype="0" conaffinity="0" group="2" rgba="0.1 0.5 0.2 1"/>
      <!-- rear leg servo stacks are body-fixed; collision hull of the torso -->
      <geom name="torso" type="box" size="0.12 0.045 0.035" pos="0 0 -0.03" density="0"
            contype="2" conaffinity="1" group="3" rgba="0.8 0.2 0.2 0.2"/>
{nl.join(legs_xml)}
    </body>
  </worldbody>

  <equality>
{nl.join(eq)}
  </equality>

  <actuator>
{nl.join(act)}
  </actuator>

  <sensor>
    <!-- same names and order as Robot_dog (sensordata: gyro 0-2, accel 3-5, quat 6-9) -->
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
    <framequat name="ground_truth_orientation" objtype="site" objname="imu"/>
  </sensor>

  <keyframe>
    <key name="stand" qpos="0 0 {base_z:.4f} 1 0 0 0 {' '.join(['0'] * (nq - 7))}" ctrl="{' '.join(['0'] * len(act))}"/>
  </keyframe>
</mujoco>
"""
    return xml


if __name__ == "__main__":
    xml = build()
    path = os.path.join(HERE, "robot.xml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    print("wrote", path)
