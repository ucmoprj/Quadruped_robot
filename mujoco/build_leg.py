"""
Stage 1: build a single right-front leg (with the knee parallelogram linkage)
of the Tom Knox Quadruped v0.6 as a MuJoCo model.

Leg frame (origin = shoulder servo axis S):
    X forward, Y left, Z up.  Hinge axes are all along Y.
    "l" = lateral distance outward from the servo horn face (right leg: Y = -l).

Linkage (all pivots parallel):
    S  shoulder servo axis   -> drives FEMUR directly
    E  elbow servo axis      -> drives CRANK (MotorExtension)
    CRANK --Link28--> BELLCRANK arm1  (bellcrank = "Shoulder" part, free on axis S)
    BELLCRANK arm2 --Link100--> TIBIA lever pin T
    TIBIA pivots on femur at knee K
    S-K-T-B2 is a parallelogram (100 mm / ~27 mm), so the elbow servo sets the
    absolute tibia angle, exactly like gait_logic/quadruped.py assumes.

Run:  python build_leg.py   -> writes leg.xml + meshes/*.stl next to this file
"""
import os
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
STL_DIR = os.path.join(HERE, "..", "Quadruped+Robot+v0.6+-+w_+code")
MESH_DIR = os.path.join(HERE, "meshes")
os.makedirs(MESH_DIR, exist_ok=True)

# plane axis of each STL -> in-plane (u, v) axes so that (u, v, n) is right-handed
PLANE = {0: (1, 2), 1: (2, 0), 2: (0, 1)}


def load(name):
    return trimesh.load(os.path.join(STL_DIR, name + ".STL"))


def uv(p3, axis):
    a, b = PLANE[axis]
    return np.array([p3[a], p3[b]], float)


def fit_part(mesh, axis, src2d, dst2d, l_min, reflect=False):
    """Rigidly place a planar part.

    src2d: two in-plane points (u, v) on the STL (mm)
    dst2d: where they must land in the leg plane (X, Z) (mm)
    l_min: lateral position (outward, mm) of the part's inboard face
    reflect: False -> STL +n faces outward, True -> STL +n faces inboard
    Returns a 4x4 transform STL(mm) -> leg frame(mm).
    """
    s0, s1 = map(np.asarray, src2d)
    d0, d1 = map(np.asarray, dst2d)
    vs, vd = s1 - s0, d1 - d0
    a = np.arctan2(vd[1], vd[0])
    if reflect:
        b = np.arctan2(-vs[1], vs[0])
        F = np.diag([1.0, -1.0])
    else:
        b = np.arctan2(vs[1], vs[0])
        F = np.eye(2)
    th = a - b
    R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ F
    # 3D: rows give X, Y, Z of the leg frame as functions of STL (u, v, n)
    ua, va = PLANE[axis]
    E = np.zeros((3, 3))           # STL xyz -> (u, v, n)
    E[0, ua] = 1
    E[1, va] = 1
    E[2, axis] = 1
    ny = 1.0 if reflect else -1.0  # Y = -n (n outward) or Y = +n (n inboard)
    M = np.array([[R2[0, 0], R2[0, 1], 0], [0, 0, ny], [R2[1, 0], R2[1, 1], 0]])
    R = M @ E
    assert abs(np.linalg.det(R) - 1) < 1e-9
    t2 = d0 - R2 @ s0
    T = np.eye(4)
    T[:3, :3] = R
    T[0, 3], T[2, 3] = t2
    # lateral: right leg Y = -l, so inboard face (l_min) is max Y
    y = (mesh.vertices @ R.T)[:, 1]
    T[1, 3] = -l_min - y.max()
    return T


def apply(T, p2_stl, axis, mesh_pt=None):
    """map an in-plane STL point (u,v) on the mid-plane to leg (X, Z)"""
    p3 = np.zeros(3)
    a, b = PLANE[axis]
    p3[a], p3[b] = p2_stl
    q = T[:3, :3] @ p3 + T[:3, 3]
    return np.array([q[0], q[2]])


def rot(v, deg):
    r = np.radians(deg)
    return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]) @ v


def unit(v):
    return v / np.linalg.norm(v)


# --------------------------------------------------------------------------
# Part features measured from the STL files (mm)
# --------------------------------------------------------------------------
FEMUR = dict(name="0002-0201 Femur", axis=0, hip=(108.0, 12.5), knee=(8.0, 12.5))
TIB_IN = dict(name="0002-0206 InnerRight_Tibia", axis=0, knee=(27.8, 27.2), pin=(4.5, 12.7))
TIB_OUT = dict(name="0002-0207 OuterRight_Tibia", axis=0, knee=(27.8, 70.4), pin=(4.5, 84.9))
SHOULDER = dict(name="0002-0208 Right_Shoulder", axis=2, c=(28.0, 15.4), arm1=(4.0, 15.5), arm2=(28.0, 42.5))
LINK100 = dict(name="0002-0203 Link 100mm", axis=1, a=(5.0, 5.0), b=(5.0, 105.0))   # (z, x)
LINK28 = dict(name="0002-0204 Link 28mm", axis=1, a=(5.0, 5.0), b=(5.0, 33.3))
MOTOREXT = dict(name="0002-0205 MotorExtension", axis=2, hole=(27.4, 8.0), root=(2.0, 8.0))
FOOT = dict(name="0002-0202 Foot", axis=0, flat=(17.0, 74.2), tip=(1.0, 74.2))     # (y, z)

# --------------------------------------------------------------------------
# Rest pose (standing) and linkage geometry, leg frame (X, Z) in mm
# --------------------------------------------------------------------------
FEMUR_DEG = -120.0   # femur direction: down & back (knee behind hip)
TIBIA_DEG = -60.0    # tibia direction knee->foot: down & forward

S = np.zeros(2)
K = S + 100.0 * np.array([np.cos(np.radians(FEMUR_DEG)), np.sin(np.radians(FEMUR_DEG))])

# lateral layering (outward, mm) -- see README notes
# tibia pair is centred under the femur (L_TIB_C); links run in the 8 mm fork between the halves
L_SHOULDER, L_LINKS, L_FEMUR, L_TIB_C, L_CRANK = 0.0, 14.0, 6.5, 16.5, 0.0

parts = {}  # body -> list of (mesh_name, trimesh in leg frame mm)


def place(body, d, T, tag):
    m = load(d["name"])
    m.apply_transform(T)
    parts.setdefault(body, []).append((tag, m))


# femur
T_fem = fit_part(load(FEMUR["name"]), 0, [FEMUR["hip"], FEMUR["knee"]], [S, K], L_FEMUR)
place("femur", FEMUR, T_fem, "femur")

# tibia: inner half, knee -> K, far end along TIBIA_DEG
tin = load(TIB_IN["name"])
p = np.array([uv(v, 0) for v in tin.vertices])
dist = np.linalg.norm(p - TIB_IN["knee"], axis=1)
far = p[dist > dist.max() - 12].mean(axis=0)
tdir = np.array([np.cos(np.radians(TIBIA_DEG)), np.sin(np.radians(TIBIA_DEG))])
# chirality chosen so the lever is ~perpendicular to the femur when standing
# (otherwise the knee parallelogram goes singular after ~40 deg of travel).
# Flat faces (Inner x=114.8 / Outer x=13.5) face outward; the stepped faces meet at l = L_TIB_C
# and leave an ~8 mm fork at the top where Link100 sits.
T_tin = fit_part(tin, 0, [TIB_IN["knee"], far], [K, K + tdir * np.linalg.norm(far - TIB_IN["knee"])],
                 L_TIB_C - 12.5, reflect=True)
place("tibia", TIB_IN, T_tin, "tibia_in")
T_pin = apply(T_tin, TIB_IN["pin"], 0)                    # lever pin T
tib_end = apply(T_tin, far, 0)
T_tout = fit_part(load(TIB_OUT["name"]), 0, [TIB_OUT["knee"], TIB_OUT["pin"]], [K, T_pin],
                  L_TIB_C)
place("tibia", TIB_OUT, T_tout, "tibia_out")

# bellcrank (Shoulder part) on S, arm2 parallel to K->T
lever = T_pin - K
B2_dir = unit(lever)
c, a1, a2 = map(np.array, (SHOULDER["c"], SHOULDER["arm1"], SHOULDER["arm2"]))
T_sh = fit_part(load(SHOULDER["name"]), 2, [c, a2], [S, S + B2_dir * np.linalg.norm(a2 - c)], L_SHOULDER)
place("bellcrank", SHOULDER, T_sh, "shoulder")
B2 = S + lever                       # exact parallelogram point used by joints
B1 = apply(T_sh, a1, 2)              # arm1 hole

# Link100: B2 -> T
T_l100 = fit_part(load(LINK100["name"]), 1, [LINK100["a"], LINK100["b"]], [B2, T_pin], L_LINKS)
place("link100", LINK100, T_l100, "link100")

# elbow crank: E + (B1 - S)  (parallelogram E-C-B1-S).  E is put perpendicular to
# arm1 (max. distance from the singular configuration), on the lower side.
cands = [S + 28.3 * rot(unit(B1 - S), s) for s in (90, -90)]
E = min(cands, key=lambda q: q[1])
C = E + (B1 - S)
T_me = fit_part(load(MOTOREXT["name"]), 2, [MOTOREXT["hole"], MOTOREXT["root"]],
                [C, C + unit(E - C) * 25.4], L_CRANK)
place("crank", MOTOREXT, T_me, "motorext")

# Link28: C -> B1
T_l28 = fit_part(load(LINK28["name"]), 1, [LINK28["a"], LINK28["b"]], [C, B1], L_LINKS)
place("link28", LINK28, T_l28, "link28")

# foot: flat face sits 6 mm over the tibia end, round tip outward
foot_base = tib_end - tdir * 6.0
T_ft = fit_part(load(FOOT["name"]), 0, [FOOT["flat"], FOOT["tip"]],
                [foot_base, foot_base + tdir * 16.0], L_TIB_C - 10.0)
place("tibia", FOOT, T_ft, "foot")
FOOT_C = foot_base + tdir * 4.0     # collision sphere centre (r = 12 mm)

pivots = dict(S=S, K=K, T=T_pin, B1=B1, B2=B2, E=E, C=C, foot=FOOT_C)
BODY_ORIGIN = dict(femur=S, tibia=K, bellcrank=S, link100=B2, crank=E, link28=C)


def p3(v2, y=0.0):
    """leg-plane (X, Z) mm -> 'x y z' metres"""
    return f"{v2[0] / 1000:.5f} {y / 1000:.5f} {v2[1] / 1000:.5f}"


def export_meshes(prefix="FR"):
    """write each part in its body's local frame (metres) and return asset xml"""
    assets = []
    for body, lst in parts.items():
        o = BODY_ORIGIN[body]
        for tag, m in lst:
            mm = m.copy()
            mm.apply_translation([-o[0], 0, -o[1]])
            mm.apply_scale(0.001)
            fn = f"{prefix}_{tag}.stl"
            mm.export(os.path.join(MESH_DIR, fn))
            assets.append(f'    <mesh name="{prefix}_{tag}" file="meshes/{fn}"/>')
    return "\n".join(assets)


def vis(prefix, body, mat="pla"):
    return "\n".join(
        f'<geom class="visual" mesh="{prefix}_{tag}" material="{"tpu" if tag == "foot" else mat}"/>'
        for tag, _ in parts[body])


def leg_xml(prefix="FR"):
    """bodies of one leg, expressed relative to the shoulder axis S"""
    rel = lambda a, b: p3(a - b)
    return f"""
<body name="{prefix}_femur" pos="0 0 0">
  <joint name="{prefix}_shoulder" class="servo"/>
  {vis(prefix, "femur")}
  <body name="{prefix}_tibia" pos="{rel(K, S)}">
    <joint name="{prefix}_knee" class="passive"/>
    {vis(prefix, "tibia")}
    <geom name="{prefix}_foot" class="foot" pos="{rel(FOOT_C, K)}"/>
    <site name="{prefix}_foot" pos="{rel(FOOT_C, K)}" size="0.004"/>
  </body>
</body>
<body name="{prefix}_bellcrank" pos="0 0 0">
  <joint name="{prefix}_bellcrank" class="passive"/>
  {vis(prefix, "bellcrank")}
  <body name="{prefix}_link100" pos="{rel(B2, S)}">
    <joint name="{prefix}_link100" class="passive"/>
    {vis(prefix, "link100")}
  </body>
</body>
<body name="{prefix}_crank" pos="{rel(E, S)}">
  <joint name="{prefix}_elbow" class="servo"/>
  {vis(prefix, "crank")}
  <body name="{prefix}_link28" pos="{rel(C, E)}">
    <joint name="{prefix}_link28" class="passive"/>
    {vis(prefix, "link28")}
  </body>
</body>"""


def equality_xml(prefix="FR"):
    return (f'  <connect name="{prefix}_knee_loop" body1="{prefix}_link100" body2="{prefix}_tibia" anchor="{p3(T_pin - B2)}"/>\n'
            f'  <connect name="{prefix}_elbow_loop" body1="{prefix}_link28" body2="{prefix}_bellcrank" anchor="{p3(B1 - C)}"/>')


DEFAULTS = """
  <compiler angle="radian" meshdir="."/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="1600" offheight="1200"/></visual>
  <default>
    <geom density="600"/>
    <default class="visual">
      <geom type="mesh" contype="0" conaffinity="0" group="2"/>
    </default>
    <default class="foot">
      <geom type="sphere" size="0.012" group="3" rgba="0.1 0.1 0.1 0.4" friction="1.0 0.02 0.001"
            density="1100"/>
    </default>
    <default class="servo">
      <joint axis="0 1 0" range="-1.6 1.6" damping="0.05" armature="0.002"/>
      <position kp="8" kv="0.1" forcerange="-3.4 3.4" ctrlrange="-1.6 1.6"/>
    </default>
    <default class="passive">
      <joint axis="0 1 0" damping="0.002" armature="0.0002"/>
    </default>
    <equality solref="0.004 1"/>
  </default>
  <asset>
    <material name="pla" rgba="0.85 0.85 0.82 1"/>
    <material name="tpu" rgba="0.12 0.12 0.12 1"/>
    <material name="servo" rgba="0.1 0.1 0.12 1"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.3 0.35" rgb2="0.2 0.25 0.3" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
  </asset>
"""

if __name__ == "__main__":
    for k, v in pivots.items():
        print(f"{k:5s} X={v[0]:7.1f} Z={v[1]:7.1f}")
    print("|C-B1| =", np.linalg.norm(C - B1).round(2), " |B2-T| =", np.linalg.norm(B2 - T_pin).round(2))
    assets = export_meshes("FR")
    xml = f"""<mujoco model="quadruped_v06_single_leg">
{DEFAULTS}
  <asset>
{assets}
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="grid"/>
    <!-- test stand: leg hangs from a fixed mount, shoulder axis 0.30 m above the floor -->
    <body name="mount" pos="0 0 0.30">
      <geom type="box" size="0.03 0.02 0.03" pos="0.01 0.035 -0.01" material="servo" contype="0" conaffinity="0"/>
{leg_xml("FR")}
    </body>
  </worldbody>
  <equality>
{equality_xml("FR")}
  </equality>
  <actuator>
    <position name="FR_shoulder" joint="FR_shoulder" class="servo"/>
    <position name="FR_elbow" joint="FR_elbow" class="servo"/>
  </actuator>
</mujoco>
"""
    with open(os.path.join(HERE, "leg.xml"), "w", encoding="utf-8") as f:
        f.write(xml)
    print("wrote leg.xml")
