"""Author the `cheer` gesture clip for jumper.gesture_cheer.

The motion, as requested:
    lean back -> both claws raised overhead -> open/close x3
    -> sway left/right -> lower the arms -> stand.

Pipeline, following the repo's own dance/gesture material rules
(`tasks/jumper/common/dance/motion.py`):

1.  Design the base pose (pitch/roll/z) and the two front arms directly.
2.  Solve the four support legs (LM/RM/LR/RR) by numeric IK, feet planted at
    their HOME ground positions.
3.  Track the joint trajectory open loop with the model's own PD gains
    (stiffness 10.0, damping 0.5, plateau torque 1.7464 N*m) in MuJoCo at
    1 kHz; the reference the trainer scores against is what MuJoCo actually
    achieved (`REFERENCE = "measured"`), so the clip records the sim.
4.  Write the source-schema npz at the 50 Hz control rate.
5.  Report feasibility numbers (support-foot lift-off, achieved tilt, torque
    saturation) and render preview videos.

Writes: tasks/jumper/gesture_cheer/media/cheer.npz, preview videos in
tasks/jumper/gesture_cheer/media/preview/.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/Users/mio/projects/jumper")
XML = ROOT / "assets/jumper/jumper.xml"
OUT_MEDIA = ROOT / "tasks/jumper/gesture_cheer/media"
OUT_PREVIEW = OUT_MEDIA / "preview"

HOME = {
    "LF": [-0.5507, -1.0658, -0.4408, -1.374, 0.0],
    "RF": [0.5524, -1.066, 0.4414, 1.4173, 0.0],
    "LM": [0.0012, 0.5356, -1.8271],
    "RM": [-0.0012, -0.5376, 1.8313],
    "LR": [0.6313, 0.5534, -1.8648],
    "RR": [-0.6326, -0.5548, 1.8678],
}
LEGS = {"LF": 5, "RF": 5, "LM": 3, "RM": 3, "LR": 3, "RR": 3}
ORDER = ["LF", "RF", "LM", "RM", "LR", "RR"]
SUPPORT = ["LM", "RM", "LR", "RR"]
STAND_Z = 0.10647

KP, KD = 10.0, 0.5
TAU_MAX = 1.7464  # servo plateau torque, tasks/jumper/common/actuator.py

PHYS_HZ = 1000
CLIP_HZ = 50  # the control rate; the npz is written at this rate
SETTLE_S = 0.6

# ── choreography timeline (seconds) ──────────────────────────────────────────
# shift COM back -> lean back -> raise arms -> claw open/close x3
# -> sway left/right -> lower -> stand.
#
# Static balance drives the first phase: the front claws are two of the six
# standing contact points, and once both are overhead the support polygon's
# front edge is the middle feet (x ~ -0.007 m) while the COM sits at x ~ 0.
# The body therefore shifts back 30 mm and pitches nose-up BEFORE the arms
# leave the ground, putting the COM ~40 mm behind that edge (this is why the
# repo's salute keeps one paw planted; a two-armed cheer cannot).
T_SHIFT = (1.0, 1.9)     # base x 0 -> -0.030, pitch -> -0.15, shallow crouch
T_RAISE = (1.9, 2.9)     # arms to the overhead V
T_OPEN = (2.9, 4.7)      # claw open/close, 3 cycles of 0.6 s
T_SWAY = (4.7, 6.3)      # body roll, 2 cycles of 0.8 s
T_ARMS_DOWN = (6.3, 7.3)  # arms down first -- body still leaned back, so the
                          # COM stays behind the middle feet while the claws
                          # travel; a simultaneous return rocks the body
                          # forward onto the descending claws and briefly
                          # unloads the rear feet (measured at 20-40 mm)
T_UNLEAN = (7.3, 8.3)    # body level and forward again
T_END = 8.8

PITCH_LEAN = -0.15   # rad, nose up = back lean
X_SHIFT = -0.030     # m, COM behind the middle-feet line before the arms lift
Z_CROUCH = 0.008     # m
ROLL_SWAY = 0.08     # rad
CLAW_OPEN = 1.2      # rad of finger travel, three open/close cycles
ARM = {"J1": -3.0, "J2": -1.6, "J0": 0.10, "J3": 0.0}  # the overhead V, LF; RF mirrored

JOINT_LIMITS = {  # from the XML, per leg, in joint order
    "LF": [(-2.75, 0.7), (-4.75, 1.4), (-2.2, 1.65), (-2.1, 1.65), (-1.6, 0.1)],
    "RF": [(-0.7, 2.75), (-4.75, 1.4), (-1.65, 2.2), (-1.65, 2.1), (-0.1, 1.6)],
    "LM": [(-0.75, 1.0), (-2.4, 1.5), (-2.4, 1.8)],
    "RM": [(-1.0, 0.75), (-1.5, 2.4), (-1.8, 2.4)],
    "LR": [(-0.6, 2.75), (-2.4, 1.6), (-2.4, 1.8)],
    "RR": [(-2.75, 0.6), (-1.6, 2.4), (-1.8, 2.4)],
}

spec = mujoco.MjSpec.from_file(str(XML))
# The asset XML carries no floor (mjlab adds terrain when building an env);
# the authoring sim needs one to stand on.
spec.worldbody.add_geom(name="authoring_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                        size=[2.0, 2.0, 0.05], pos=[0, 0, 0],
                        rgba=[0.75, 0.75, 0.75, 1.0])
spec.worldbody.add_light(name="authoring_light", pos=[0.6, -0.8, 0.9],
                         dir=[-0.4, 0.5, -0.7], diffuse=[0.9, 0.9, 0.9],
                         ambient=[0.35, 0.35, 0.35], castshadow=False)
m = spec.compile()
d = mujoco.MjData(m)

JADR, JLIMIT = {}, {}
for leg, n in LEGS.items():
    for j in range(n):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_J{j}_joint")
        JADR[(leg, j)] = m.jnt_qposadr[jid]
        JLIMIT[(leg, j)] = tuple(m.jnt_range[jid])
SITE = {leg: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, leg) for leg in ORDER}


def set_state(base_pos, base_quat, joints):
    d.qpos[:3] = base_pos
    d.qpos[3:7] = base_quat  # w, x, y, z
    for leg in ORDER:
        for j in range(LEGS[leg]):
            d.qpos[JADR[(leg, j)]] = joints.get((leg, j), HOME[leg][j])


def fk_feet(base_pos, base_quat, joints):
    set_state(base_pos, base_quat, joints)
    mujoco.mj_forward(m, d)
    return {leg: d.site_xpos[SITE[leg]].copy() for leg in ORDER}


def rpy_quat(roll, pitch, yaw):
    q = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_quat()  # x, y, z, w
    return np.array([q[3], q[0], q[1], q[2]])


def quat_rpy(quat):
    r = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
    return r.as_euler("xyz")


def smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def solve_leg(leg, base_pos, base_quat, start, target_world, iters=40):
    """Numeric IK: 3 joints of one leg so its foot site reaches target_world."""
    q = {k: v for k, v in start.items()}
    for k in range(3):
        q.setdefault((leg, k), HOME[leg][k])
    for _ in range(iters):
        set_state(base_pos, base_quat, q)
        mujoco.mj_forward(m, d)
        # .copy() — d.site_xpos is a live view into the sim state; held across
        # the next mj_forward it would update in place and the finite
        # difference below would read exactly zero.
        p = d.site_xpos[SITE[leg]].copy()
        err = target_world - p
        if np.linalg.norm(err) < 1e-6:
            break
        # finite-difference Jacobian, damped least squares
        J = np.zeros((3, 3))
        eps = 1e-4
        for k in range(3):
            key = (leg, k)
            lo, hi = JLIMIT[key]
            # at a limit, perturb inward instead of clamping onto the same
            # value -- a zero step divides by zero and poisons the whole solve
            step = eps if lo + eps <= q[key] + eps <= hi - eps else -eps
            if not lo <= q[key] + step <= hi:
                continue  # pinned at both ends: leave this column at zero
            q2 = dict(q)
            q2[key] = q[key] + step
            set_state(base_pos, base_quat, q2)
            mujoco.mj_forward(m, d)
            J[:, k] = (d.site_xpos[SITE[leg]] - p) / step
        if not np.all(np.isfinite(J)):
            break
        dq = np.linalg.solve(J.T @ J + 1e-8 * np.eye(3), J.T @ err)
        if not np.all(np.isfinite(dq)):
            break
        for k in range(3):
            key = (leg, k)
            lo, hi = JLIMIT[key]
            q[key] = float(min(max(q[key] + dq[k], lo), hi))
    return q


def home_feet_world():
    quat = rpy_quat(0.0, 0.0, 0.0)
    return fk_feet(np.array([0.0, 0.0, STAND_Z]), quat, {})


def design_frame(t):
    """Joint targets + base pose intent at time t (clip frame)."""
    joints = {}
    pitch = 0.0
    roll = 0.0
    x = 0.0
    z = STAND_Z
    # shift back + lean (released only after the arms are down)
    u = smoothstep((t - T_SHIFT[0]) / (T_SHIFT[1] - T_SHIFT[0]))
    u_unlean = smoothstep((t - T_UNLEAN[0]) / (T_UNLEAN[1] - T_UNLEAN[0]))
    u_keep = u * (1.0 - u_unlean)
    pitch = PITCH_LEAN * u_keep
    x = X_SHIFT * u_keep
    z = STAND_Z - Z_CROUCH * u_keep
    # sway (level whenever outside the window)
    if T_SWAY[0] <= t <= T_SWAY[1]:
        ph = 2 * np.pi * (t - T_SWAY[0]) / 0.8
        roll = ROLL_SWAY * np.sin(ph)
    # front arms
    u_ra = smoothstep((t - T_RAISE[0]) / (T_RAISE[1] - T_RAISE[0]))
    u_dn = smoothstep((t - T_ARMS_DOWN[0]) / (T_ARMS_DOWN[1] - T_ARMS_DOWN[0]))
    mix = u_ra * (1.0 - u_dn)
    for sign, leg in ((+1.0, "LF"), (-1.0, "RF")):
        home = HOME[leg]
        j1 = home[1] + (ARM["J1"] - home[1]) * mix
        j2 = home[2] + (sign * ARM["J2"] - home[2]) * mix
        j0 = home[0] + (sign * ARM["J0"] - home[0]) * mix
        j3 = home[3] + (ARM["J3"] - home[3]) * mix
        # claw open/close: three cycles, only while raised
        j4 = home[4]
        if T_OPEN[0] <= t <= T_OPEN[1]:
            ph = 2 * np.pi * (t - T_OPEN[0]) / 0.6
            open_u = 0.5 * (1.0 - np.cos(ph))  # 0 -> 1 -> 0 per cycle
            j4 = home[4] + sign * (-CLAW_OPEN) * open_u * mix
        joints[(leg, 0)], joints[(leg, 1)] = j0, j1
        joints[(leg, 2)], joints[(leg, 3)], joints[(leg, 4)] = j2, j3, j4
    return dict(x=x, pitch=pitch, roll=roll, z=z), joints


def build_commanded(n_frames, feet0):
    """Per-frame joint targets via IK; also the base-pose intent."""
    base_cmd = np.zeros((n_frames, 6))
    joint_cmd = np.zeros((n_frames, 22))
    warm = {}
    for i in range(n_frames):
        t = i / CLIP_HZ
        bp, joints = design_frame(t)
        quat = rpy_quat(bp["roll"], bp["pitch"], 0.0)
        pos = np.array([bp["x"], 0.0, bp["z"]])
        for leg in SUPPORT:
            sol = solve_leg(leg, pos, quat, warm, feet0[leg], iters=25)
            warm.update({(leg, j): sol[(leg, j)] for j in range(3)})
            for j in range(3):
                joints[(leg, j)] = sol[(leg, j)]
        base_cmd[i] = [0.0, 0.0, bp["z"], bp["roll"], bp["pitch"], 0.0]
        k = 0
        for leg in ORDER:
            for j in range(LEGS[leg]):
                joint_cmd[i, k] = joints[(leg, j)]
                k += 1
    return base_cmd, joint_cmd


def simulate(joint_cmd, base_cmd):
    """PD tracking at 1 kHz; record measured joints and base pose at 50 Hz."""
    n_frames = len(joint_cmd)
    n_steps_frame = PHYS_HZ // CLIP_HZ
    # settle at HOME first
    home_q = np.array([HOME[leg][j] for leg in ORDER for j in range(LEGS[leg])])
    quat0 = rpy_quat(0.0, 0.0, 0.0)
    set_state(np.array([0.0, 0.0, STAND_Z]), quat0, {})
    hold = int(SETTLE_S * PHYS_HZ)
    for _ in range(hold):
        tau = KP * (home_q - d.qpos[7:]) - KD * d.qvel[6:]
        d.qfrc_applied[6:] = np.clip(tau, -TAU_MAX, TAU_MAX)
        mujoco.mj_step(m, d)
    d.qvel[:] = 0.0

    meas_q = np.zeros((n_frames, 22))
    meas_base = np.zeros((n_frames, 6))
    for i in range(n_frames):
        target = joint_cmd[i]
        for _ in range(n_steps_frame):
            tau = KP * (target - d.qpos[7:]) - KD * d.qvel[6:]
            d.qfrc_applied[6:] = np.clip(tau, -TAU_MAX, TAU_MAX)
            mujoco.mj_step(m, d)
        meas_q[i] = d.qpos[7:]
        rpy = quat_rpy(d.qpos[3:7])
        meas_base[i] = [d.qpos[0], d.qpos[1], d.qpos[2], rpy[0], rpy[1], rpy[2]]
        if np.linalg.norm(d.qvel[6:]) > 50.0:
            raise RuntimeError(f"simulation blew up at frame {i}")
    return meas_q, meas_base


def write_npz(base_cmd, joint_cmd, meas_base, meas_q):
    OUT_MEDIA.mkdir(parents=True, exist_ok=True)
    n = len(meas_q)
    t = np.arange(n) / CLIP_HZ
    phase = np.full(n, 1.0)
    phase[t < T_SHIFT[0]] = 3.0
    phase[t >= T_UNLEAN[1]] = 2.0
    phase[t >= T_END - 0.4] = 3.0
    # map entity flat order (LF RF LM RM LR RR) into source L-indices
    src_of = {0: "LF", 1: "LM", 2: "LR", 3: "RR", 4: "RM", 5: "RF"}
    ent_of = {"LF": 0, "RF": 1, "LM": 2, "RM": 3, "LR": 4, "RR": 5}
    data = {
        "time": t.astype(np.float32),
        "dt": 1.0 / CLIP_HZ,
        "phase": phase.astype(np.float32),
        "playback_speed": 1.0,
        "lead_in_s": T_SHIFT[0],
        "lead_out_s": T_END - T_UNLEAN[1],
        "hold_s": 0.0,
        "source": "tools/author_cheer.py (authored for this repository)",
        "source_sha256": "n/a",
        "config": "PD stiffness 10.0 damping 0.5, plateau 1.7464 N*m",
        "config_sha256": "n/a",
    }
    AXIS_COL = {"x": 0, "y": 1, "z": 2, "roll": 3, "pitch": 4, "yaw": 5}
    for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
        data[f"body_{axis}"] = base_cmd[:, AXIS_COL[axis]].astype(np.float32)
        data[f"meas_body_{axis}"] = meas_base[:, AXIS_COL[axis]].astype(np.float32)
    for si, leg in src_of.items():
        # flat column offset of this leg in the entity's joint order
        col0 = sum(LEGS[l] for l in ORDER[:ORDER.index(leg)])
        for j in range(LEGS[leg]):
            data[f"L{si}_j{j}"] = joint_cmd[:, col0 + j].astype(np.float32)
            data[f"meas_L{si}_j{j}"] = meas_q[:, col0 + j].astype(np.float32)
    data = {
        kk: (np.float64(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
        for kk, v in data.items()
    }
    np.savez(OUT_MEDIA / "cheer.npz", **data)
    print(f"wrote {OUT_MEDIA / 'cheer.npz'}  ({n} frames, {n / CLIP_HZ:.1f} s)")


def feasibility(feet0, meas_base, meas_q):
    """The pre-training check: does the demo stay feasible in sim?"""
    print("\n── feasibility ──")
    # support feet: re-simulate and check lift-off per recorded frame
    lift = []
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    # replay recorded state: reset to frame 0 state then step through with recorded targets
    # simpler: re-run the sim and sample foot heights at frame boundaries
    home_q = np.array([HOME[leg][j] for leg in ORDER for j in range(LEGS[leg])])
    quat0 = rpy_quat(0.0, 0.0, 0.0)
    set_state(np.array([0.0, 0.0, STAND_Z]), quat0, {})
    for _ in range(int(SETTLE_S * PHYS_HZ)):
        tau = KP * (home_q - d.qpos[7:]) - KD * d.qvel[6:]
        d.qfrc_applied[6:] = np.clip(tau, -TAU_MAX, TAU_MAX)
        mujoco.mj_step(m, d)
    d.qvel[:] = 0.0
    n_steps_frame = PHYS_HZ // CLIP_HZ
    joint_cmd = None
    with np.load(OUT_MEDIA / "cheer.npz") as z:
        src_of = {0: "LF", 1: "LM", 2: "LR", 3: "RR", 4: "RM", 5: "RF"}
        ent_of = {"LF": 0, "RF": 1, "LM": 2, "RM": 3, "LR": 4, "RR": 5}
        cols = []
        for leg in ORDER:
            si = [s for s, l in src_of.items() if l == leg][0]
            for j in range(LEGS[leg]):
                cols.append(z[f"L{si}_j{j}"])
        joint_cmd = np.stack(cols, axis=1)
    sat = 0
    total = 0
    com_x = []
    for i in range(len(joint_cmd)):
        target = joint_cmd[i]
        for _ in range(n_steps_frame):
            tau = KP * (target - d.qpos[7:]) - KD * d.qvel[6:]
            tau = np.clip(tau, -TAU_MAX, TAU_MAX)
            d.qfrc_applied[6:] = tau
            total += 22
            sat += int(np.sum(np.abs(tau) >= TAU_MAX - 1e-9))
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        com_x.append(float(d.subtree_com[0][0]))
        heights = [d.site_xpos[SITE[leg]][2] for leg in SUPPORT]
        lift.append(max(heights))
    com_x = np.array(com_x)
    print(f"  COM x range (world)                  : {com_x.min():+.3f} .. {com_x.max():+.3f} m "
          f"(middle feet front edge ~ -0.007)")
    lift = np.array(lift)
    t = np.arange(len(lift)) / CLIP_HZ
    print(f"  support-foot max height above ground : {lift.max()*1000:.1f} mm "
          f"(at t={t[int(lift.argmax())]:.2f} s)")
    print(f"  support-foot median height           : {np.median(lift)*1000:.1f} mm")
    print(f"  base z range                         : {meas_base[:,2].min():.3f} .. {meas_base[:,2].max():.3f} m")
    print(f"  max |pitch| measured                 : {np.abs(meas_base[:,4]).max():.3f} rad")
    print(f"  max |roll| measured                  : {np.abs(meas_base[:,3]).max():.3f} rad")
    print(f"  torque-saturated joint-steps         : {sat}/{total} ({100*sat/total:.1f} %)")
    # joint-limit occupancy on the measured track
    src_of = {0: "LF", 1: "LM", 2: "LR", 3: "RR", 4: "RM", 5: "RF"}
    with np.load(OUT_MEDIA / "cheer.npz") as z:
        worst = 1.0
        for si, leg in src_of.items():
            for j in range(LEGS[leg]):
                v = z[f"meas_L{si}_j{j}"]
                lo, hi = JOINT_LIMITS[leg][j]
                worst = min(worst, (v - lo).min(), (hi - v).min())
        print(f"  closest approach to a joint limit    : {worst*1000:.0f} mrad")


def render_video():
    """Preview: play the measured trajectory through the renderer."""
    OUT_PREVIEW.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    with np.load(OUT_MEDIA / "cheer.npz") as z:
        n = len(z["time"])
        src_of = {0: "LF", 1: "LM", 2: "LR", 3: "RR", 4: "RM", 5: "RF"}
        q = np.zeros((n, 22))
        base = np.zeros((n, 6))
        for si, leg in src_of.items():
            col0 = sum(LEGS[l] for l in ORDER[:ORDER.index(leg)])
            for j in range(LEGS[leg]):
                q[:, col0 + j] = z[f"meas_L{si}_j{j}"]
        for a_i, axis in enumerate(("x", "y", "z", "roll", "pitch", "yaw")):
            base[:, a_i] = z[f"meas_body_{axis}"]

    renderer = mujoco.Renderer(m, height=540, width=720)
    frames = []
    for i in range(n):
        quat = rpy_quat(base[i, 3], base[i, 4], base[i, 5])
        set_state(base[i, :3], quat, {})
        for leg in ORDER:
            for j in range(LEGS[leg]):
                d.qpos[JADR[(leg, j)]] = q[i, sum(LEGS[l] for l in ORDER[:ORDER.index(leg)]) + j]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.05, 0.0, 0.15]
        cam.distance = 0.6
        cam.azimuth = 115
        cam.elevation = -8
        renderer.update_scene(d, camera=cam)
        frames.append(renderer.render())
    out = OUT_PREVIEW / "cheer_preview.mp4"
    imageio.mimwrite(out, frames, fps=CLIP_HZ, quality=8)
    print(f"wrote {out}")
    renderer.close()


def main():
    feet0 = home_feet_world()
    print("HOME support feet (world):",
          {leg: np.round(feet0[leg], 3).tolist() for leg in SUPPORT})
    n_frames = int(T_END * CLIP_HZ)
    base_cmd, joint_cmd = build_commanded(n_frames, feet0)
    meas_q, meas_base = simulate(joint_cmd, base_cmd)
    write_npz(base_cmd, joint_cmd, meas_base, meas_q)
    feasibility(feet0, meas_base, meas_q)
    render_video()


if __name__ == "__main__":
    main()
