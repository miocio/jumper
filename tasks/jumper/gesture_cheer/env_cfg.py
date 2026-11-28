"""Environment config for jumper.gesture_cheer: the cheer, `media/cheer.npz`.

The environment is `tasks/jumper/common/dance/env.py`; this file holds every
number. Where a number follows a rule `jumper.dance` wrote down for its own clip,
the rule is applied to this clip's measurements and the result is quoted -- read
`tasks/jumper/dance/env_cfg.py` for the reasoning behind each rule.

## This clip, measured

At the 50 Hz control rate, after conversion (8.8 s, lead-in included):
per-joint position std 0.278 rad at the median and 0.903 at the most active, RMS
amplitude 0.609 rad; joint velocity RMS 0.748 rad/s, per-joint std 0.599 at the
median and 1.788 at the most active, peaking at 5.6 rad/s; the base between 94 and
105 mm; tilt at most 9.1 degrees.

**The reward weights are starting points**, as they are for jumper.dance: no policy
has been trained on this clip in this repository yet.
"""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg

from ..common.dance.env import dance_env_cfg

#: This task's material, written by `tools/author_cheer.py`.
MEDIA = Path(__file__).resolve().parent / "media"

#: Episode length, seconds. Half the 8.8 s clip, jumper.dance_maze's rule for a
#: short clip: the command teleports the robot back onto the reference wherever an
#: episode runs off the end, and at half the clip an episode sampled in its first
#: half runs clean.
EPISODE_S = 4.4


def env_cfg(asset: Path | None = None, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build this task's environment config. See `jumper.dance`'s for the arguments."""
    cfg = dance_env_cfg(
        media=MEDIA,
        asset=asset,
        play=play,
        episode_s=EPISODE_S,
        # ── Reference-state initialisation ────────────────────────────────
        # jumper.dance's: fractions of this robot (10 mm is a tenth of its standing
        # height), not of the clip, so they carry over unchanged.
        rsi_pose_range={
            "x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.005, 0.005),
            "roll": (-0.05, 0.05), "pitch": (-0.05, 0.05), "yaw": (-0.05, 0.05),
        },
        rsi_velocity_range={
            "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05),
            "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.2, 0.2),
        },
        rsi_joint_range=(-0.05, 0.05),
        # ── Observation noise ─────────────────────────────────────────────
        # The tracking skeleton's, as jumper.dance has them; not measured.
        joint_pos_noise=0.01,
        joint_vel_noise=0.5,
        # ── Rewards ───────────────────────────────────────────────────────
        # Positive budget 6.5 a step, as jumper.dance: mjlab's six tracking terms
        # unchanged (5.0) plus the two joint-space terms below (1.5).
        #
        # Joint position: jumper.dance's rule is a std at 0.44 of the clip's RMS
        # amplitude, which scores a robot standing still through the clip at
        # 0.006. Here: 0.44 x 0.609 -> 0.27, standing still 0.017.
        joint_pos_std=0.27,
        joint_pos_weight=1.0,
        # Joint velocity: two thirds of the clip's velocity RMS, standing still
        # about 0.10. Here: 0.748 -> 0.50, standing still 0.11. Half the position
        # weight, so when they disagree the pose wins.
        joint_vel_std=0.50,
        joint_vel_weight=0.5,
        # Smoothness: -0.1 is calibrated at this action scale (0.25) and the
        # second difference at half of it -- properties of the robot and the
        # action space, not of the clip.
        action_rate_weight=-0.1,
        action_acc_weight=-0.05,
        # Power: 22 joints at ~0.25 N*m and this clip's ~0.75 rad/s is ~4.1 W, so
        # -0.02 is about -0.08 a step, 1.3% of the budget -- jumper.dance's weight,
        # which a gentler clip leaves smaller in proportion.
        power_weight=-0.02,
        # Torque above the continuous rating: anchored to the servo, not the clip
        # -- one joint at the plateau costs 0.6, 9% of the budget.
        torque_headroom_weight=-2.0,
        # Joint limits. The reference stays inside the soft joint limits throughout,
        # so this term charges a faithful policy nothing.
        joint_limit_weight=-10.0,
        # Leg-on-leg contact above 1.0 N, ~8% of the robot's worst-case push.
        self_collision_weight=-1.0,
        self_collision_force=1.0,
        # ── Terminations ──────────────────────────────────────────────────
        # Root height: **not jumper.dance's 40 mm, by jumper.dance's rule.** The
        # rule is a threshold that exceeds the clip's whole vertical band, so that
        # it cannot fire on a policy merely tracking badly, and this clip's band is
        # 94-105 mm, 11 mm: 30 mm is the band and enough slack for a policy that
        # crouches through the lean without leaving the gesture.
        anchor_height_error=0.03,
        # 1 - cos(tilt) = 0.3 is 45.6 degrees, "has fallen over"; the clip leans 9.1.
        anchor_tilt_error=0.3,
        # A support foot 50 mm out vertically is half the standing height.
        support_foot_error=0.05,
        # ── Disturbance ───────────────────────────────────────────────────
        # jumper.dance's: gentler and rarer than mjlab's, sized to a 2 kg robot.
        push_interval_s=(3.0, 8.0),
        push_velocity_range={
            "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05),
            "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.2, 0.2),
        },
    )
    # ── [mjrl] Task-specific tightening of mjlab's inherited tracking terms ──
    # First 1500-iteration run converged to a wrong pose: base pitched -22.4 deg
    # and shifted 55 mm against the clip's -7.8 deg / 30 mm, so the claws were
    # carried by a reared-up body instead of being raised overhead, even though
    # mean joint error was only 0.12 rad. mjlab's inherited std 0.4 rad (23 deg)
    # scores a 14.6 deg pitch error at exp(-(0.255/0.4)^2)=0.67 -- far too soft
    # for a gesture whose whole character is the base pose. Tighten to 0.12 rad
    # and double the weights; tighten root position to 20 mm (the shift is the
    # other half of the CoM fix). Kept local to this task: every other clip keeps
    # mjlab's defaults.
    for name, weight, std in (
        ("motion_global_root_ori", 2.0, 0.12),
        ("motion_body_ori", 2.0, 0.12),
        ("motion_global_root_pos", 1.0, 0.02),
    ):
        cfg.rewards[name].weight = weight
        cfg.rewards[name].params["std"] = std
    # Second pass fixed the base pose (-7.8 deg as asked) but dropped the claws:
    # the two arms are 10 of 22 joints, so the all-joint mean barely notices
    # them, while the doubled base terms price every degree of lean. Give the
    # front arms their own channel of the same kernel, indices 0..9 in the
    # clip's joint_names (LF_J0..J4, RF_J0..J4). Halve the root/body orientation
    # weights from pass two -- still 4x mjlab's default precision -- so the
    # balance is a negotiation, not a veto.
    cfg.rewards["motion_global_root_ori"].weight = 1.0
    cfg.rewards["motion_body_ori"].weight = 1.0
    from mjlab.envs.mdp import RewardTermCfg

    from ..common.dance.rewards import motion_joint_pos_error_exp

    cfg.rewards["motion_front_arm_pos"] = RewardTermCfg(
        func=motion_joint_pos_error_exp,
        weight=4.0,
        params={
            "command_name": "motion",
            "std": 0.4,
            "joint_indices": tuple(range(10)),
        },
    )
    return cfg
