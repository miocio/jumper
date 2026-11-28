"""Hyper-parameters for jumper.gesture_cheer.

jumper.gesture_salute's, value for value, with two [mjrl] changes measured on this
machine: the adaptive-KL schedule collapsed the learning rate onto its 1e-5 floor
for 708 of 1500 iterations when training jumper.tripod here (256 envs, CPU), and a
resumed run inherited the collapsed value from the optimizer state -- so the rate
is fixed instead, at the value the tripod run converged best under (3e-4, a third
of salute's initial 1e-3, since imitation precision terms punish an overshooting
step). Same reasoning as salute's docstring otherwise: the network and PPO settings
were chosen for imitating a clip on this robot, not for that one clip.
"""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..common.ppo import jumper_ppo_baseline


def agent_cfg() -> RslRlOnPolicyRunnerCfg:
    """This task's rsl_rl config: `logs/<model>/jumper.gesture_cheer/<date-time>`."""
    return jumper_ppo_baseline(
        experiment_name="jumper.gesture_cheer",
        # Off, and not a tuning choice: the gesture is symmetric by construction,
        # but mirroring samples would still double-count the already-symmetric
        # clip and `symmetry.py` would refuse the reference terms.
        symmetry=False,
        use_data_augmentation=False,
        use_mirror_loss=False,
        actor_hidden_dims=(512, 256, 128, 64),
        critic_hidden_dims=(512, 256, 128, 64),
        init_std=1.0,
        # Half the locomotion baseline's: imitation needs less exploration than
        # locomotion, and a rising `Policy/mean_std` costs precision terms first.
        entropy_coef=0.005,
        # [mjrl] fixed, not adaptive: see the module docstring.
        learning_rate=3.0e-4,
        schedule="fixed",
        desired_kl=0.01,
        gamma=0.99,
        lam=0.95,
        num_learning_epochs=5,
        num_mini_batches=4,
        num_steps_per_env=24,
        # [mjrl] 1500 on the first pass left a visible base-pose bias; the
        # second pass with tightened orientation tracking gets 2000.
        max_iterations=2000,
    )


def runner_cls() -> type:
    """mjlab's motion-tracking runner, as jumper.dance: it logs the tracking metrics
    and the adaptive sampler's entropy, and bakes the clip into the exported ONNX."""
    from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

    return MotionTrackingOnPolicyRunner
