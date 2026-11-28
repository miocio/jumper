"""Hyper-parameters for jumper.tripod.

**Only this file changes this task's training hyper-parameters**; no other task
is affected, and nothing this task does not state is inherited silently -- the
values below are the complete set that matters, spelled out.

The four tasks all start from the same numbers. That is a starting point, not a
controlled comparison: **they are not each other's control groups.** Only two of
the six pairings differ by a single variable --

    flat vs tetrapod   +tetrapod_gait 1.0                          one variable
    flat vs ripple     +ripple_gait 1.0                            one variable
    flat vs tripod     +tripod_gait 1.0, +stance_load 0.5, +obs    three
    tripod vs either   as above, in reverse                        three
    tetrapod vs ripple same budget, structurally different terms   not a control

-- so identical hyper-parameters were never what made a comparison valid, and
changing a number here does not break one that held. `common/ppo.py` has the
measured table.

This is the fastest of the three gaits (3 swinging / 3 in support) and the only
one driven by a fixed phase clock, so it is also the one whose reward has the
most high-frequency structure to get right. `entropy_coef` is the knob that
matters most here; see the note next to it.
"""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from ..common.ppo import jumper_ppo_baseline


def agent_cfg() -> RslRlOnPolicyRunnerCfg:
    """This task's rsl_rl config.

    `experiment_name` is the middle segment of the log path: the full structure is
    `logs/<model>/jumper.tripod/<date-time>`, with the outermost segment decided by
    `--model`.
    """
    return jumper_ppo_baseline(
        experiment_name="jumper.tripod",
        # ── Network ──
        actor_hidden_dims=(512, 256, 128, 64),
        critic_hidden_dims=(512, 256, 128, 64),
        init_std=1.0,
        # ── PPO ──
        # **Watch this one on rough terrain.** Measured on a resumed rough run,
        # `Policy/mean_std` climbed 0.239 -> 0.429 over ~300 iterations and
        # settled there, and everything that fell with it was a precision term:
        #
        #     tripod_gait          0.716 -> 0.567   -21%
        #     action_rate penalty -0.464 -> -0.821  +77%
        #     track_linear         1.552 -> 1.549    -0.2%
        #     upright              0.962 -> 0.978    +1.7%
        #     episode length         972 ->   997    +2.5%
        #
        # The coarse objectives held or improved while the fine ones collapsed,
        # and `action_rate_l2` -- which is literally the squared step-to-step
        # action difference, i.e. a noise meter -- grew by very nearly the factor
        # sigma^2 grew by (1.77 against 1.93). That is injected action noise, not
        # a locomotion failure, and 0.01 is its coefficient.
        #
        # It was **not** lowered, because `Train/mean_reward` is collected under
        # that noise and so falls mechanically whether or not the deployed
        # deterministic policy got worse. Establish that first -- replay two
        # checkpoints with `play.py`, which is deterministic -- then tune.
        # [mjrl] reason: 0.01 -> 0.02 for the CPU probe on a 6-core Mac. With
        # 256 envs the policy's mean_std had fallen 0.93 -> 0.69 by iteration 240
        # while tracking stayed at the standing-still optimum; the walk in this
        # repo's own logs only appears around iteration 4766, which this machine
        # cannot reach inside a session unless exploration keeps some width. The
        # repo value is 0.01 -- revert before comparing against shipped numbers.
        # [mjrl] 0.02 -> 0.01 (the repo's own value). The elevated coefficient did
        # its job on the cold start -- mean_std held at ~0.70 instead of collapsing
        # to 0.69 and the gait appeared inside 1500 iterations. Once the gait
        # exists it only injects noise: on the resumed run mean_std climbed
        # 0.585 -> 0.620 in 250 iterations, track_linear fell 1.25 -> 0.46 and
        # Train/mean_reward 59 -> 37, which is the failure the note above
        # describes. Exploration width is a cold-start instrument, not a setting.
        entropy_coef=0.01,
        # [mjrl] adaptive -> fixed, and 1e-3 -> 2e-4. `schedule="adaptive"`
        # divides the rate by 1.5 every update whose KL exceeds 2 * desired_kl
        # (0.02 here) and never raises it back except by 1.5 steps. On this task
        # that pinned the rate to its 1e-5 floor for 708 of the first 1500
        # iterations -- including iteration 0 -- so the run that produced the
        # current checkpoint learned at 10-100x smaller steps than configured.
        # Resuming then inherited that floored rate from the optimizer state
        # (`PPO.load` sets `self.learning_rate` from `param_groups[0]["lr"]`)
        # and could not correct itself. A fixed 2e-4 keeps the step size
        # predictable; the checkpoint's own optimizer lr is patched to match, so
        # the resume does not inherit 3.4e-5.
        learning_rate=2.0e-4,
        schedule="fixed",
        desired_kl=0.01,
        gamma=0.99,
        lam=0.95,
        num_learning_epochs=5,
        num_mini_batches=4,
        # ── Runner ──
        num_steps_per_env=24,
        max_iterations=10_000,
    )


def runner_cls() -> type:
    """mjlab's velocity runner, which logs extra velocity tracking metrics, with
    the curriculum levels added to its checkpoints (`common/runner.py`)."""
    from ..common.runner import CurriculumRunner

    return CurriculumRunner

def play_status():
    """The line `scripts/play.py` prints while replaying: achieved speed against
    commanded. Shared by the four velocity tasks; see `common/play.py`."""
    from ..common.play import velocity_status

    return velocity_status
