"""jumper.gesture_cheer -- a cheer, authored with `tools/author_cheer.py`.

A one-shot gesture on the dance machinery, like `jumper.gesture_salute`: the
environment is `tasks/jumper/common/dance/env.py`, and what this directory adds is
the clip and the numbers.

## The clip

`media/cheer.npz`, written by `tools/author_cheer.py` -- not imported from
elsewhere: the choreography is authored as a base-pose + claw trajectory here, the
four support legs solved by damped-least-squares IK against their HOME footprints,
and the whole commanded track verified open loop under the servo's PD (torque
saturation 0, support feet on the ground throughout, CoM behind the mid-feet line
by 28 mm while both claws are up -- without the 30 mm backward shift the
raised-claws pose is statically unstable forward, which is why the gesture leans
and shifts before raising the arms).

The robot shifts 30 mm back and leans 8.3 degrees, raises both claws overhead into
a V (claw tips 244 mm off the ground, ~100 mm above the shell), opens and closes
them three times at 0.6 s a cycle, sways the body roll +/-4.6 degrees over two
cycles, lowers the claws while still leaned, and returns to HOME, in 8.8 s. The
preview render lives at `media/preview/cheer_preview.mp4`.

There is no music, and nothing to export a performance video with: export with
`--no-video`.
"""

from __future__ import annotations

from ...registry import register
from ..common.assets import JUMPER_ASSETS

register(
    id="jumper.gesture_cheer",
    assets=JUMPER_ASSETS,
    description="jumper hexapod imitating an authored cheer gesture; the clip is "
                "committed in tasks/jumper/gesture_cheer/media/",
    tags=("imitation", "jumper", "gesture", "flat"),
)
