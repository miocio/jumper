#!/usr/bin/env bash
# Three fixed-command replays of the newest tripod checkpoint: forward, turn in
# place, sideways. Each writes an MP4 and a JSON of measured-vs-commanded speed.
set -uo pipefail
cd /Users/mio/projects/jumper
export CYCLONEDDS_HOME=$HOME/.local/opt/cyclonedds-11.0.1
export PATH=$CYCLONEDDS_HOME/bin:$HOME/.cargo/bin:$PATH

CKPT=${CKPT:-$(ls -t logs/jumper/jumper.tripod/*/model_*.pt | head -1)}
OUT=${OUT:-/Users/mio/projects/jumper/replay}
mkdir -p "$OUT"
echo "checkpoint: $CKPT"

run() {
  local name=$1 vx=$2 vy=$3 yaw=$4
  echo "== $name  (vx=$vx vy=$vy yaw=$yaw)"
  .venv/bin/python scripts/play.py \
    --task jumper.tripod \
    --checkpoint "$CKPT" \
    --command "$vx" "$vy" "$yaw" \
    --steps 600 --headless --speed 0 \
    --video "$OUT/$name.mp4" --video-fps 30 \
    --evaluation-out "$OUT/$name.json" \
    > "$OUT/$name.log" 2>&1
  echo "   exit=$?"
  tail -5 "$OUT/$name.log"
}

run forward 0.5 0 0
run turn 0 0 0.75
run sideways 0 0.5 0
