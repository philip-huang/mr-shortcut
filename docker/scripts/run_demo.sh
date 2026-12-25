#!/bin/bash
# Demo: plan with RRT-Connect (authors' node), shorten with the 8 methods, check every result.
# Collisions, end points and duration do not depend on CPU speed; the improvement percentages do.
set -eo pipefail
export ROS_MASTER_URI=http://127.0.0.1:11311
env="${DEMO_ENV:-panda_two}"; poses="${DEMO_POSES:-4}"; budget="${DEMO_BUDGET:-1.0}"
echo "[demo] planning $((poses * (poses - 1))) RRT-Connect trajectories in $env"
python3 /opt/demo/bench.py plan --env "$env" --poses "$poses" --timeout 900
echo "[demo] shortening each with 8 methods, $budget s per run"
if /opt/demo/run_check.sh "$env" "$budget"; then
  echo "[demo] RESULT: PASS"
else
  echo "[demo] RESULT: FAIL"; exit 1
fi
