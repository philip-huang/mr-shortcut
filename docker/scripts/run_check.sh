#!/bin/bash
# Correctness check on saved plans. Usage: run_check.sh ENV [SHORTCUT_TIME] [MAX_PLANS]
set -eo pipefail
env="${1:?environment}"; budget="${2:-1.0}"; max="${3:-0}"
out="${MRS_PKG:-/ws/src/mr-shortcut/mr-shortcut}/outputs"
hand=""
case "$env" in
  dual_gp4) robots=2; group=dual_arms ;;
  panda_two) robots=2; group=panda_multi_arm; hand=open ;;  # as in its fake_controllers.yaml
  panda_two_rod) robots=2; group=panda_multi_arm ;;
  panda_three) robots=3; group=panda_multi_arm ;;
  panda_four|panda_four_bins) robots=4; group=panda_multi_arm ;;
  *) echo "unknown environment $env" >&2; exit 2 ;;
esac
mkdir -p "$out/check"
csv="$out/check/$env.csv"
rm -f "$csv"
timeout "${CHECK_TIMEOUT:-1800}" roslaunch mr_shortcut_check check.launch moveit_config:="${env}_moveit_config" \
  num_robots:="$robots" group:="$group" plan_dir:="$out/tpgs/t=15.0_RRTConnect_$env" \
  out_csv:="$csv" shortcut_time:="$budget" max_plans:="$max" hand_state:="$hand" > "$out/check/$env.log" 2>&1 || true
python3 /opt/demo/check_table.py "$csv"
