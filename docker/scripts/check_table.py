#!/usr/bin/env python3
"""Summarise the CSV of check_shortcuts and apply criterion A; exit status 0 if it holds."""
import sys

import pandas as pd

data = pd.read_csv(sys.argv[1])
if data.empty:
    sys.exit("[check] no trajectories checked")
# The authors' node saves a plan before testing it, and refuses to load a plan that fails its test: do the same.
invalid = sorted(data[data.library_collisions_pre > 0].plan.unique())
if invalid:
    print("[check] input plans rejected by the authors' own collision test, left out: " + " ".join(invalid))
    data = data[~data.plan.isin(invalid)].copy()
data["gain"] = 100 * (data.makespan_pre - data.makespan_post) / data.makespan_pre
data["bad_ends"] = (data.start_err >= 1e-3) | (data.goal_err >= 1e-3)
data["longer"] = data.makespan_post > data.makespan_pre + 1e-6
data["in_collision"] = data.collisions_post > 0
data["fine_before"] = data.fine_collisions_pre > 0
data["fine_after"] = data.fine_collisions_post > 0
data["failed"] = data.ok_return == 0
summary = data.groupby("method", sort=False).agg(
    plans=("plan", "count"), makespan_gain=("gain", "mean"), max_end_error=("goal_err", "max"),
    failed=("failed", "sum"), in_collision=("in_collision", "sum"), bad_ends=("bad_ends", "sum"),
    longer=("longer", "sum"), fine_before=("fine_before", "sum"), fine_after=("fine_after", "sum"))
print(summary.to_string(float_format=lambda v: "%.3g" % v))
print("(fine_*: trajectories with a contact between two waypoints, 10 sub-steps; information only)")
bad = int((data.in_collision | data.bad_ends | data.longer | data.failed).sum())
complete = data.groupby("method").size().nunique() == 1 and data.method.nunique() == 8
active = bool((data.groupby("method").gain.max() > 0.1).all())  # otherwise the check would say nothing
print("[check] %d shortened trajectories, %d violate the criterion, complete: %s, every method shortened some: %s" % (
    len(data), bad, complete, active))
sys.exit(0 if bad == 0 and complete and active else 1)
