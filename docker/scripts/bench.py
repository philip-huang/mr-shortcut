#!/usr/bin/env python3
"""Run the authors' benchmark (scripts/benchmark.py) headless on a chosen set of settings.

  bench.py plan  --env dual_gp4 --poses 5            RRT-Connect trajectories, authors' planner mode
  bench.py run   --env dual_gp4 --poses 5 --budget 5 --methods all --jobs 3
  bench.py table --env dual_gp4 panda_two            makespan improvement per environment and method
  bench.py paper-plan                                plans for the reduced comparison (any CPU load)
  bench.py paper --jobs 3 --tag alone                reduced comparison, 8 methods, 4 environments (idle CPU)

The launch parameters come from the authors' eval_setting(). Two things differ from calling benchmark.py:
each roslaunch gets its own ROS master, and --poses K keeps only K of the n named poses of the authors'
launch file, at positions floor(i*n/K), so K*(K-1) start/goal pairs. All other launch content is unchanged. benchmark.py itself stops
with a TypeError at its second method group (it passes shortcut arguments to add_planner_processes).
"""
import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

PKG = os.environ.get("MRS_PKG", "/ws/src/mr-shortcut/mr-shortcut")
SCRIPTS = os.path.join(PKG, "scripts")
OUT = os.path.join(PKG, "outputs")
sys.path.insert(0, SCRIPTS)
import benchmark  # noqa: E402  (the authors' script)

METHODS = ["comp", "pp", "path", "tpg", "fwd_diter", "bwd_diter", "rr", "thompson"]
NAMES = {"comp": "Composite", "pp": "Prioritized", "path": "Path", "tpg": "TPG", "fwd_diter": "Fwd Loop",
         "bwd_diter": "Bwd Loop", "rr": "RR", "thompson": "DTS"}
# Reduced comparison: environment -> (number of poses, 0 = all; budget in s). The budgets are the paper's,
# except dual_gp4: most of its plans are straight and need no shortcut, so all 156 plans are used, with 1 s
# instead of 5 s (Fig. 4a gives the paper's value at 1 s).
REDUCED = {"panda_four": (3, 60.0), "panda_two_rod": (5, 10.0), "panda_two": (7, 5.0), "dual_gp4": (0, 1.0)}
# Paper, Fig. 4a: value at the budget used above, read by eye (%).
FIG4A = {
    "dual_gp4": dict(comp=6.2, pp=7.1, path=6.6, tpg=3.9, fwd_diter=4.9, bwd_diter=5.6, rr=7.0, thompson=7.0),
    "panda_two": dict(comp=29, pp=34, path=33.5, tpg=18, fwd_diter=25, bwd_diter=30.5, rr=35.7, thompson=36),
    "panda_two_rod": dict(comp=18.1, pp=18.6, path=24.8, tpg=10.8, fwd_diter=15.8, bwd_diter=19, rr=25.8,
                          thompson=25.7),
    "panda_four": dict(comp=20, pp=31, path=29, tpg=4.5, fwd_diter=12.5, bwd_diter=19.5, rr=33, thompson=33),
}


def launch_with_poses(env, poses, folder):
    """Copy the authors' launch file, keeping `poses` evenly spaced pose_name parameters (0 = all)."""
    tree = ET.parse(os.path.join(PKG, "launch", env + ".launch"))
    for node in tree.iter("node"):
        named = [p for p in node.findall("param") if re.fullmatch(r"pose_name\d*", p.get("name"))]
        if not poses or len(named) <= poses:
            continue
        keep = [named[i * len(named) // poses] for i in range(poses)]
        for param in named:
            if param not in keep:
                node.remove(param)
        for i, param in enumerate(keep):  # the node reads pose_name, pose_name1, pose_name2, ...
            param.set("name", "pose_name" + (str(i) if i else ""))
    path = os.path.join(folder, env + ".launch")
    tree.write(path)
    return path


def one_setting(task):
    """Run one (environment, method) with the authors' eval_setting in a separate process and ROS master."""
    index, args, env, method, poses, budget = task
    child_env = dict(os.environ, ROS_MASTER_URI="http://127.0.0.1:%d" % (11400 + index))
    cmd = [sys.executable, os.path.abspath(__file__), "_one", "--env", env, "--methods", method,
           "--poses", str(poses), "--budget", str(budget), "--tag", args.tag]
    log = os.path.join(OUT, "logs", "%s_%s_%s.log" % (args.tag or "bench", env, method))
    start = time.time()
    with open(log, "w") as stream:
        child = subprocess.Popen(cmd, env=child_env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGINT)  # roslaunch then stops its nodes
            child.wait(timeout=60)
            code = 124
    load = os.getloadavg()[0]
    print("[bench] %s %s: exit %d, %.0f s, load %.1f" % (env, method, code, time.time() - start, load), flush=True)
    return dict(env=env, method=method, exit=code, seconds=round(time.time() - start, 1), load_end=load,
                budget=budget, poses=poses)


def run_one(args):
    """Child process: call the authors' eval_setting with the shortened launch file."""
    env, method = args.env[0], args.methods[0]
    with tempfile.TemporaryDirectory() as folder:
        launch = launch_with_poses(env, args.poses, folder)

        def run_roslaunch(_package, _launch_file, params):
            if args.tag:
                name = os.path.join(OUT, args.tag, os.path.relpath(params["output_file"], OUT))
                name = os.path.normpath(name)
                os.makedirs(os.path.dirname(name), exist_ok=True)
                params["output_file"] = name
            port = os.environ["ROS_MASTER_URI"].rsplit(":", 1)[1]
            cmd = ["roslaunch", "-p", port, launch] + ["%s:=%s" % kv for kv in params.items()]
            subprocess.run(cmd, check=False)  # roslaunch returns 0 even if the node fails

        benchmark.run_roslaunch = run_roslaunch
        benchmark.run_script = lambda *_: None  # count_stats.py only averages the CSV; see table() below
        planning = method == "plan"
        # arguments as in add_planner_processes / add_shortcut_processes of benchmark.py
        benchmark.eval_setting("run_1", env, not planning, False, 0.0 if planning else args.budget, False, False,
                               False, 0.4 if planning else 0.6, "RRTConnect", 15.0, "iter" if planning else method)


def run_all(args, methods, settings=None):
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    settings = settings or {env: (args.poses, args.budget) for env in args.env}
    tasks = [(i, args, env, m) + settings[env] for i, (env, m) in enumerate((e, m) for e in args.env for m in methods)]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(one_setting, tasks))
    name = os.path.join(OUT, "logs", "%s_%s_%s.json" % (args.tag or "bench", "plan" if methods == ["plan"] else "run",
                                                       "_".join(args.env)))
    with open(name, "w") as stream:
        json.dump(rows, stream, indent=1)
    return rows


def final_rows(path):
    """Last progress row per trajectory: the same values as the authors' plot.py agg_table (nth(-2))."""
    data = pd.read_csv(path)
    data["progress"] = data["start_pose"].isna()  # rows logged during shortcutting carry no pose names
    data[["start_pose", "goal_pose"]] = data[["start_pose", "goal_pose"]].bfill()
    rows = {}
    for key, group in data.groupby(["start_pose", "goal_pose"]):
        steps = group[group["progress"]]
        if steps.empty:
            continue
        first, last = steps.iloc[0], steps.iloc[-1]
        pre = last["makespan_pre"]
        rows[key] = dict(makespan=100 * (pre - last["makespan_post"]) / pre,
                         path=100 * (first["pathlen"] - last["pathlen"]) / first["pathlen"],
                         n_check=last["n_check"], n_valid=last["n_valid"], makespan_pre=pre)
    return pd.DataFrame(rows).T


def table(args):
    """Mean over the trajectories finished by all methods; returns {env: {method: mean improvement}}."""
    result = {}
    for env in args.env:
        found = {}
        for m in args.methods:
            path = os.path.join(OUT, args.tag, "rrt_%s_loose" % m, env + "_benchmark.csv")
            if os.path.exists(path):
                found[m] = final_rows(path)
        if len(found) < len(args.methods):
            print("\n%s: no results for %s" % (env, " ".join(m for m in args.methods if m not in found)))
            continue
        common = sorted(set.intersection(*(set(f.index) for f in found.values())))
        result[env] = {m: f.loc[common, "makespan"].mean() for m, f in found.items()}
        print("\n%s: %d trajectories (per method: %s), mean initial makespan %.2f s" % (
            env, len(common), " ".join("%s %d" % (m, len(f)) for m, f in found.items()),
            next(iter(found.values())).loc[common, "makespan_pre"].mean()))
        print("%-12s %9s %7s %9s %9s %9s %9s" % ("method", "makespan%", "std", "path%", "checked", "valid", "Fig.4a"))
        for m, f in found.items():
            sel = f.loc[common]
            print("%-12s %9.1f %7.1f %9.1f %9.0f %9.0f %9s" % (
                NAMES[m], sel["makespan"].mean(), sel["makespan"].std(), sel["path"].mean(), sel["n_check"].mean(),
                sel["n_valid"].mean(), FIG4A.get(env, {}).get(m, "-")))
    if len(result) > 1:  # equal weight per environment: the numbers of plans here differ from the paper's
        result["all"] = {m: sum(v[m] for v in result.values()) / len(result) for m in args.methods}
        print("\nmean of the %d environments: %s" % (
            len(result) - 1, "  ".join("%s %.1f" % (NAMES[m], v) for m, v in result["all"].items())))
    return result


def verdict(result):
    """Criteria B1-B4 fixed before the first run (see docker/REPLICATION_LOG.md)."""
    mean = result.get("all") or next(iter(result.values()))
    if set(mean) != set(METHODS):
        return False
    single = max(mean[m] for m in METHODS if m not in ("rr", "thompson"))
    checks = {
        "B1 RR and DTS >= best single strategy - 0.5": min(mean["rr"], mean["thompson"]) >= single - 0.5,
        "B2 Path > Bwd Loop > Fwd Loop": mean["path"] > mean["bwd_diter"] > mean["fwd_diter"],
        "B3 TPG lowest of the four random strategies": mean["tpg"] < min(mean["comp"], mean["pp"], mean["path"]),
    }
    band = {"dual_gp4": 3, "panda_two": 7, "panda_two_rod": 7, "panda_four": 10}
    for env, width in band.items():
        if env in result:
            checks["B4 DTS near Fig. 4a, " + env] = abs(result[env]["thompson"] - FIG4A[env]["thompson"]) <= width
    print()
    for name, ok in checks.items():
        print("[bench] %-50s %s" % (name, "yes" if ok else "NO"))
    return all(checks.values())


def report(args):
    result = table(args)
    if set(REDUCED) <= set(result):  # the criteria are about the pooled comparison
        print("[bench] RESULT: %s" % ("PASS" if verdict(result) else "FAIL"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "run", "table", "paper-plan", "paper", "_one"])
    ap.add_argument("--env", nargs="+", default=["dual_gp4"])
    ap.add_argument("--poses", type=int, default=0, help="use K evenly spaced poses (0: all)")
    ap.add_argument("--budget", type=float, default=5.0, help="shortcutting time per trajectory (s)")
    ap.add_argument("--methods", nargs="+", default=["all"])
    ap.add_argument("--jobs", type=int, default=1, help="settings run in parallel")
    ap.add_argument("--tag", default="", help="sub-folder of outputs/ for the result CSVs")
    ap.add_argument("--timeout", type=float, default=3600, help="limit per setting (s)")
    args = ap.parse_args()
    if args.methods == ["all"]:
        args.methods = METHODS
    settings = None
    if args.command.startswith("paper"):
        settings, args.env, args.methods = REDUCED, list(REDUCED), METHODS
    if args.command == "_one":
        run_one(args)
    elif args.command in ("plan", "paper-plan"):
        for env in args.env:  # the plans are the inputs of `run`: never mix two generations
            shutil.rmtree(os.path.join(OUT, "tpgs", "t=15.0_RRTConnect_" + env), ignore_errors=True)
        run_all(args, ["plan"], settings)
        empty = False
        for env in args.env:
            plans = glob.glob(os.path.join(OUT, "tpgs", "t=15.0_RRTConnect_" + env, "*.txt"))
            print("[bench] %s: %d trajectories saved" % (env, len(plans)))
            empty = empty or not plans
        if empty:
            sys.exit("[bench] planning failed, see outputs/logs")
    elif args.command in ("run", "paper"):
        rows = run_all(args, args.methods, settings)
        report(args)
        missing = [r for r in rows if not os.path.exists(
            os.path.join(OUT, args.tag, "rrt_%s_loose" % r["method"], r["env"] + "_benchmark.csv"))]
        if missing or any(r["exit"] for r in rows):
            sys.exit("[bench] some settings failed, see outputs/logs")
    else:
        report(args)


if __name__ == "__main__":
    main()
