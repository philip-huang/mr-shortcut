---
venue: IROS
year: 2025
repo: philip-huang__mr-shortcut
url: https://github.com/philip-huang/mr-shortcut
commit: 8b4ad62
paper: Benchmarking Shortcutting Techniques for Multi-Robot-Arm Motion Planning
languages: C++, Python
ros: ROS 1 Noetic
upstream_docker: Dockerfile works
replication_files: docker/Dockerfile.demo, docker/Dockerfile.demo.dockerignore, docker/CATKIN_IGNORE, docker/check_pkg, docker/scripts
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: "the authors' trajectory dataset is gone (Google Drive 404); RRT-Connect inputs regenerated with the authors' planner mode; CBS inputs not available"
demo: plans 12 RRT-Connect trajectories for two Panda arms with the authors' node, shortens each with the paper's 8 methods, checks collisions, end points and duration with an independent checker
run_command: "docker build -f docker/Dockerfile.demo -t osrr/philip-huang__mr-shortcut:demo . && docker run --rm osrr/philip-huang__mr-shortcut:demo"
result: partial
result_detail: "528 shortened trajectories in 4 environments: 0 collisions at the paper's 0.1 s steps, exact end points, none longer; regenerated inputs match Table I (4.90/9.19/11.85 s vs 5.0/9.3/11.7); order of the 8 methods by makespan improvement as in Table II (means 29.3 % DTS to 11.1 % TPG; paper 25.1 to 9.4), 3 of 4 comparison checks met, but DTS is outside the limits of Fig. 4a in 3 of 4 environments (FAIL); CBS half not testable"
fixes: "headless image that compiles the repository; missing moveit_resources_panda_description; benchmark.py stops with a TypeError at its second method group, replaced by a driver that reuses its settings"
image_size: 3.86 GB
build_minutes: 6
work_minutes: 165
date: "2026-12-24"
---

## Summary
The library shortens multi-arm trajectories with eight methods: Composite, Prioritized, Path, TPG, Forward and Backward
Loop, and two multi-strategy methods, Round Robin (RR) and Thompson sampling (DTS). It builds and runs headless.
The authors' trajectories can no longer be downloaded. The RRT-Connect half was regenerated with the authors' own node; the
CBS half cannot be, because the repository has no xECBS planner. All 528 shortened trajectories checked are correct.
**The eight methods come out in the same order as in Table II**, from DTS and RR (best) to TPG (worst), in a run on an otherwise idle machine.
The sizes agree less well: DTS is outside the limits set around Fig. 4a in three of the four environments, below the paper on GP4 Two and above it in two
others. The criterion therefore fails in that point, and the result is `partial`.

## Repository
One C++ library, one ROS node (`demo`), MoveIt configurations of six environments, and Python scripts for the benchmark and the
figures. The upstream `docker/Dockerfile` holds only dependencies; the code is mounted and compiled by the user.

## Steps
1. **Dataset.** Google Drive file `124UENhk04nAFtKsALYTuaoMwy9W30rac` answers HTTP 404 on the view and download addresses. The git
   history, releases, issues, project page and the successor repository (vamp-mr) hold no copy.
2. **Upstream Docker.** The Dockerfile builds unchanged (5.0 GB). With the command of the authors' CI, all packages compile and
   the `dual_gp4` demo ends with "Planning completed successfully" (`upstream_test.log`).
3. **Criterion**, written before the first run (`CRITERION.md`):
   - A, correctness: every shortened trajectory is collision-free at 0.1 s steps, keeps both end points (1e-3 rad) and is not longer.
   - B1: RR and DTS each at least the best single strategy minus 0.5 points. B2: Path > Bwd > Fwd Loop. B3: TPG lowest of the
     four random strategies. B4: DTS near Fig. 4a per environment (GP4 7 ± 3, Panda Two 36 ± 7, Rod 25.7 ± 7, Panda Four 33 ± 10).
4. **Own image.** `Dockerfile.demo` compiles the repository without GUI. The first version lacked
   `moveit_resources_panda_description`, so the Panda environments did not load.
5. **Inputs.** `bench.py plan` calls the authors' `eval_setting()` in planning mode (RRTConnect, 15 s limit). No plan was rejected
   in the sets used here: 156, 110, 132 and 6 plans.
6. **`benchmark.py`** cannot finish as committed: line 210, the call for the second method group, passes the arguments of
   `add_shortcut_processes` to `add_planner_processes` (`TypeError: ... multiple values for argument 'id'`). `bench.py` reuses
   the authors' `eval_setting()` for all eight methods, with one ROS master per run.
7. **Correctness check.** `docker/check_pkg` calls the authors' library and tests the result with its own MoveIt scene. Two demo runs
   reported FAIL (5 of 96 each) and led to corrections of the checker, not of the criterion's limits:
   - The checker had the Panda Two grippers closed; the authors' simulation keeps them open (0.035). With open grippers the
     same plans pass. The checks of Panda Two were repeated.
   - In one demo an input plan already collided. The authors' node had rejected it itself ("Planned trajectory has
     collision"), but it saves the file before testing. Its benchmark refuses such plans, so the table now names them and leaves them out.
8. **Pilots under load** (below), then the set for part B was fixed. The first choice for GP4, 30 evenly spaced plans, was
   changed before the final run: all 30 are straight and leave nothing to shorten (0 % for DTS and Path).

## Result
**Inputs.** Mean makespan before shortening, against the RRT column of Table I:

| Environment | Plans | Ours (s) | Paper (s) |
| --- | --- | --- | --- |
| GP4 Two | 156 | 4.90 | 5.0 |
| Panda Two | 110 | 9.19 | 9.3 |
| Panda Two Rod | 132 | 11.85 | 11.7 |
| Panda Four | 6 of 110 | 11.53 | 11.4 |

**A, correctness: holds.** Eight methods on each plan:

| Environment | Plans | Budget (s) | Shortened | In collision | End points changed | Longer |
| --- | --- | --- | --- | --- | --- | --- |
| GP4 Two | 20 | 1 | 160 | 0 | 0 | 0 |
| Panda Two | 20 | 1 | 160 | 0 | 0 | 0 |
| Panda Two Rod | 20 | 1 | 160 | 0 | 0 | 0 |
| Panda Four | 6 | 10 | 48 | 0 | 0 | 0 |

TPG shortened nothing in Panda Four, so its check there says little. With 10 sub-steps between waypoints, 41 of the 528
results touch somewhere between two checked steps; 16 of the 528 inputs (2 plans, counted once per method) already did. The
paper checks only the 0.1 s steps, so this does not contradict it, but "collision-free" holds at that resolution only.

Output of the default command:

```
[check] 96 shortened trajectories, 0 violate the criterion, complete: True, every method shortened some: True
[demo] RESULT: PASS
```

**Does load change the comparison? Yes.** Panda Two, the same 12 plans, 5 s, 2 methods at a time. Run A had 2 CPUs, run B 0.6 CPU:

| Method | Attempts A | Attempts B | Improvement A (%) | Improvement B (%) | Difference (± s.e.) |
| --- | --- | --- | --- | --- | --- |
| Composite | 1743 | 396 | 22.7 | 22.4 | -0.2 ± 0.1 |
| Prioritized | 1508 | 315 | 32.3 | 30.8 | -1.5 ± 0.9 |
| Path | 1287 | 276 | 26.0 | 25.6 | -0.5 ± 0.1 |
| TPG | 370 | 82 | 12.1 | 8.9 | -3.1 ± 1.4 |
| Fwd Loop | 909 | 163 | 15.9 | 12.4 | -3.5 ± 2.2 |
| Bwd Loop | 1201 | 292 | 18.7 | 14.8 | -3.9 ± 2.1 |
| RR | 1723 | 414 | 31.5 | 31.0 | -0.5 ± 0.3 |
| DTS | 1845 | 603 | 27.6 | 29.4 | +1.9 ± 3.3 |

Slow methods lose 3 to 4 points, which favours the fast ones. These are pilots on 12 plans, not the comparison itself.

**B, comparison of the methods: three of four checks met.** One run on 2026-12-24 (47 minutes), 4 CPUs, three methods at a time, nothing else on
the machine (load at most 3.4, no other container). Mean makespan improvement in %; "paper" is the RRT half of Table II and, per environment, Fig. 4a read by eye:

| Method | GP4 Two (156 plans, 1 s) ours / paper | Panda Two (42, 5 s) | Panda Two Rod (20, 10 s) | Panda Four (6, 60 s) | Mean of the four | Paper, Table II |
| --- | --- | --- | --- | --- | --- | --- |
| DTS | 3.5 / 7.0 | 35.0 / 36 | 33.3 / 25.7 | 45.4 / 33 | 29.3 | 25.1 |
| RR | 3.4 / 7.0 | 33.7 / 35.7 | 33.0 / 25.8 | 43.3 / 33 | 28.3 | 25.1 |
| Path | 3.3 / 6.6 | 32.4 / 33.5 | 30.8 / 24.8 | 45.2 / 29 | 27.9 | 23.4 |
| Prioritized | 3.4 / 7.1 | 33.3 / 34 | 28.0 / 18.6 | 45.1 / 31 | 27.5 | 22.7 |
| Bwd Loop | 2.2 / 5.6 | 31.0 / 30.5 | 22.7 / 19 | 39.0 / 19.5 | 23.7 | 18.0 |
| Composite | 2.8 / 6.2 | 28.3 / 29 | 24.8 / 18.1 | 37.6 / 20 | 23.4 | 17.7 |
| Fwd Loop | 1.7 / 4.9 | 30.5 / 25 | 22.6 / 15.8 | 27.0 / 12.5 | 20.5 | 14.7 |
| TPG | 1.5 / 3.9 | 20.5 / 18 | 12.6 / 10.8 | 9.9 / 4.5 | 11.1 | 9.4 |

| Check | Result |
| --- | --- |
| B1: RR and DTS at least the best single strategy minus 0.5 | met (28.3 and 29.3 against 27.9) |
| B2: Path > Bwd Loop > Fwd Loop | met (27.9, 23.7, 20.5) |
| B3: TPG lowest of the four random strategies | met (11.1) |
| B4: DTS near Fig. 4a | **not met**: only Panda Two; GP4 Two 3.5 (limit 4), Rod 33.3 (32.7), Panda Four 45.4 (43) |

- The order of the eight means is that of Table II (DTS and RR are equal there). Neighbours are close and the spread between plans is large
  (standard deviation 8 to 21 points on the Panda sets), so the order of Path and Prioritized, or of Bwd Loop and Composite, proves little by itself.
- The two means are not the same quantity: ours weighs four environments equally, the paper pools all trajectories of six.
- Why are the sizes different? Not known. The input plans are new ones, Panda Four has only 6 of them, and on GP4 Two many plans are straight and leave
  nothing to shorten. A pilot on GP4 Two with 2 s under load gave 3.6 %, so the shorter budget is probably not the reason there.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/philip-huang__mr-shortcut.git
cd philip-huang__mr-shortcut
docker build -f docker/Dockerfile.demo -t osrr/philip-huang__mr-shortcut:demo .
docker run --rm osrr/philip-huang__mr-shortcut:demo          # about 2.5 minutes

# comparison of the methods: plan first (any load), then run on an idle machine with at least 4 cores
mkdir -p <out>
R="docker run --rm --user $(id -u):$(id -g) -v <out>:/ws/src/mr-shortcut/mr-shortcut/outputs osrr/philip-huang__mr-shortcut:demo"
$R python3 /opt/demo/bench.py paper-plan
$R python3 /opt/demo/bench.py paper --jobs 3 --tag alone
$R /opt/demo/run_check.sh panda_two_rod 1.0 20               # correctness check on the saved plans
```
`<out>` must be an absolute path. New plans differ from ours, because RRT-Connect is random.

## Limitations / notes
- Not tested: the CBS half of the paper, Panda Three, Panda Four Bins, and the real-robot experiment.
- Part B was run once. It is a reduced set: 224 of the 728 start/goal pairs in the launch files, and 1 s instead of 5 s on GP4 (compared with Fig. 4a at 1 s).
  Values of Fig. 4a are read by eye. The paper used a Threadripper 3990X with 10 runs in parallel; this machine has 4 cores.
- The authors' code: planner, library, launch files, benchmark settings. Ours: the checker, the driver, the pose subsets and the tables.
- The paper gives 1,034 trajectories for both planners; the launch files give 728 pairs per planner. We cannot tell which are missing.
- The time budget excludes logging and validation, so a run took up to 1.4 times the budget here.
- Work time excludes the unattended run of part B.

## Reviewer note (2026-12-24)
The image was built again from the published files on a second computer (16 threads, shared with other work, container limited to 2 CPUs).
The default demo passes there too: 96 shortened trajectories, 0 violations. The points below were checked before writing to the authors.
All runs of this note came after the results above were known, so they explain the result and do not change it: check B4 stays "not met".

1. **`benchmark.py`**: the unchanged script was run and stops at line 210 with the TypeError. Calling `add_shortcut_processes` there is enough:
   with this one-word change (and, for the test, only GP4 Two with 0.1 s) all nine RRT settings finish, 156 of 156 plans each.
2. **Dataset**: the Drive file still answers 404. The project page has no other address.
3. **Plans saved before the collision test**: no fault. The node tests a plan again when it loads it and leaves it out. It happened once here
   (1 of 132 Rod plans); the pair is then missing for that run.
4. **How the improvement is defined**: `plot.py` takes, for each trajectory, the reduction relative to its own makespan before shortening, and averages over all
   trajectories, straight ones included. Our table does the same; both give equal numbers on the new runs. Step (0.1 s) and speed limit (1 rad/s) are the authors' own.
   The curves of Fig. 4a were read again from the vector graphics of the PDF: the values read by eye for DTS were right within 0.1 points.
5. **Why the sizes differ**: the inputs explain most of it. New plans, DTS only, on the shared computer (timing is only indicative):

   | Environment | Plans | Budget (s) | Before (s) | DTS (%) | Fig. 4a at that time (%) |
   | --- | --- | --- | --- | --- | --- |
   | GP4 Two, four new sets | 156 each | 1 | 4.85 to 4.87 | 3.5 to 4.0 | 7.1 |
   | GP4 Two, first of these sets | 156 | 5 | 4.87 | 3.9 | 7.1 |
   | Panda Two Rod, all pairs | 131 | 10 | 11.98 | 29.9 | 25.7 |
   | Panda Four, all pairs | 110 | 20 | 14.04 | 33.2 | 30.3 |

   - GP4 Two: 142 of the 156 plans are already straight, and it is the same 14 pairs that are not, in all four sets. No method could gain more than 4.3 to 4.6 % on
     these inputs (from the straight-line time of each pair), so 7 % is out of reach. The authors' plans must have been different; we cannot see how.
   - Panda Four: the 45 % above come from six plans only. With all 110 pairs the value is close to the paper. Random groups of six of these plans give 20 to 46 % (5th to 95th percentile).
   - Panda Two Rod: 20 plans were used above. Random groups of 20 give 24 to 36 %.
   - The Panda Four inputs were longer here (14.0 s, paper 11.4 s), so this comparison is not exact. The planning had a time limit on a busy computer; we did not test whether that is the cause.
6. **Contacts between the 0.1 s steps**: seen again in the demo (25 of the 96 results, and 1 of the 12 inputs). Information only, the paper checks the 0.1 s steps.
7. **Time limits**: `benchmark.py` has 5 s for Panda Two, as in Fig. 4a, while the text says 10 s. For Panda Four Bins it has 60 s, while the text says 120 s and the curves of Fig. 4a have more than 100 points at 1 s.
8. **CBS half**: neither the repository nor its links offer the xECBS planner. The successor (vamp-mr) has a different one, CBS on a roadmap. The page of xECBS links no code, and the public
   `xecbs_icaps24_experiments` has set-ups and results only.
9. `docker/CATKIN_IGNORE` was added, because a normal `catkin build` of the repository would otherwise also pick up `docker/check_pkg`.
