// Independent check of the shortcutting library (replication code, not from the authors).
//
// For every RRT-Connect plan saved by the authors' demo node (<start>_<goal>.txt, a serialised TPG) and for
// each of the 8 methods of the paper, call the authors' library and check the returned trajectory without
// their validation code: collision tests go directly to a separate MoveIt PlanningScene.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include <boost/archive/text_iarchive.hpp>
#include <boost/filesystem.hpp>

#include <moveit/planning_scene/planning_scene.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>
#include <ros/ros.h>

#include "shortcutter.h"
#include "tpg.h"

namespace fs = boost::filesystem;
using Waypoints = std::vector<std::vector<double>>;

namespace {

const int kDof = 7;        // the authors' node uses 7 values per arm, also for the GP4
const int kSubSteps = 10;  // sub-steps between waypoints in the finer collision check

// One row of joint values per waypoint, all arms side by side; a finished arm stays at its last pose.
Waypoints toRows(const MRTrajectory& t) {
  size_t n = 0;
  for (const auto& r : t) n = std::max(n, r.trajectory.size());
  Waypoints rows(n);
  for (size_t k = 0; k < n; ++k)
    for (const auto& r : t) {
      const auto& q = r.trajectory[std::min(k, r.trajectory.size() - 1)].joint_values;
      rows[k].insert(rows[k].end(), q.begin(), q.end());
    }
  return rows;
}

double makespan(const MRTrajectory& t) {
  double m = 0;
  for (const auto& r : t) m = std::max(m, r.times.back());
  return m;
}

// Colliding waypoints according to the authors' own test (as in their validateSolution).
int libraryCollisions(MoveitInstance& instance, const Waypoints& w) {
  int n = 0;
  for (const auto& q : w) {
    std::vector<RobotPose> poses;
    for (int i = 0; i < instance.getNumberOfRobots(); ++i) {
      RobotPose p = instance.initRobotPose(i);
      std::copy_n(q.begin() + i * kDof, kDof, p.joint_values.begin());
      poses.push_back(p);
    }
    n += instance.checkCollision(poses, false);
  }
  return n;
}

double maxDiff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return INFINITY;
  double d = 0;
  for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

class Checker {
 public:
  Checker(const moveit::core::RobotModelPtr& model, const std::string& group)
      : scene_(model), state_(model), group_(model->getJointModelGroup(group)) {
    state_.setToDefaultValues();
  }

  void setHand(const moveit::core::JointModelGroup* hand, const std::string& pose) {
    state_.setToDefaultValues(hand, pose);
  }

  bool collides(const std::vector<double>& q) {
    state_.setJointGroupPositions(group_, q);
    state_.update();
    return scene_.isStateColliding(state_);
  }

  // Number of colliding waypoints; `pairs` receives the names of the links in contact.
  int coarse(const Waypoints& w, std::set<std::string>& pairs) {
    int n = 0;
    for (const auto& q : w) {
      if (!collides(q)) continue;
      ++n;
      collision_detection::CollisionRequest req;
      collision_detection::CollisionResult res;
      req.contacts = true;
      req.max_contacts = 100;
      scene_.checkCollision(req, res, state_);
      for (const auto& c : res.contacts) pairs.insert(c.first.first + "+" + c.first.second);
    }
    return n;
  }

  // Number of colliding samples among kSubSteps - 1 interior points of every segment.
  int fine(const Waypoints& w) {
    int n = 0;
    std::vector<double> q(w.front().size());
    for (size_t k = 1; k < w.size(); ++k)
      for (int s = 1; s < kSubSteps; ++s) {
        const double a = double(s) / kSubSteps;
        for (size_t d = 0; d < q.size(); ++d) q[d] = (1 - a) * w[k - 1][d] + a * w[k][d];
        n += collides(q);
      }
    return n;
  }

 private:
  planning_scene::PlanningScene scene_;
  moveit::core::RobotState state_;
  const moveit::core::JointModelGroup* group_;
};

bool loadPlan(const std::string& file, tpg::TPG& plan) {
  std::ifstream in(file);
  if (!in) return false;
  boost::archive::text_iarchive ar(in);
  ar >> plan;
  return true;
}

// Options as the authors' demo node sets them for each launch argument of scripts/benchmark.py.
ShortcutOptions optionsFor(const std::string& m, double budget) {
  ShortcutOptions o;
  o.t_limit = budget;
  o.log_interval = 10 * budget;  // the library's own periodic validation is not used here
  o.comp_shortcut = m == "comp";
  o.prioritized_shortcut = m == "pp";
  o.path_shortcut = m == "path" || m == "fwd_diter" || m == "bwd_diter";
  o.forward_doubleloop = m == "fwd_diter";
  o.backward_doubleloop = m == "bwd_diter";
  o.round_robin = m == "rr";
  o.thompson_selector = m == "thompson";
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  ros::init(argc, argv, "check_shortcuts");
  ros::NodeHandle nh("~");
  int num_robots = 2, max_plans = 0;
  double budget = 1.0;
  std::string group, plan_dir, out_csv, hand_state;
  nh.getParam("num_robots", num_robots);
  nh.getParam("max_plans", max_plans);
  nh.getParam("shortcut_time", budget);
  nh.getParam("group", group);
  nh.getParam("plan_dir", plan_dir);
  nh.getParam("out_csv", out_csv);
  nh.getParam("hand_state", hand_state);

  robot_model_loader::RobotModelLoader loader("robot_description");
  auto model = loader.getModel();
  if (!model || !model->hasJointModelGroup(group)) {
    ROS_ERROR("robot model or group '%s' not available", group.c_str());
    return 1;
  }

  // The authors' problem instance, set up as in their demo node.
  auto lib_state = std::make_shared<moveit::core::RobotState>(model);
  lib_state->setToDefaultValues();
  auto lib_scene = std::make_shared<planning_scene::PlanningScene>(model);
  auto instance = std::make_shared<MoveitInstance>(lib_state, group, lib_scene);
  std::vector<std::string> arms, hands;
  for (int i = 0; i < num_robots; ++i) {
    if (group == "dual_arms") {
      arms.push_back(i == 0 ? "left_arm" : "right_arm");
    } else {
      arms.push_back("panda" + std::to_string(i) + "_arm");
      hands.push_back("panda" + std::to_string(i) + "_hand");
    }
  }
  instance->setNumberOfRobots(num_robots);
  instance->setRobotNames(arms);
  if (!hands.empty()) instance->setHandNames(hands);
  for (int i = 0; i < num_robots; ++i) instance->setRobotDOF(i, kDof);
  instance->setVmax(1.0);

  Checker checker(model, group);
  if (!hand_state.empty()) {  // the grippers do not move, but they are part of the collision model
    for (const auto& h : hands) {
      const auto* hand = model->getJointModelGroup(h);
      if (!hand || !lib_scene->getCurrentStateNonConst().setToDefaultValues(hand, hand_state)) {
        ROS_ERROR("no state '%s' for group %s", hand_state.c_str(), h.c_str());
        return 1;
      }
      checker.setHand(hand, hand_state);
    }
    lib_scene->getCurrentStateNonConst().update();
  }

  std::vector<std::string> files;
  for (const auto& e : fs::directory_iterator(plan_dir))
    if (e.path().extension() == ".txt") files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  if (max_plans > 0 && files.size() > size_t(max_plans)) {  // evenly spread over the sorted list
    std::vector<std::string> pick;
    for (int i = 0; i < max_plans; ++i) pick.push_back(files[i * files.size() / max_plans]);
    files = pick;
  }

  std::ofstream csv(out_csv);
  csv << "plan,method,ok_return,makespan_pre,makespan_post,start_err,goal_err,waypoints_pre,waypoints_post,"
         "collisions_pre,collisions_post,fine_collisions_pre,fine_collisions_post,"
         "library_collisions_pre,library_collisions_post,links_post\n";
  const std::vector<std::string> methods = {"comp", "pp",        "path", "tpg",
                                            "rr",   "fwd_diter", "bwd_diter", "thompson"};
  int runs = 0, bad = 0;
  for (const auto& f : files) {
    for (const auto& m : methods) {
      if (!ros::ok()) return 1;
      tpg::TPG plan;
      if (!loadPlan(f, plan)) {
        ROS_ERROR("cannot read %s", f.c_str());
        return 1;
      }
      const MRTrajectory before = plan.getSyncJointTrajectory(instance);
      MRTrajectory after;
      bool ok;
      if (m == "tpg") {
        tpg::TPGConfig cfg;  // values of the demo node with tight_shortcut:=false random_shortcut:=true
        cfg.shortcut_time = budget;
        cfg.tight_shortcut = false;
        cfg.forward_singleloop = false;
        cfg.log_interval = 10 * budget;
        ok = plan.optimize(instance, cfg);
        after = plan.getSyncJointTrajectory(instance);
      } else {
        Shortcutter shortcutter(instance, optionsFor(m, budget));
        ok = shortcutter.shortcutSolution(before, after);
      }
      const Waypoints w0 = toRows(before), w1 = toRows(after);
      const double t0 = makespan(before), t1 = makespan(after);
      const double es = maxDiff(w0.front(), w1.front()), eg = maxDiff(w0.back(), w1.back());
      std::set<std::string> links_pre, links_post;
      const int c0 = checker.coarse(w0, links_pre), c1 = checker.coarse(w1, links_post);
      const int l0 = libraryCollisions(*instance, w0), l1 = libraryCollisions(*instance, w1);
      std::string links;
      for (const auto& p : links_post) links += (links.empty() ? "" : " ") + p;
      const int f0 = checker.fine(w0), f1 = checker.fine(w1);
      ++runs;
      bad += !(ok && c1 == 0 && es < 1e-3 && eg < 1e-3 && t1 <= t0 + 1e-6);
      csv << fs::path(f).stem().string() << ',' << m << ',' << ok << ',' << t0 << ',' << t1 << ',' << es << ','
          << eg << ',' << w0.size() << ',' << w1.size() << ',' << c0 << ',' << c1 << ',' << f0 << ',' << f1
          << ',' << l0 << ',' << l1 << ',' << links << std::endl;
    }
  }
  ROS_INFO("checked %d shortened trajectories, %d violate the criterion", runs, bad);
  return runs > 0 && bad == 0 ? 0 : 2;
}
