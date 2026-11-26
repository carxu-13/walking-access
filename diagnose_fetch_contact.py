"""Replay one archived Fetch candidate and compare the forearm/bed collision at failure."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", type=Path)
args = parser.parse_args()
case = args.case.resolve()
sys.path.insert(0, str(Path.cwd()))
import room_env
from articulated_fetch import Screen, ARM_NAMES, pose_vector
from fetch_executor import array, transform

attempt = case / "attempts/001"
plan_path = attempt / "plan.json"
scene_path = attempt / "scene.json"
action = json.loads(plan_path.read_text())["actions"][0]
pre = next(p for p in json.loads((case/"preflights.json").read_text())
           if p["action"]["destination_id"] == action["destination_id"])
scene = json.loads(scene_path.read_text())
out = Path("outputs/contact_diagnostic") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
out.mkdir(parents=True)
report = {"action": action, "contact_reproduced": False}
link = "forearm_roll_link"

def collect(v):
    agent = v["agent"]
    q = dict(zip([j.name for j in agent.robot.get_active_joints()],
                 array(agent.robot.get_qpos()).reshape(-1).tolist(), strict=True))
    actual = transform(agent.robot.links_map[link].pose)
    bed = transform(v["task"].objects["bed"].pose)
    root = transform(agent.robot.pose)
    model = Screen(scene, action, agent.urdf_path, q, root,
                   transform(v["task"].objects[action["object_id"]].pose), [], {})
    def intersects(t):
        model.robot[link].set_transformation(pose_vector(t))
        return bool(model.contact(model.robot[link], model.blocks["bed"]))
    measured_fk = model.poses()[link]
    report.update(contact_reproduced=True, forces_n=v["contacts"],
                  measured_arm_rad=[q[n] for n in ARM_NAMES],
                  commanded_arm_rad=v["q"].tolist(), measured_forearm_world=actual.tolist(),
                  fk_forearm_world=measured_fk.tolist(), bed_world=bed.tolist(),
                  fk_to_sim_origin_mm=float(1000*np.linalg.norm(actual[:3,3]-measured_fk[:3,3])),
                  measured_joints_collision=intersects(measured_fk),
                  measured_link_pose_collision=intersects(actual))
    model.blocks["bed"].set_transformation(pose_vector(bed))
    report["both_measured_poses_collision"] = intersects(actual)
    model.root = np.asarray(pre["root_pose"])
    model.q = dict(pre["initial_joints"])
    options = []
    for w in pre["trajectory"]:
        model.q.update(w.get("target_joints", {}))
        if w["stage"] == "transport":
            poses = model.poses()
            gap = np.linalg.norm(poses["gripper_link"][:3,3]-v["pose"][:3,3])
            options.append((gap, [model.q[n] for n in ARM_NAMES], poses[link].tolist()))
    gap, nominal, forearm = min(options, key=lambda x:x[0])
    report.update(nearest_nominal_tcp_gap_mm=float(gap*1000),
                  nearest_nominal_arm_rad=nominal, nearest_nominal_forearm_world=forearm,
                  nominal_to_command_max_rad=float(np.max(np.abs(np.asarray(nominal)-v["q"]))))

def local_trace(frame,event,arg):
    if event=="exception" and isinstance(arg[1], RuntimeError) and "Tracking stalled with furniture contact" in str(arg[1]):
        v=frame.f_locals
        if f"{link}/bed" in v.get("contacts",{}):
            try:
                collect(v)
            except Exception as exc:
                report["diagnostic_error"]=repr(exc)
    return local_trace

def trace(frame,event,arg):
    if frame.f_code.co_name=="reach" and frame.f_code.co_filename==room_env.__file__:
        frame.f_trace_lines=False
        return local_trace

sys.argv=["room_env.py","--scene",str(scene_path),"--execute-plan",str(plan_path),
          "--base-retreat","--output-root",str(out)]
sys.settrace(trace)
try:
    room_env.main()
except RuntimeError as exc:
    report["executor_error"]=str(exc)
finally:
    sys.settrace(None)
    path=out/"comparison.json"
    path.write_text(json.dumps(report,indent=2))
    print("Diagnostic:",path)
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},indent=2))
