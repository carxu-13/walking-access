"""Interpret a named route instruction -> plan -> optionally execute one relocation.

Natural language uses --backend llm (OPENAI_API_KEY and optional openai package);
--backend rules is only a deterministic smoke-test that requires the route id.
Physical execution is limited to the current nearby-reset single-cube pilot.
"""
import argparse
import json
from pathlib import Path
from language_interface import interpret_goal, ClarificationNeeded
from scene_adapter import load_scene
from planner import plan
from evaluate_pilot import run_candidate
from fetch_feasibility import checker_result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--backend', choices=['rules','llm'], default='rules')
    parser.add_argument('--mode', choices=['accessibility-only','execution-aware'], default='accessibility-only')
    parser.add_argument('--execute', action='store_true', help='Invoke current single-move Fetch simulation; needs ManiSkill')
    parser.add_argument('--max-checks', type=int, default=5)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--output', type=Path, default=Path('outputs/language_run'))
    args=parser.parse_args()
    if args.mode=='execution-aware' and not args.execute:
        parser.error('Execution-aware selection requires --execute and a working ManiSkill checker')
    if args.max_checks<1 or args.timeout<=0:
        parser.error('max-checks and timeout must be positive')
    scene=load_scene(args.scene)
    try:
        goal=interpret_goal(args.instruction,scene,backend=args.backend)
    except ClarificationNeeded as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'structured_goal.json').write_text(json.dumps(goal,indent=2))
    import time
    checks=[]
    def check_action(state,action):
        started=time.perf_counter()
        trial=run_candidate(state,action,args.output/'feasibility'/f'{len(checks)+1:03d}',args.timeout)
        result=checker_result(trial,time.perf_counter()-started)
        checks.append({'action':action,'result':result})
        return result
    plan_result=plan(scene,max_moves=1,
                     feasibility_checker=check_action if args.mode=='execution-aware' else None,
                     max_feasibility_checks=args.max_checks if args.mode=='execution-aware' else None,
                     stop_on_unknown=True if args.mode=='execution-aware' else False)
    (args.output/'plan.json').write_text(json.dumps(plan_result,indent=2))
    (args.output/'selection_checks.json').write_text(json.dumps(checks,indent=2))
    print('Goal:',goal['requested_route_id'])
    print('Plan:',plan_result['status'],plan_result.get('actions',[]))
    if not args.execute:
        print('No Fetch execution requested (geometry-only result).')
        return
    if plan_result['status']!='success':
        print('No accepted plan: skipping execution.')
        return
    if not plan_result['actions']:
        print('No relocation needed; route was geometrically accessible.')
        return
    # Independent rollout, not the feasibility rollout used to select a move.
    final=run_candidate(scene,plan_result['actions'][0],args.output/'independent_execution',args.timeout)
    (args.output/'independent_execution.json').write_text(json.dumps(final,indent=2))
    print('Independent simulated execution success:',final['feasible'])


if __name__=='__main__':
    main()
