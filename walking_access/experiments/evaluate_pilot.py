"""Evaluate development cases or saved scene JSON files, planning up to two relocations.

Simulation execution currently supports one-move plans.
"""
import argparse
import csv
from datetime import datetime
import json
import hashlib
import re
import math
from pathlib import Path
import subprocess
import sys
import time
from walking_access.simulation.fetch_feasibility import checker_result, supported_action, SCOPE, GRASP, APPROACH
from walking_access.planning.feasibility import apply_predicted_robot_state, normalize_feasibility
from walking_access.simulation.preflight import check_preflight

from walking_access.planning.accessibility import check_routes
from walking_access.planning.planner import plan as make_plan
from walking_access.simulation.room_env import make_layout
from walking_access.planning.scene_adapter import moved_scene, validate_scene

ROOT = Path(__file__).resolve().parents[2]


def development_cases():
    cases = [('baseline', make_layout('initial'))]
    for x in (2.45, 2.85):
        for y in (.45, .55, .65):
            scene = make_layout('initial')
            scene['movable'][0]['center_m'][:2] = [x, y]
            cases.append((f'cube_x{x:.2f}_y{y:.2f}', scene))
    cases.append(('already_clear', make_layout('side-storage')))
    cases.append(('protected_blocked', make_layout('north-lane')))
    scene = make_layout('initial')
    scene['placement_regions'] = [
        {'id': 'current_footprint_only', 'bounds_xy_m': [[2.63, .53], [2.67, .57]]}
    ]
    cases.append(('no_destination', scene))
    return cases



def load_saved_cases(scene_dir):
    """Read all top-level scene JSONs in deterministic filename order.

    Keep generator manifests outside this directory. Malformed files are
    errors, never silently omitted from the evaluation denominator.
    """
    scene_dir = Path(scene_dir)
    if not scene_dir.is_dir():
        raise ValueError(f'Scene directory does not exist: {scene_dir}')
    paths = sorted(scene_dir.glob('*.json'))
    if not paths:
        raise ValueError(f'No scene JSON files found in {scene_dir}')
    cases, sources = [], {}
    for path in paths:
        name = path.stem
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
            raise ValueError(f'Use a simple filename for scene: {path.name}')
        try:
            raw = path.read_bytes()
            scene = json.loads(raw)
            if not isinstance(scene, dict):
                raise ValueError('Expected a scene object')
            validate_scene(scene)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError,
                NotImplementedError, OSError) as exc:
            raise ValueError(f'Invalid scene {path}: {exc}') from exc
        cases.append((name, scene))
        sources[name] = {'path': str(path.resolve()),
                         'sha256': hashlib.sha256(raw).hexdigest()}
    return cases, sources


def routes(scene):
    return {name: value['accessible'] for name, value in check_routes(scene)['routes'].items()}


def save_summary(root, rows):
    (root / 'summary.json').write_text(json.dumps(rows, indent=2))
    with (root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ExecutionInfrastructureError(RuntimeError):
    """An unclassified crash/timeout must not count as geometric infeasibility."""


def run_candidate(scene, action, folder, timeout, gif=False):
    """One fresh process per candidate; never continue from a failed rollout."""
    started = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    scene_path, plan_path = folder/'scene.json', folder/'plan.json'
    scene_path.write_text(json.dumps(scene, indent=2))
    plan_path.write_text(json.dumps({'status': 'success', 'actions': [action]}, indent=2))
    command = [sys.executable, '-m', 'walking_access.simulation.room_env',
               '--scene', str(scene_path.resolve()), '--execute-plan', str(plan_path.resolve()),
               '--base-retreat', '--output-root', str((folder/'execution').resolve())]
    if gif:
        command.append('--gif')
    record = dict(action=action, feasible=False, execution_status='failed',
                  reason='', result_file='', log_file=str((folder/'execution.log').resolve()))
    with (folder/'execution.log').open('w') as log:
        try:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=timeout, check=False)
            record['returncode'] = completed.returncode
            if completed.returncode < 0:
                record.update(reason=f'Executor terminated by signal {-completed.returncode}',
                              infrastructure_error=True)
        except OSError as exc:
            record.update(reason=f'Could not launch executor: {exc}', infrastructure_error=True)
        except subprocess.TimeoutExpired:
            record.update(execution_status='timeout', reason='Execution timed out', infrastructure_error=True)
    paths = list((folder/'execution').glob('floor-relocation/*/relocation_result.json'))
    result = {}
    if paths:
        path = max(paths, key=lambda p: p.stat().st_mtime_ns)
        record['result_file'] = str(path.resolve())
        try:
            result = json.loads(path.read_text())
            if not isinstance(result, dict):
                raise ValueError('Result JSON must be an object')
        except (ValueError, OSError) as exc:
            result = {}
            record.update(reason=f'Unreadable execution result: {exc}', infrastructure_error=True)
    elif not record.get('infrastructure_error'):
        lines = (folder/'execution.log').read_text(errors='replace').splitlines()
        detail = next((x.strip() for x in reversed(lines) if x.strip()), 'Empty execution log')
        # Existing executor raises these before it writes its report.
        known_preflight = ('No nearby stance passed footprint and retreat checks',
                           'Working stance overlaps an object under the base footprint model')
        record.update(reason=detail, infrastructure_error=not any(x in detail for x in known_preflight))
    observed = result.get('routes_after', {})
    record.update(placement_success=result.get('placement_success', False),
                  retreat_success=result.get('base_retreat', {}).get('passed', False),
                  requested_after=observed.get('requested', {}).get('accessible', ''),
                  protected_after=observed.get('protected', {}).get('accessible', ''))
    record['feasible'] = bool(
        not record.get('infrastructure_error') and record.get('returncode') == 0
        and result.get('success') is True and record['placement_success'] is True
        and record['retreat_success'] is True and record['requested_after'] is True
        and record['protected_after'] is True)
    if record['feasible']:
        record.update(execution_status='completed', reason='Verified placement, retreat, and measured routes')
    elif not record['reason']:
        record['reason'] = result.get('error') or 'Execution did not satisfy all success checks'
    record['wall_time_s'] = time.perf_counter() - started
    (folder/'attempt.json').write_text(json.dumps(record, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--articulated-preflight', action='store_true',
                        help='Include sampled Fetch link and payload collision checking before rollout')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--independent-final-execution', action='store_true',
                        help='Always evaluate the selected plan in a NEW process/reset, separate from feasibility selection rollouts')
    parser.add_argument('--preflight', action='store_true',
                        help='Run cheap existing base stance/retreat geometry before full simulation (not articulated collision checking)')
    parser.add_argument('--max-moves', type=int, choices=(0, 1, 2), default=2, help='Maximum relocations allowed during planning (default: 2)',)
    parser.add_argument('--retry-candidates', action='store_true',
                        help='Use one-move rollout checks to reject candidates and try alternatives')
    parser.add_argument('--max-attempts', type=int, default=5,
                        help='Maximum rollout checks per case in retry mode')
    parser.add_argument('--scene-dir', type=Path,
                        help='Directory of saved scene JSONs; otherwise use development cases')
    parser.add_argument('--case', help='Case name (filename without .json for saved scenes)')
    parser.add_argument('--gif', action='store_true')
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--output-root', type=Path, default=Path('outputs/development_batch'))
    args = parser.parse_args()
    if args.execute and args.max_moves != 1:
        parser.error(
            'Execution currently supports one-move plans only. '
            'Use --execute --max-moves 1, or omit --execute for two-move planning.'
        )
    if args.independent_final_execution and not args.execute:
        parser.error('--independent-final-execution requires --execute --max-moves 1')
    if args.articulated_preflight:
        args.preflight = True
    if args.preflight and (not args.execute or not args.retry_candidates):
        parser.error('--preflight requires --execute --max-moves 1 --retry-candidates')
    if args.retry_candidates and not args.execute:
        parser.error('--retry-candidates requires --execute --max-moves 1')
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.max_attempts < 1:
        parser.error('timeout must be finite and positive; max-attempts must be positive')
    sources = {}
    if args.scene_dir is not None:
        try:
            cases, sources = load_saved_cases(args.scene_dir)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        cases = development_cases()
    cases = [item for item in cases if args.case is None or item[0] == args.case]
    if not cases:
        parser.error('Unknown case')
    root = args.output_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    # Record inputs before execution. Every case also gets its own scene.json.
    def version_info():
        try:
            sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                 capture_output=True, text=True, timeout=3, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            sha = None
        package = ROOT / 'walking_access'
        sources = [Path(__file__), *sorted((package / 'planning').glob('*.py')),
                   *sorted((package / 'simulation').glob('*.py'))]
        return {'git_commit': sha, 'source_sha256': {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources}}
    config = {
        'scene_dir': str(args.scene_dir.resolve()) if args.scene_dir else None,
        'cases': [name for name, _ in cases],
        'source_files': {name: sources[name] for name, _ in cases if name in sources},
        'execute': args.execute, 'max_moves': args.max_moves,
        'retry_candidates': args.retry_candidates, 'max_attempts': args.max_attempts,
        'independent_final_execution': args.independent_final_execution,
        'articulated_preflight': args.articulated_preflight,
        'preflight': args.preflight, 'version': version_info(),
        'timeout_s': args.timeout, 'gif': args.gif,
        'python_executable': sys.executable, 'python_version': sys.version,
        'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (root/'run_config.json').write_text(json.dumps(config, indent=2))
    rows = []
    for name, scene in cases:
        folder = root/name
        folder.mkdir()
        scene['scene_id'] = name
        (folder/'scene.json').write_text(json.dumps(scene, indent=2))
        initial = routes(scene)
        baseline = make_plan(scene, max_moves=args.max_moves)
        (folder/'geometry_plan.json').write_text(json.dumps(baseline, indent=2))
        attempts = []
        preflights = []

        def evaluate(candidate_scene, action):
            number = len(attempts)+1
            print(f'Executing {name}, candidate {number}: {action["destination_xy_m"]}', flush=True)
            started = time.perf_counter()
            supported, reason = supported_action(candidate_scene, action)
            if supported and args.preflight:
                if args.articulated_preflight:
                    try:
                        from walking_access.simulation.articulated_fetch import check_articulated
                        screen = check_articulated(candidate_scene, action)
                    except ImportError as exc:
                        screen = dict(status='unknown', reason=str(exc), duration_s=0.0)
                else:
                    screen = check_preflight(candidate_scene, action)
                preflights.append({'action': action, **screen})
                if screen['status'] != 'passed':
                    attempt = dict(action=action, feasible=False,
                        infrastructure_error=screen['status'] == 'unknown',
                        execution_status='preflight_' + screen['status'],
                        reason=('No nearby stance passed preflight: ' + screen['reason']
                                if screen['status'] == 'rejected' else screen['reason']),
                        result_file='', placement_success=False, retreat_success=False,
                        requested_after='', protected_after='', wall_time_s=0.0)
                else:
                    attempt = run_candidate(candidate_scene, action, folder/'attempts'/f'{number:03d}',
                                            args.timeout, args.gif)
            elif supported:
                attempt = run_candidate(candidate_scene, action, folder/'attempts'/f'{number:03d}',
                                        args.timeout, args.gif)
            else:
                attempt = dict(action=action, feasible=False, infrastructure_error=True,
                    execution_status='unsupported', reason=reason, result_file='',
                    placement_success=False, retreat_success=False,
                    requested_after='', protected_after='')
            checked = checker_result(attempt, time.perf_counter()-started)
            if attempt['execution_status'] == 'preflight_rejected':
                checked = normalize_feasibility(dict(status='infeasible', reason=attempt['reason'],
                    check_time_s=time.perf_counter()-started, predicted_robot=None))
            attempt.update(checker_result=checked, check_scope=SCOPE,
                           grasp_id=action.get('grasp_id', GRASP),
                           approach_id=action.get('approach_id', APPROACH))
            attempts.append(attempt)
            (folder/'attempts.json').write_text(json.dumps(attempts, indent=2))
            return checked

        plan = baseline
        if args.execute and baseline['actions']:
            if args.retry_candidates:
                plan = make_plan(scene, max_moves=1, feasibility_checker=evaluate,
                                 max_feasibility_checks=args.max_attempts, stop_on_unknown=True)
            elif not args.independent_final_execution:
                # Legacy evaluation: the baseline selection is geometric, so it
                # does not need a feasibility rollout before the final trial.
                evaluate(scene, baseline['actions'][0])

        (folder/'plan.json').write_text(json.dumps(plan, indent=2))
        (folder/'preflights.json').write_text(json.dumps(preflights, indent=2))
        final_attempt = None
        # A checker rollout may SELECT an action, but must not itself count as
        # independent post-selection execution. Run from a new reset/process.
        if args.execute and args.independent_final_execution and plan['status'] == 'success' and plan['actions']:
            final_attempt = run_candidate(scene, plan['actions'][0], folder/'independent_final',
                                          args.timeout, args.gif)
            (folder/'independent_final.json').write_text(json.dumps(final_attempt, indent=2))

        row = dict(case=name, mode=('simulation_retry' if args.retry_candidates else
                              'simulation_single' if args.execute else 'geometry_baseline'),
                   planner_status=plan['status'], requested_before=initial['requested'],
                   protected_before=initial['protected'], predicted_requested='', predicted_protected='',
                   displacement_m='', execution_status='not_requested', attempt_count=len(attempts),
                   placement_success='', retreat_success='', requested_after='', protected_after='',
                   overall_success='', checker_status='', check_time_s=sum(
                       a['checker_result']['check_time_s'] for a in attempts), error='', result_file='')
        if plan['actions']:
            predicted_scene = scene
            for action in plan['actions']:
                predicted_scene = moved_scene(
                    predicted_scene,
                    action['object_id'],
                    action['destination_xy_m'],
                )
            if args.retry_candidates:
                records = plan.get('diagnostics', {}).get('feasibility_results', [])
                for entry in reversed(records):
                    if entry['result']['status'] == 'feasible' and entry['action'] == plan['actions'][-1]:
                        predicted_scene = apply_predicted_robot_state(
                            predicted_scene, entry['result']['predicted_robot'])
                        break
            prediction = routes(predicted_scene)
            row.update(predicted_requested=prediction['requested'], predicted_protected=prediction['protected'],
                       displacement_m=plan['cost'][1])
        if attempts:
            last = attempts[-1]
            # The planner can reject a physically successful candidate if its
            # hypothetical successor fails the route check. Do not report that
            # attempt as an accepted plan.
            if args.retry_candidates and plan['actions']:
                last = next(a for a in reversed(attempts) if a['action'] == plan['actions'][-1])
            accepted = bool(plan['actions'] and last['checker_result']['status'] == 'feasible')
            row.update(execution_status=last['execution_status'],
                       placement_success=last['placement_success'], retreat_success=last['retreat_success'],
                       requested_after=last['requested_after'], protected_after=last['protected_after'],
                       overall_success=accepted, checker_status=last['checker_result']['status'],
                       error='' if accepted else (plan['status'] if last['checker_result']['status'] == 'feasible'
                                                  else last['checker_result']['reason']),
                       result_file=last['result_file'])
        elif plan['status'] == 'success' and not plan['actions']:
            row.update(execution_status='no_move_needed', overall_success='',
                       predicted_requested=initial['requested'], predicted_protected=initial['protected'],
                       requested_after=initial['requested'], protected_after=initial['protected'])
        elif not plan['actions']:
            row.update(execution_status='no_execution_plan', overall_success='')
        row['preflight_time_s'] = sum(p['duration_s'] for p in preflights)
        row['preflight_passed'] = sum(p['status']=='passed' for p in preflights)
        row['preflight_rejected'] = sum(p['status']=='rejected' for p in preflights)
        row['preflight_unknown'] = sum(p['status']=='unknown' for p in preflights)
        row['simulation_rollout_count'] = sum('wall_time_s' in a and a['wall_time_s'] > 0 for a in attempts)
        row['simulation_rollout_time_s'] = sum(a.get('wall_time_s', 0) for a in attempts)
        row['planning_time_s'] = plan.get('diagnostics', {}).get('planning_time_s', '')
        row['selection_success'] = row['overall_success']
        row['final_execution_status'] = ''
        row['final_success'] = ''
        row['final_result_file'] = ''
        row['final_execution_time_s'] = ''
        if args.independent_final_execution:
            if final_attempt is not None:
                row['final_execution_status'] = final_attempt['execution_status']
                row['final_success'] = final_attempt['feasible']
                row['final_result_file'] = final_attempt['result_file']
                row['final_execution_time_s'] = final_attempt['wall_time_s']
            elif plan['status'] == 'success' and not plan['actions']:
                row['final_execution_status'] = 'no_move_needed'
                row['final_success'] = all(initial.values())
                row['final_execution_time_s'] = 0.0
            else:
                row['final_execution_status'] = 'no_executable_plan'
                row['final_success'] = False
        rows.append(row)
        save_summary(root, rows)
        print(name, row['planner_status'], row['execution_status'], flush=True)
    print('Results:', root.resolve())


if __name__ == '__main__':
    main()



