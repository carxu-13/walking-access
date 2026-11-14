"""Generate ten development cases and optionally execute their one-move plans."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from accessibility import check_routes
from planner import plan_one_move
from room_env import make_layout
from scene_adapter import moved_scene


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


def routes(scene):
    return {name: value['accessible'] for name, value in check_routes(scene)['routes'].items()}


def save_summary(root, rows):
    (root / 'summary.json').write_text(json.dumps(rows, indent=2))
    with (root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Run Fetch for each selected move')
    parser.add_argument('--case', help='Run one named development case')
    parser.add_argument('--gif', action='store_true')
    parser.add_argument('--timeout', type=float, default=900, help='Per execution timeout in seconds')
    parser.add_argument('--output-root', type=Path, default=Path('outputs/development_batch'))
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    cases = [item for item in development_cases() if args.case is None or item[0] == args.case]
    if not cases:
        parser.error('Unknown case')
    root = args.output_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    rows = []
    for name, scene in cases:
        folder = root / name
        folder.mkdir()
        scene['scene_id'] = name
        scene_path, plan_path = folder / 'scene.json', folder / 'plan.json'
        scene_path.write_text(json.dumps(scene, indent=2))
        initial = routes(scene)
        plan = plan_one_move(scene)
        plan_path.write_text(json.dumps(plan, indent=2))
        row = dict(case=name, planner_status=plan['status'],
                   requested_before=initial['requested'], protected_before=initial['protected'],
                   predicted_requested='', predicted_protected='', displacement_m='',
                   execution_status='not_requested', placement_success='', retreat_success='',
                   requested_after='', protected_after='', overall_success='',
                   error='', result_file='')
        if plan['actions']:
            action = plan['actions'][0]
            prediction = routes(moved_scene(scene, action['object_id'], action['destination_xy_m']))
            row.update(predicted_requested=prediction['requested'],
                       predicted_protected=prediction['protected'], displacement_m=plan['cost'][1])
            if args.execute:
                command = [sys.executable, str(Path(__file__).with_name('room_env.py')),
                           '--scene', str(scene_path.resolve()), '--execute-plan', str(plan_path.resolve()),
                           '--base-retreat', '--output-root', str((folder / 'execution').resolve())]
                if args.gif:
                    command.append('--gif')
                print(f'Executing {name}', flush=True)
                with (folder / 'execution.log').open('w') as log:
                    try:
                        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                                   timeout=args.timeout, check=False)
                        row['execution_status'] = 'completed' if completed.returncode == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        row.update(execution_status='timeout', error='Execution timed out')
                results = list((folder / 'execution').glob('floor-relocation/*/relocation_result.json'))
                if results:
                    result = json.loads(results[-1].read_text())
                    observed = result.get('routes_after', {})
                    row.update(placement_success=result.get('placement_success', False),
                               retreat_success=result.get('base_retreat', {}).get('passed', False),
                               requested_after=observed.get('requested', {}).get('accessible', ''),
                               protected_after=observed.get('protected', {}).get('accessible', ''),
                               overall_success=(row['execution_status'] == 'completed' and result.get('success', False)),
                               error=row['error'] or result.get('error', ''),
                               result_file=str(results[-1].resolve()))
                else:
                    lines = (folder / 'execution.log').read_text(errors='replace').splitlines()
                    detail = next((line.strip() for line in reversed(lines) if line.strip()),
                                  'No result JSON; execution.log is empty')
                    row.update(overall_success=False, error=row['error'] or detail)
        elif plan['status'] == 'success':
            row.update(execution_status='no_move_needed',
                       predicted_requested=initial['requested'], predicted_protected=initial['protected'])
        else:
            row['execution_status'] = 'no_execution_plan'
        rows.append(row)
        save_summary(root, rows)
        print(name, row['planner_status'], row['execution_status'], flush=True)
    print('Results:', root.resolve())


if __name__ == '__main__':
    main()
