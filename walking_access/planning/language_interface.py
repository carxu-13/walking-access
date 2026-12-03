"""Natural-language -> verified structured goal for existing named routes.

The model never supplies coordinates, clearance, destinations, or new protected
routes. The requested route must be explicitly configured in the scene.
"""
import argparse
import json
import os
import re
from pathlib import Path
from walking_access.planning.scene_adapter import load_scene


class ClarificationNeeded(ValueError):
    pass


def _route_catalog(scene):
    return {r['id']: {'start_xy_m': r['start_xy_m'], 'goal_xy_m': r['goal_xy_m']}
            for r in scene['routes'].values()}


def validate_goal(result, scene):
    if not isinstance(result, dict) or set(result) != {'requested_route_id'}:
        raise ClarificationNeeded('Expected exactly {"requested_route_id": "..."}')
    route_id = result['requested_route_id']
    if not isinstance(route_id, str) or route_id not in _route_catalog(scene):
        raise ClarificationNeeded('Unknown route name; clarify the start and destination')
    # Prevent converting configured protected constraints into new requested goals.
    allowed = scene['routes']['requested']['id']
    if route_id != allowed:
        raise ClarificationNeeded('This route is not configured as requested; clarify or update the scene configuration')
    return {'requested_route_id': route_id,
            'start_xy_m': list(scene['routes']['requested']['start_xy_m']),
            'goal_xy_m': list(scene['routes']['requested']['goal_xy_m']),
            'protected_route_ids': [r['id'] for k, r in scene['routes'].items() if k != 'requested']}


def interpret_goal(instruction, scene, *, backend='rules', client=None, model='gpt-4.1-mini'):
    """Use strict route matching or an optional OpenAI API model.

    'rules' is only a smoke-test parser, not a broad natural-language solution.
    Model calls require the optional `openai` package and OPENAI_API_KEY.
    """
    if not isinstance(instruction, str) or not instruction.strip():
        raise ClarificationNeeded('Please specify the route to clear')
    catalog = _route_catalog(scene)
    if backend == 'rules':
        text = re.sub(r'[^a-z0-9]+', ' ', instruction.lower()).strip()
        matches = [rid for rid in catalog if re.sub(r'[^a-z0-9]+', ' ', rid.lower()).strip() in text]
        if len(matches) != 1:
            raise ClarificationNeeded('Please state a named route, such as: ' + ', '.join(catalog))
        result = {'requested_route_id': matches[0]}
    elif backend == 'llm':
        if client is None:
            if not os.environ.get('OPENAI_API_KEY'):
                raise RuntimeError('Set OPENAI_API_KEY to use --backend llm')
            from openai import OpenAI  # optional dependency
            client = OpenAI()
        response = client.chat.completions.create(
            model=model, temperature=0,
            response_format={'type': 'json_object'},
            messages=[
                {'role': 'system', 'content': (
                    'Map the user instruction to ONE existing route id, or return '
                    '{"clarification_needed":true} if ambiguous. Reply with JSON only; '
                    'never create coordinates, routes, or safety constraints. '
                    'Allowed route IDs: ' + json.dumps(list(catalog))
                )},
                {'role': 'user', 'content': instruction},
            ],
        )
        try:
            result = json.loads(response.choices[0].message.content)
        except (TypeError, ValueError, IndexError, AttributeError) as exc:
            raise ClarificationNeeded('Could not parse route interpretation') from exc
        if result.get('clarification_needed') is True:
            raise ClarificationNeeded('Please clarify which route you want cleared')
    else:
        raise ValueError('backend must be rules or llm')
    return validate_goal(result, scene)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, type=Path)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--backend', choices=['rules','llm'], default='rules')
    parser.add_argument('--model', default='gpt-4.1-mini')
    args = parser.parse_args()
    scene = load_scene(args.scene)
    try:
        goal = interpret_goal(args.instruction, scene, backend=args.backend, model=args.model)
    except ClarificationNeeded as exc:
        parser.error(str(exc))
    print(json.dumps(goal, indent=2))


if __name__ == '__main__':
    main()
