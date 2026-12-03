"""Cheap conservative screens for *the supported single-cube nearby-reset executor*.

This is NOT a full swept-volume articulated robot collision checker and never
proves that an action is feasible. A pass simply allows the full simulator run.
"""
import copy
import time


def check_preflight(scene, action):
    """Return status = passed/rejected/unknown, reason, duration_s.

    Reject only violations of existing executor assumptions: unsupported actions,
    invalid object footprints, or no collision-free working stance / retreat.
    Infrastructure or checker errors are unknown; do not silently reject.
    """
    start = time.perf_counter()
    def outcome(status, reason):
        return {'status': status, 'reason': reason,
                'duration_s': time.perf_counter() - start,
                'scope': 'single_cube_nearby_reset_base_footprint_and_retreat_only'}
    from walking_access.simulation.fetch_feasibility import supported_action
    from walking_access.planning.placements import footprint_valid
    supported, reason = supported_action(scene, action)
    if not supported:
        return outcome('unknown', reason)
    try:
        valid, reason = footprint_valid(scene, action['object_id'], action['destination_xy_m'])
        if not valid:
            return outcome('rejected', reason)
        # Same stance/retreat procedure already used at the beginning of the
        # current executor; perform it BEFORE launching a physics subprocess.
        from walking_access.simulation.room_env import configure_working_stance
        hypothetical = copy.deepcopy(scene)
        configure_working_stance(hypothetical, action['destination_xy_m'], check_retreat=True)
        return outcome('passed', 'Base stance and retreat geometry passed; arm trajectory unchecked')
    except ValueError as exc:
        msg = str(exc)
        if ('No nearby stance passed' in msg or 'Room is too small' in msg):
            return outcome('rejected', msg)
        return outcome('unknown', 'Preflight geometry error: ' + msg)
    except Exception as exc:
        return outcome('unknown', 'Preflight unavailable: ' + str(exc))
