"""Synthetic integration demo; does NOT invoke Fetch or ManiSkill."""
import copy
import json
from room_env import make_layout
from planner import plan


def main():
    scene=make_layout('initial')
    baseline=plan(scene,max_moves=1)
    blocked=baseline['actions'][0]['destination_id']

    def synthetic_checker(state,action):
        allowed=action['destination_id'] != blocked
        return {
            'status':'feasible' if allowed else 'infeasible',
            'reason':'SYNTHETIC: destination rejected for demonstration' if not allowed else 'SYNTHETIC: allowed for demonstration',
            'check_time_s':0.0,
            'predicted_robot':copy.deepcopy(state['robot']),
        }

    aware=plan(scene,max_moves=1,feasibility_checker=synthetic_checker)
    print('SYNTHETIC FEASIBILITY DEMO — NOT FETCH EXECUTION')
    print(json.dumps({'accessibility_only':baseline,'execution_aware_synthetic':aware},indent=2))


if __name__=='__main__':
    main()
