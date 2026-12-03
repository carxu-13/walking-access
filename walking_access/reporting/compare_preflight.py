"""Compare two paired evaluation runs with identical saved scene IDs.

One run uses --preflight and the other does not. This script reports
wall-clock cost and rejected candidate counts, NOT causal performance claims.
"""
import argparse
import json
from pathlib import Path


def compare(off, on):
    def read(path):
        rows = json.loads((Path(path) / 'summary.json').read_text())
        return {r['case']: r for r in rows}
    baseline, screened = read(off), read(on)
    if baseline.keys() != screened.keys():
        raise ValueError('Runs must have the same scene case IDs')
    counts = dict(n_cases=len(baseline), preflight_rejected=0, preflight_unknown=0,
                  rollouts_without=0, rollouts_with=0,
                  selection_time_without_s=0., selection_time_with_s=0.,
                  success_without=0, success_with=0)
    for case in sorted(baseline):
        a,b=baseline[case],screened[case]
        if a['mode']!='simulation_retry' or b['mode']!='simulation_retry':
            raise ValueError('Both runs must use --retry-candidates')
        counts['preflight_rejected']+=int(b['preflight_rejected'])
        counts['preflight_unknown']+=int(b['preflight_unknown'])
        counts['rollouts_without']+=int(a['simulation_rollout_count'])
        counts['rollouts_with']+=int(b['simulation_rollout_count'])
        counts['selection_time_without_s']+=float(a['planning_time_s'] or 0)
        counts['selection_time_with_s']+=float(b['planning_time_s'] or 0)
        counts['success_without']+=a.get('final_success') is True
        counts['success_with']+=b.get('final_success') is True
    counts['selection_time_difference_s']=round(
        counts['selection_time_with_s']-counts['selection_time_without_s'],3)
    counts['note']='Full arm/link swept collisions and false-rejection rates are NOT validated by this comparison.'
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--without',type=Path,required=True)
    parser.add_argument('--with-preflight',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(compare(args.without,args.with_preflight),indent=2))

if __name__=='__main__':
    main()
