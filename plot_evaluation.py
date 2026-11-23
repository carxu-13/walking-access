"""Plot paired single-move evaluation summaries without rerunning simulation."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read_summary(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'Empty summary: {path}')
    result = {}
    for row in rows:
        case = row['case']
        if case in result:
            raise ValueError(f'Duplicate case: {case}')
        if row['overall_success'].lower() not in ('true', 'false'):
            raise ValueError(f'{case}: expected an executed case with boolean overall_success')
        row['passed'] = row['overall_success'].lower() == 'true'
        row['attempts'] = int(row['attempt_count'])
        row['seconds'] = float(row['check_time_s'])
        if row['attempts'] < 1 or row['seconds'] < 0:
            raise ValueError(f'{case}: invalid attempt count or time')
        result[case] = row
    return result


def summarize(baseline, retry, budget):
    if baseline.keys() != retry.keys():
        raise ValueError('Baseline and retry must contain exactly the same cases')
    if any(r['attempts'] != 1 for r in baseline.values()):
        raise ValueError('Baseline must use one attempt per case')
    if any(r['attempts'] > budget for r in retry.values()):
        raise ValueError('Budget is smaller than an observed attempt count')
    names = sorted(baseline)
    groups = [[data[n] for n in names] for data in (baseline, retry)]
    stats = []
    for rows in groups:
        stats.append(dict(cases=len(rows), successes=sum(r['passed'] for r in rows),
                          total_attempts=sum(r['attempts'] for r in rows),
                          mean_checker_time_s=mean(r['seconds'] for r in rows)))
    counts = [sum(r['passed'] and r['attempts'] <= k for r in groups[1])
              for k in range(1, budget + 1)]
    return names, stats, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--retry', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=5)
    parser.add_argument('--out', type=Path, default=Path('results/evaluation_v1/plots'))
    args = parser.parse_args()
    b, r = read_summary(args.baseline), read_summary(args.retry)
    names, stats, counts = summarize(b, r, args.budget)
    n = len(names)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 200})
    args.out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        for extension in ('png', 'pdf'):
            fig.savefig(args.out / f'{name}.{extension}', bbox_inches='tight')
        plt.close(fig)

    labels = ['First candidate', 'Simulation retries']
    colors = ['#56728c', '#258579']
    fig, ax = plt.subplots(figsize=(6, 4.5))
    rates = [100*s['successes']/n for s in stats]
    ax.bar(labels, rates, color=colors, width=0.55)
    for i, (rate, s) in enumerate(zip(rates, stats)):
        ax.text(i, rate+2, f"{s['successes']}/{n} ({rate:.0f}%)", ha='center')
    ax.set(ylim=(0, 113), ylabel='Overall task success (%)',
           title=f'Single-move evaluation: {n} saved scenes')
    ax.set_yticks(range(0, 101, 20))
    save(fig, 'task_success')

    fig, ax = plt.subplots(figsize=(6, 4.5))
    budgets = list(range(1, args.budget+1))
    ax.plot(budgets, [100*c/n for c in counts], marker='o', color=colors[1])
    for k, c in zip(budgets, counts):
        ax.annotate(f'{c}/{n}', (k, 100*c/n), xytext=(0, 9),
                    textcoords='offset points', ha='center')
    ax.set(xticks=budgets, ylim=(0, 115), xlabel='Maximum candidate attempts',
           ylabel='Overall task success (%)', title='Success versus attempt budget')
    ax.set_yticks(range(0, 101, 20))
    fig.text(0.5, 0.01, 'Reconstructed from retry histories; not separate budget runs.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, 'success_by_budget')

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name in names:
        ax.plot([0, 1], [b[name]['seconds'], r[name]['seconds']],
                color='#bbbbbb', linewidth=0.8, zorder=1)
    for i, data in enumerate((b, r)):
        ax.scatter([i]*n, [data[name]['seconds'] for name in names],
                   color=colors[i], alpha=0.7, zorder=2)
        ax.scatter(i, stats[i]['mean_checker_time_s'], marker='D', s=70,
                   color='black', zorder=3, label='Mean' if i == 0 else None)
    ax.set(xticks=[0, 1], xticklabels=labels, xlim=(-0.4, 1.4),
           ylabel='Checker time per scene (seconds)',
           title='Recorded checker time, including failed attempts')
    ax.legend(frameon=False)
    save(fig, 'checker_time')

    report = dict(baseline=stats[0], retry=stats[1],
                  recovered_cases=[k for k in names if not b[k]['passed'] and r[k]['passed']],
                  regressed_cases=[k for k in names if b[k]['passed'] and not r[k]['passed']],
                  successes_by_budget=dict(zip(budgets, counts)),
                  source_baseline=str(args.baseline.resolve()), source_retry=str(args.retry.resolve()))
    (args.out/'metrics.json').write_text(json.dumps(report, indent=2))
    (args.out/'README.md').write_text(
        '# Evaluation plots\n\n'
        'Figures are exported as PNG and PDF. Raw summaries remain unchanged.\n\n'
        '- task_success: complete task success, including placement, retreat, and final routes.\n'
        '- success_by_budget: prefix analysis of the existing retry run.\n'
        '- checker_time: paired scene timings; black diamonds are means. Includes failed attempts.\n\n'
        'No uncertainty intervals are shown. These are observations from one run per method '
        'on the same saved scenes, not estimates of general reliability. Timing includes '
        'process overhead and can vary with machine load.\n')
    print(json.dumps(report, indent=2))
    print('Saved plots:', args.out.resolve())


if __name__ == '__main__':
    main()
