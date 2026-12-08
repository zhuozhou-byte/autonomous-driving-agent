"""Plot PPO success rates, failure reasons and a summary table from saved results."""
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent
GROUPS = ('short', 'medium', 'long')
TRAFFIC = ('none', 'mixed')
LABELS = {'none': 'No background traffic', 'mixed': 'Mixed traffic'}
FLAGS = {'out_of_road': 'Out of lane', 'red_light_violation': 'Red-light violation',
         'collision': 'Collision', 'timeout': 'Timeout', 'wrong_way': 'Wrong way'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_json(path):
    def unique_keys(pairs):
        data = {}
        for key, value in pairs:
            require(key not in data, f'Duplicate JSON key in {path}: {key}')
            data[key] = value
        return data
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique_keys)

def check_results():
    """Load six completed scenarios and check plotted counts against saved summaries."""
    common = read_json(HERE/'configs/common.json')
    root = HERE/common['results_directory']/'evaluation'
    require(not (root/'.writer.lock').exists(), 'An experiment writer may still be active.')
    routes = read_json(HERE/common['routes_file'])['routes']
    summary = read_json(root/'summary.json')
    names = {f'{group}_{traffic}' for group in GROUPS for traffic in TRAFFIC}
    rows = {row['scenario']: row for row in summary['scenarios']}
    require(len(summary['scenarios']) == 6 and set(rows) == names, 'Summary scenario mismatch.')
    require({p.stem for p in (root/'ppo').glob('*.json')} == names, 'Missing or unexpected scenario files.')
    results, stats = {}, {}
    for group in GROUPS:
        expected = {r['route_id'] for r in routes if r['group'] == group}
        for traffic in TRAFFIC:
            name = f'{group}_{traffic}'
            data = read_json(root/'ppo'/f'{name}.json')
            require(data['driver'] == 'ppo' and data['scenario'] == name and data['expected_count'] == 50, f'{name}: invalid collection.')
            episodes = data['episodes']
            require(len(episodes) == len(expected) == 50 and set(episodes) == expected, f'{name}: missing or unexpected routes.')
            for rid, episode in episodes.items():
                require(episode['route_id'] == rid and episode['scenario'] == name and episode['driver'] == 'ppo' and episode['traffic'] == traffic, f'{name}/{rid}: identity mismatch.')
                require(episode['status'] == 'completed', f'{name}/{rid}: unfinished episode.')
                outcome = episode['result']
                require(all(type(outcome[k]) is bool for k in (*FLAGS, 'is_success')), f'{name}/{rid}: invalid flags.')
                require(outcome['is_success'] == (not any(outcome[k] for k in FLAGS)) == (outcome['outcome'] == 'success'), f'{name}/{rid}: inconsistent success.')
                require(not outcome['is_success'] or outcome['route_completion'] == 1, f'{name}/{rid}: success without completion.')
            successes = sum(r['result']['is_success'] for r in episodes.values())
            stat = dict(expected=50, completed=50, successes=successes, failures=50-successes,
                        pending=0, incomplete=0, success_rate=successes/50, success_count_label=f'{successes}/50')
            for saved in (data['summary'], rows[name]):
                require(all(saved[k] == v for k, v in stat.items()), f'{name}: summary mismatch.')
            results[name], stats[name] = episodes, stat
            print(f'{name}: {successes}/50 ({successes/50:.0%})')
    total = sum(row['successes'] for row in stats.values())
    require(summary['driver'] == 'ppo' and summary['expected_episodes'] == summary['total_completed'] == 300 and summary['total_successes'] == total, 'Overall summary mismatch.')
    print(f'Checked 300 completed episodes. Total success: {total}/300 ({total/300:.1%}).')
    return common, results, stats


def save_figure(fig, output, name):
    import matplotlib.pyplot as plt
    path = output/name
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', path)


def plot_success_rates(stats, output):
    """Plot success counts and rates by route length and traffic."""
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x, width = np.arange(3), .34
    for index, traffic in enumerate(TRAFFIC):
        counts = [stats[f'{group}_{traffic}']['successes'] for group in GROUPS]
        bars = ax.bar(x+(index-.5)*width, np.array(counts)*2, width, label=LABELS[traffic])
        ax.bar_label(bars, labels=[f'{n}/50\n{n*2}%' for n in counts], padding=4, fontsize=11)
    ax.set(title='PPO Performance on Ottawa Centretown', ylabel='Success rate (%)', xlabel='Route length', ylim=(0, 100), xticks=x, xticklabels=[g.title() for g in GROUPS])
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.17), ncol=2, frameon=False, borderaxespad=0)
    fig.subplots_adjust(bottom=.22, top=.88)
    save_figure(fig, output, 'success_rates.png')


def plot_failure_reasons(results, output):
    """Plot failure flags separately for each traffic condition."""
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(10, 6))
    y, height = np.arange(len(FLAGS)), .34
    maximum = 0
    for index, traffic in enumerate(TRAFFIC):
        counts = [sum(r['result'][flag] for group in GROUPS for r in results[f'{group}_{traffic}'].values()) for flag in FLAGS]
        maximum = max(maximum, max(counts))
        bars = ax.barh(y+(index-.5)*height, counts, height, label=LABELS[traffic])
        ax.bar_label(bars, padding=5)
    ax.set(title='Ottawa Centretown - PPO Failure Reasons', xlabel='Episodes with each failure flag', yticks=y, yticklabels=list(FLAGS.values()), xlim=(0, maximum*1.15+1))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower right', frameon=False)
    fig.text(.5, .025, 'Each traffic condition: 150 episodes.\nNote: An episode may contain more than one failure flag.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.23, bottom=.23, top=.88)
    save_figure(fig, output, 'failure_reasons.png')


def plot_success_table(stats, output):
    """Show success counts and rates in a table."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.axis('off')
    rows = []
    for group in GROUPS:
        for traffic in TRAFFIC:
            n = stats[f'{group}_{traffic}']['successes']
            rows.append([group.title(), LABELS[traffic], f'{n}/50', f'{n*2}%'])
    total = sum(r['successes'] for r in stats.values())
    rows.append(['Total', 'All scenarios', f'{total}/300', f'{total/3:.1f}%'])
    table = ax.table(cellText=rows, colLabels=['Route length', 'Traffic condition', 'Success count', 'Success rate'], cellLoc='center', colWidths=[.18, .40, .22, .20], bbox=[0, .05, 1, .82])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for col in range(4):
        table[0, col].get_text().set_weight('bold')
        table[len(rows), col].get_text().set_weight('bold')
    ax.set_title('Ottawa Centretown - PPO Success Counts and Rates', pad=12)
    save_figure(fig, output, 'success_counts_table.png')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='Check records without generating images.')
    parser.add_argument('--output-dir', type=Path, help='Optional image output directory.')
    args = parser.parse_args()
    common, results, stats = check_results()
    if not args.check_only:
        output = (args.output_dir or HERE/common['results_directory']/'visuals').resolve()
        evaluation = (HERE/common['results_directory']/'evaluation').resolve()
        require(not output.is_relative_to(evaluation), 'Do not write figures inside the original result directory.')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.style.use('default')
        plt.rcParams.update({'font.size': 12, 'axes.titlesize': 17})
        output.mkdir(parents=True, exist_ok=True)
        plot_success_rates(stats, output)
        plot_failure_reasons(results, output)
        plot_success_table(stats, output)


if __name__ == '__main__':
    main()
