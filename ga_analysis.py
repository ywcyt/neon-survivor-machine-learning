"""项目D（遗传算法版）分析脚本：进化曲线 + 冠军 vs 随机基线。
用法：python ga_analysis.py
输入：outputs/ga_generations.csv / ga_curve.csv / ga_eval.csv
输出：outputs/ga_evolution.png
"""

import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.environ.setdefault('MPLCONFIGDIR', os.path.join(OUT, '.mplconfig'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    gens = pd.read_csv(os.path.join(OUT, 'ga_generations.csv'))
    curve = pd.read_csv(os.path.join(OUT, 'ga_curve.csv'))
    ev = pd.read_csv(os.path.join(OUT, 'ga_eval.csv'))

    # ---------- 图1：每代 best / mean / median + 冠军固定种子验证 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(gens['gen'], gens['best'], color='#ffd54d', lw=2.2, label='best')
    ax.plot(gens['gen'], gens['mean'], color='#3df2ff', lw=2.2, label='mean')
    ax.plot(gens['gen'], gens['median'], color='#66ffa3', lw=2, ls='--', label='median')
    ax.plot(gens['gen'], gens['champVal'], color='#ff2ea6', lw=1.6, ls=':', label='champion (fixed seeds)')
    ax.fill_between(gens['gen'], gens['worst'], gens['best'], alpha=0.08, color='#3df2ff')
    ax.set_xlabel('generation')
    ax.set_ylabel('fitness (score)')
    ax.set_title('Genetic Algorithm: Fitness per Generation')
    ax.legend()
    ax.grid(alpha=0.3)

    # ---------- 图2：种群散点 ----------
    ax = axes[1]
    ax.scatter(curve['gen'], curve['score'], s=14, alpha=0.5, color='#3df2ff', label='individuals')
    ax.plot(gens['gen'], gens['best'], color='#ffd54d', lw=2, label='best')
    ax.plot(gens['gen'], gens['mean'], color='#ff2ea6', lw=1.6, ls='--', label='mean')
    ax.set_xlabel('generation')
    ax.set_ylabel('score')
    ax.set_title('Population Spread per Generation')
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle('Project D · GA Evolution (Neon Survivor)', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, 'ga_evolution.png'), dpi=130)
    plt.close(fig)

    # ---------- 摘要 ----------
    g = ev.groupby('mode')
    stats = {
        m: {
            'time': grp['time'].mean(),
            'score': grp['score'].mean(),
            'n': len(grp),
        } for m, grp in g
    }
    print('=== GA 评估摘要（同种子）===')
    print(f"{'mode':<10}{'n':<5}{'time(mean)':<12}{'score(mean)':<12}")
    for m in ['random', 'champion']:
        s = stats[m]
        print(f"{m:<10}{s['n']:<5}{s['time']:<12.1f}{s['score']:<12.0f}")
    if 'champion' in stats and 'random' in stats:
        print(f"\n得分提升: +{stats['champion']['score'] - stats['random']['score']:.0f} "
              f"({(stats['champion']['score'] / stats['random']['score'] - 1) * 100:+.0f}%)")

    head, tail = gens['mean'].head(3).mean(), gens['mean'].tail(3).mean()
    print(f"种群均值: 前 3 代 {head:.0f} → 后 3 代 {tail:.0f} ({(tail / max(head, 1e-9) - 1) * 100:+.0f}%)")
    print(f"图片已保存: {os.path.join(OUT, 'ga_evolution.png')}")


if __name__ == '__main__':
    main()
