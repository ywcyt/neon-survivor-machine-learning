"""项目 C 分析脚本：训练曲线 + 随机基线 vs 训练 AI 评估对比。

用法：
    python rl_analysis.py

输入：
    outputs/rl_training_curve.csv   训练曲线（train_rl.js 输出）
    outputs/rl_eval.csv             评估对比（同一批种子，random vs trained）

输出：
    outputs/rl_training_curve.png   训练曲线（总奖励 / 存活时间 + 滑动平均）
    outputs/rl_eval_compare.png     评估对比柱状图（平均存活时间 / 平均分数）
"""

import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')


def rolling_mean(s, w=50):
    return s.rolling(w, min_periods=1).mean()


def main():
    curve_path = os.path.join(OUT, 'rl_training_curve.csv')
    eval_path = os.path.join(OUT, 'rl_eval.csv')

    curve = pd.read_csv(curve_path)
    ev = pd.read_csv(eval_path)

    # ---------- 图 1：训练曲线 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(curve['ep'], curve['reward'], alpha=0.25, lw=0.7, color='#3b82f6', label='per-episode reward')
    ax.plot(curve['ep'], rolling_mean(curve['reward']), color='#1d4ed8', lw=2,
            label=f"rolling mean (window={50})")
    ax.set_xlabel('episode')
    ax.set_ylabel('total reward')
    ax.set_title('Q-Learning: Episode Reward')
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(curve['ep'], curve['time'], alpha=0.25, lw=0.7, color='#10b981', label='survival time (s)')
    ax.plot(curve['ep'], rolling_mean(curve['time']), color='#047857', lw=2,
            label='rolling mean (window=50)')
    ax.set_xlabel('episode')
    ax.set_ylabel('survival time (s)')
    ax.set_title('Q-Learning: Survival Time')
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle('Project C · Q-Learning Dodge Training', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, 'rl_training_curve.png'), dpi=130)
    plt.close(fig)

    # ---------- 图 2：评估对比 ----------
    g = ev.groupby('mode')
    stats = {}
    for mode, grp in g:
        stats[mode] = {
            'time_mean': grp['time'].mean(),
            'time_sem': grp['time'].std(ddof=1) / np.sqrt(len(grp)),
            'score_mean': grp['score'].mean(),
            'score_sem': grp['score'].std(ddof=1) / np.sqrt(len(grp)),
            'time_med': grp['time'].median(),
            'score_med': grp['score'].median(),
            'n': len(grp),
        }

    order = ['random', 'trained']
    colors = {'random': '#94a3b8', 'trained': '#f59e0b'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    times = [stats[m]['time_mean'] for m in order]
    errs = [stats[m]['time_sem'] for m in order]
    bars = ax.bar(order, times, yerr=errs, capsize=8, color=[colors[m] for m in order], alpha=0.9)
    for b, m in zip(bars, order):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(errs) * 0.2,
                f"{stats[m]['time_mean']:.1f}s", ha='center', fontsize=12)
    ax.set_ylabel('avg survival time (s)')
    ax.set_title('Eval: Survival Time (same 30 seeds)')
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1]
    scores = [stats[m]['score_mean'] for m in order]
    serrs = [stats[m]['score_sem'] for m in order]
    bars = ax.bar(order, scores, yerr=serrs, capsize=8, color=[colors[m] for m in order], alpha=0.9)
    for b, m in zip(bars, order):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(serrs) * 0.2,
                f"{stats[m]['score_mean']:.0f}", ha='center', fontsize=12)
    ax.set_ylabel('avg score')
    ax.set_title('Eval: Score (same 30 seeds)')
    ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Project C · Random Baseline vs Trained Q-Learning', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, 'rl_eval_compare.png'), dpi=130)
    plt.close(fig)

    # ---------- 控制台摘要 ----------
    print('=== 评估摘要（同一批种子，各 30 局） ===')
    print(f"{'mode':<9}{'n':<5}{'time(mean)':<12}{'time(med)':<12}{'score(mean)':<12}{'score(med)':<12}")
    for m in order:
        s = stats[m]
        print(f"{m:<9}{s['n']:<5}{s['time_mean']:<12.1f}{s['time_med']:<12.1f}"
              f"{s['score_mean']:<12.0f}{s['score_med']:<12.0f}")
    rt, st = stats['random'], stats['trained']
    print(f"\n存活时间提升: +{st['time_mean'] - rt['time_mean']:.1f}s "
          f"({(st['time_mean'] / rt['time_mean'] - 1) * 100:+.0f}%)")
    print(f"分数提升: +{st['score_mean'] - rt['score_mean']:.0f} "
          f"({(st['score_mean'] / rt['score_mean'] - 1) * 100:+.0f}%)")

    # 训练曲线起点/终点对比
    w = max(20, len(curve) // 20)
    head, tail = curve['reward'].head(w).mean(), curve['reward'].tail(w).mean()
    print(f"\n训练曲线: 前 {w} 局平均奖励 {head:.1f} → 最后 {w} 局平均奖励 {tail:.1f} "
          f"({(tail / max(head, 1e-9) - 1) * 100:+.0f}%)")
    print(f"图片已保存: {os.path.join(OUT, 'rl_training_curve.png')}, "
          f"{os.path.join(OUT, 'rl_eval_compare.png')}")


if __name__ == '__main__':
    main()
