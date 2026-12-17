"""Draw the paired evaluation results and training diagnostics from checked receipts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'outputs/step_6_summary/v76_checks'
OUT = ROOT / 'docs/figures/v76_results.png'
INK, MUTED, BLUE, TEAL, CORAL = '#152e46', '#48617b', '#285eae', '#008174', '#c85837'


def read(file):
    return json.loads((D / file).read_text())


def main():
    plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK SC', 'DejaVu Sans'],
                         'font.size': 11, 'text.color': INK, 'axes.titlecolor': INK,
                         'axes.unicode_minus': False, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'axes.labelcolor': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.spines.bottom': False})
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.1))
    fig.subplots_adjust(left=.108, right=.954, bottom=.132, top=.817, hspace=.61, wspace=.30)
    fig.text(.042, .934, 'V7.6g  |  两个检查点均超过目标，续训后回答更长', size=21, weight='bold')
    fig.text(.043, .886, 'Qwen3-4B  ·  Qwen3.5-35B-A3B     /     单张 H200     /     无 SFT     /     生成上限 16K     /     学习率 0.000001', color=MUTED)
    for ax, title in zip(axes.flat, [
        'A    相对 vanilla 的等权均分差与 95% 区间',
        'B    AIME25 的结束状态，每组共 120 条',
        'C    V7.6g 训练回答中额外生成的 </think>',
        'D    V7.6g 参与更新的 token 构成',
    ], strict=True):
        ax.set_title(title, loc='left', pad=15, size=14, weight='bold')
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
    a,b,c,d = axes.flat
    a.grid(axis='x', color='#e3eaf1')
    a.axvline(5, ls='--', color=CORAL, lw=1.4)
    a.set(yticks=[3,2,1,0], yticklabels=['24 步  原判','24 步  严格','32 步  原判','32 步  严格'],
          ylim=(-.6,3.6), xlim=(0,26), xticks=[0,5,10,15,20,25])
    a.set_xlabel('等权均分差（pp）    虚线为 +5 pp 目标')
    labels, bars = [], []
    for j, step in enumerate([24,32]):
        scores = read(f'answer_audit{step}.json')['comparisons']
        for idx,(rule,col) in enumerate([('official', BLUE),('normal_last_box', TEAL)]):
            metric = scores[rule]['comparisons']['v76g']
            v = metric['delta_pp']
            lo,hi = metric['ci95_pp']
            y = 3 - 2*j - idx
            a.errorbar(v, y, xerr=[[v-lo],[hi-v]], fmt='o', ms=8, color=col, lw=2.3, capsize=5)
            a.text(hi+.6, y, f'+{v:.2f}', color=col, weight='bold', va='center')
        for m in ['vanilla', 'v76g']:
            labels.append(f'{step} 步  ' + ('vanilla' if m=='vanilla' else 'V7.6g'))
            reason = read(f'benchmarks{step}.json')['benchmarks'][m]['AIME2025']['stops']
            bars.append([reason[k] for k in ['stop','length','repeat']])
    b.set(xlim=(0,120), xticks=[],yticks=[3,2,1,0],yticklabels=labels,ylim=(-.6,3.6))
    for ax, matrix, cols, keys, fmt in [
        (b,np.array(bars),[TEAL,CORAL,MUTED],['正常','触顶','复读'],lambda x:f'{x:.0f}'),
        (d,None,[TEAL,BLUE],['正答强化','错答纠正'],lambda x:f'{x:.1f}%'),
    ]:
        if matrix is None:
            raw = read('formal_training_32.json')['routing']
            sizes = np.array([[m['positive_tokens'],m['negative_tokens']] for m in raw]).reshape(4,8,2).sum(1)
            matrix = sizes / sizes.sum(1,keepdims=True)*100
            ax.set(xlim=(0,100),xticks=[],yticks=[3,2,1,0],
                   yticklabels=['1–8 步','9–16 步','17–24 步','25–32 步'],ylim=(-.6,3.6))
        offset = np.zeros(4)
        for values,colour,label in zip(matrix.T,cols,keys,strict=True):
            ax.barh([3,2,1,0],values,.64,left=offset,color=colour,label=label)
            for row,n in enumerate(values):
                ax.text(offset[row]+n/2,3-row,fmt(n),va='center',ha='center',color='white',weight='bold',size=10)
            offset+=values
        ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,0),frameon=False)
    rows = read('modes.json')['training']['v76g']
    c.grid(axis='y', color='#e3eaf1')
    c.axvspan(24.5,32.5,color='#f0f5f9')
    for k,col,lab in [('any_close',BLUE,'任意位置'),('first',CORAL,'首个 token')]:
        c.plot(range(1,33),[100*r[k]/r['n'] for r in rows],color=col,marker='o',lw=2.3,ms=4,label=lab)
    c.set(xlim=(.5,32.5),xticks=[1,8,16,20,24,28,32],ylim=(-3,105),yticks=[0,25,50,75,100])
    c.yaxis.set_major_formatter(PercentFormatter())
    c.legend(loc='upper left',frameon=False)
    c.set_xlabel('训练步骤，每步生成 128 条')
    fig.text(.042,.034,'等权均分取 MATH-500 ×1 和 AIME25 avg@4 的平均。区间按题配对重采样，不含重训方差。严格口径要求正常结束且最后答案框正确。',size=10,color=MUTED)
    fig.savefig(OUT,dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    main()
