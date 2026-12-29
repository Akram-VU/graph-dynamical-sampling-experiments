"""Figures 5 and 6 of the paper, recomputed on common test problems (averages of 100 tests;
as in the paper, averages larger than 100 are not shown)."""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = [15, 30, 45, 60, 75, 100]
STYLE = {15: ('o', 'blue'), 30: ('s', 'green'), 45: ('D', 'orange'), 60: ('^', 'purple'), 75: ('v', 'red'), 100: ('P', 'brown')}
LABEL = {'exp': 'Exponential Penalty', 'norm': 'Norm Penalty', 'wobi': 'Wo-Bi Greedy', 'relax': 'Convex Relax', 'greedy': 'Greedy'}

def load(d):
    files = sorted(glob.glob(f"res_d{d}_*.npz"), key=lambda s: int(s.split('_')[2]))
    zs = [np.load(f) for f in files]
    return {k: np.concatenate([q[k] for q in zs]) for k in zs[0].files if k not in ('d', 'm', 's', 'Cv')}
Z = {d: load(d) for d in SIZES}

def panel(fname, order, get, title, ylabel, ylim, cut=None, loc='upper left'):
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for d in SIZES:
        mk, col = STYLE[d]
        xs, ys = [], []
        for j, k in enumerate(order):
            v = float(np.mean(get(Z[d], k)))
            if cut is None or v <= cut: xs.append(j); ys.append(v)
        ax.scatter(xs, ys, marker=mk, color=col, s=110, label=f"{d} Nodes", zorder=3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([LABEL[k] for k in order], fontsize=11)
    ax.set_xlim(-0.2, len(order) - 0.8)
    ax.set_xlabel("Algorithm", fontsize=11); ax.set_ylabel(ylabel, fontsize=11); ax.set_title(title, fontsize=14)
    ax.set_ylim(*ylim); ax.grid(True); ax.legend(loc=loc, fontsize=11)
    fig.tight_layout(); fig.savefig(fname, dpi=200); plt.close(fig)

before = lambda z, k: z['rand_f'][:, 0] if k == 'wobi' else z[k + '_f']
after = lambda z, k: z[k + '_fw']
tbefore = lambda z, k: z['rand_t'][:, 0] if k == 'wobi' else z[k + '_t']
order5 = ['exp', 'norm', 'wobi', 'relax', 'greedy']; order4 = ['exp', 'norm', 'relax', 'greedy']
panel("Accuracy_rerun.png", order5, before, "Comparative Accuracy of Algorithms", "Trace Inverse", (0, 101), cut=100)
panel("Time_rerun.png", order5, tbefore, "Comparative Time of Algorithms", "CPU Time (s)", (0, 0.35), loc='upper right')
panel("Acc_after_wobi_rerun.png", order4, after, "Accuracy of Algorithms Combined with Wo-Bi", "Trace Inverse", (0, 101), cut=100)
for d in SIZES:
    print(d, "before:", {k: round(float(np.mean(before(Z[d], k))), 2) for k in order5})
    print(d, "after: ", {k: round(float(np.mean(after(Z[d], k))), 2) for k in order4})
    print(d, "time:  ", {k: round(float(np.mean(tbefore(Z[d], k))), 4) for k in order5})
    assert all(np.all(after(Z[d], k) <= before(Z[d], k) * (1 + 1e-9)) for k in order4)
