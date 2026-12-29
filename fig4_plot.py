"""Draws the two panels of Figure 4 from fig4.json (written by fig4.py)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = json.load(open('fig4.json'))
col = {'15': 'blue', '20': 'orange'}; mk = {'brute': 'o', 'wobi': 's', 'exp': 'D', 'norm': '^'}
name = {'brute': 'Brute Force', 'wobi': 'Wo-Bi', 'exp': 'Exponential Penalty', 'norm': 'Norm Penalty'}
fig, ax = plt.subplots(figsize=(7, 5.4))
for d in ['15', '20']:
    for k in ['brute', 'wobi', 'exp', 'norm']:
        ax.scatter(R['top'][d][k]['t_median'], R['top'][d][k]['f_median'], marker=mk[k], color=col[d], s=130, zorder=3)
ax.set_xscale('log'); ax.set_xlabel('CPU Time (s)', fontsize=11); ax.set_ylabel('Trace Inverse', fontsize=11)
ax.set_title('Accuracy Test Results for Graphs with 15 and 20 Nodes', fontsize=13); ax.grid(True, which='both', alpha=0.5)
h = [Line2D([0], [0], color='blue', lw=2, label='Graph 15 nodes'), Line2D([0], [0], color='orange', lw=2, label='Graph 20 nodes')]
h += [Line2D([0], [0], marker=mk[k], color='black', lw=0, markersize=9, label=name[k]) for k in ['brute', 'wobi', 'exp', 'norm']]
ax.legend(handles=h, title='Legend', loc='center right', fontsize=10)
fig.tight_layout(); fig.savefig('Acc_small_graphs_rerun.png', dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5.4))
ds = sorted(int(k) for k in R['bottom'])
ax.plot(ds, [R['bottom'][str(d)] for d in ds], '-o', color='blue', markersize=9, label='CPU Time')
ax.set_xticks(ds); ax.set_xlabel('Graph Size (Number of Nodes)', fontsize=11); ax.set_ylabel('CPU Time (s)', fontsize=11)
ax.set_title('CPU Time vs. Graph Size', fontsize=13); ax.grid(True); ax.legend(loc='upper left', fontsize=10)
fig.tight_layout(); fig.savefig('Brute_force_time_rerun.png', dpi=200); plt.close(fig)
print({d: {k: (round(v['f_median'], 2), round(1000 * v['t_median'], 1)) for k, v in R['top'][d].items()} for d in R['top']}, R['bottom'])
