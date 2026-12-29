"""Draws the four panels of Figure 3 from fig3.json (written by fig3.py)."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open('fig3.json'))
ALG = [('exp', 'Exponential Penalty', 'o', 'blue'), ('norm', 'Norm Penalty', 's', 'green'), ('wobi', 'Wo-Bi', 'D', 'orange')]
GT = ['Random', 'Clustered', 'Path', 'Circulant']
for dn in R:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for j, (k, name, mk, col) in enumerate(ALG):
        ax.scatter([i + (j - 1) * 0.1 for i in range(4)], [R[dn][g][k]['median'] for g in GT], marker=mk, color=col, s=110, label=name, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(GT); ax.set_ylim(0, 50); ax.set_xlabel('Graph Type'); ax.set_ylabel('Trace Inverse')
    ax.set_title(f'{dn} Distribution', fontsize=13); ax.grid(True)
    if dn == 'Uniform': ax.legend(title='Algorithms', loc='upper left', fontsize=9)
    fig.tight_layout(); fig.savefig(f'{dn}_rerun.png', dpi=200); plt.close(fig)
print("ok")
