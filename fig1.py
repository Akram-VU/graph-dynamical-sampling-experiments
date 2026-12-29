"""Figure 1 of the paper, recomputed with the code of Section 3.3.4.
Wo-Bi (Algorithm 1) from one random initialization selects 16 nodes; W = PW for the 10 smallest eigenvalues of A.
Left: Minnesota road graph (2642 nodes, from the PyGSP package). Right: a random connected graph with 200 nodes and 400 edges."""
import os, json, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, networkx as nx, pygsp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from dsg import *
SEED = 20261227; m, s = 10, 16

def problem(Lap, rng):
    d = Lap.shape[0]; w, Phi = np.linalg.eigh(Lap); assert w[1] > 1e-9
    P = Problem.__new__(Problem); P.d, P.m, P.s = d, m, s
    P.lam = np.sort(rng.uniform(0, 1, d))[:m]; P.Bm = Phi[:, :m]
    P.K = 1.0 / (1.0 - np.outer(P.lam, P.lam)); P.Cv = P.K[None] * np.einsum('vi,vj->vij', P.Bm, P.Bm)
    return P

def select(P, rng, restarts=10):
    x0 = random_init(P, rng); x, f, passes = wobi(P, x0)
    others = [wobi(P, random_init(P, rng))[1] for _ in range(restarts)]      # only to check the first run
    return x, f, passes, P.f(x0), others

def draw(Adj, pos, x, fname, node=8, sel=70, lw=0.8, figsize=(6.5, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    iu = np.argwhere(np.triu(Adj, 1) > 0)
    for a, b in iu: ax.plot([pos[a, 0], pos[b, 0]], [pos[a, 1], pos[b, 1]], color='black', lw=lw, zorder=1)
    off = x < 0.5
    ax.scatter(pos[off, 0], pos[off, 1], s=node, color='blue', zorder=2)
    ax.scatter(pos[~off, 0], pos[~off, 1], s=sel, color='red', zorder=3)
    ax.set_axis_off(); ax.set_aspect('equal'); fig.tight_layout(pad=0.1); fig.savefig(fname, dpi=200); plt.close(fig)

info = {}
# ---- Minnesota
rng = np.random.default_rng([SEED, 1])
G = pygsp.graphs.Minnesota(); Adj = (G.W.toarray() > 0).astype(float)
P = problem(np.diag(Adj.sum(1)) - Adj, rng); x, f, passes, f0, others = select(P, rng)
deg = Adj.sum(1)
info['minnesota'] = dict(d=P.d, edges=int(Adj.sum() / 2), f=f, f_init=f0, passes=passes, restarts_min=min(others), restarts_max=max(others),
                         mean_degree=float(deg.mean()), mean_degree_selected=float(deg[x > 0.5].mean()), degrees_selected=sorted(int(v) for v in deg[x > 0.5]))
draw(Adj, G.coords, x, 'Minnesota_rerun.png', node=6, sel=70, lw=0.9)
print(json.dumps(info['minnesota']), flush=True)
# ---- random connected graph
rng = np.random.default_rng([SEED, 2]); d = 200
Lap, _ = random_connected_graph(d, 2 * d, rng); Adj = (-(Lap - np.diag(np.diag(Lap))) > 0).astype(float)
P = problem(Lap, rng); x, f, passes, f0, others = select(P, rng)
deg = Adj.sum(1)
info['random'] = dict(d=d, edges=int(Adj.sum() / 2), f=f, f_init=f0, passes=passes, restarts_min=min(others), restarts_max=max(others),
                      mean_degree=float(deg.mean()), mean_degree_selected=float(deg[x > 0.5].mean()), degrees_selected=sorted(int(v) for v in deg[x > 0.5]))
pos = nx.spring_layout(nx.from_numpy_array(Adj), seed=3, iterations=300)
draw(Adj, np.array([pos[i] for i in range(d)]), x, 'Random_graph_rerun.png', node=45, sel=80, lw=0.8)
print(json.dumps(info['random']), flush=True)
json.dump(info, open('fig1.json', 'w'), indent=1)
