"""Figure 3 of the paper, recomputed with the code of Section 3.3.4.
45 nodes, dim PW = 10, s = 12. Four eigenvalue distributions and four graph types, 100 test problems each.
Exponential penalty and norm penalty (rounded, without Wo-Bi) and Wo-Bi (one random initialization). Medians."""
import os, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from dsg import *
SEED = 20261227; d, m, s, NT = 45, 10, 12, 100

def laplacian(Adj): return np.diag(Adj.sum(1)) - Adj
def g_random(rng):
    return random_connected_graph(d, 3 * d, rng)[0]                      # CHOICE: 3d edges, as in Section 3.3.4
def g_clustered(rng):
    """Complete graphs with 38 and 7 nodes, two random edges removed from each, joined by two random edges."""
    Adj = np.zeros((d, d)); Adj[:38, :38] = 1; Adj[38:, 38:] = 1; np.fill_diagonal(Adj, 0)
    for lo, hi in [(0, 38), (38, 45)]:
        n = hi - lo; iu = np.triu_indices(n, 1)
        for e in rng.choice(len(iu[0]), 2, replace=False):
            a, b = lo + iu[0][e], lo + iu[1][e]; Adj[a, b] = Adj[b, a] = 0
    pairs = [(a, b) for a in range(38) for b in range(38, 45)]
    for e in rng.choice(len(pairs), 2, replace=False):
        a, b = pairs[e]; Adj[a, b] = Adj[b, a] = 1
    return laplacian(Adj)
def g_path(rng):
    Adj = np.zeros((d, d)); i = np.arange(d - 1); Adj[i, i + 1] = Adj[i + 1, i] = 1
    return laplacian(Adj)
def g_circulant(rng):
    Adj = np.zeros((d, d)); i = np.arange(d); Adj[i, (i + 1) % d] = Adj[(i + 1) % d, i] = 1   # CHOICE: the cycle graph
    return laplacian(Adj)
GRAPHS = {'Random': g_random, 'Clustered': g_clustered, 'Path': g_path, 'Circulant': g_circulant}
DISTS = {'Uniform': lambda rng: rng.uniform(0, 1, d), 'Triangular': lambda rng: rng.triangular(0, 0.5, 1, d),
         'Beta': lambda rng: rng.beta(0.5, 0.5, d), 'Exponential': lambda rng: rng.exponential(1.0, d)}

def problem(Lap, lam):
    w, Phi = np.linalg.eigh(Lap); assert w[1] > 1e-9          # connected
    P = Problem.__new__(Problem); P.d, P.m, P.s = d, m, s
    P.lam = np.sort(lam)[:m]; P.Bm = Phi[:, :m]               # CHOICE: eigenvalues of A increase with the graph frequency
    assert P.lam.max() < 1                                    # needed for formula (8)
    P.K = 1.0 / (1.0 - np.outer(P.lam, P.lam)); P.Cv = P.K[None] * np.einsum('vi,vj->vij', P.Bm, P.Bm)
    return P

if __name__ == "__main__":
    out = {}
    for di, (dn, draw) in enumerate(DISTS.items()):
        out[dn] = {}
        for gi, (gn, gen) in enumerate(GRAPHS.items()):
            f = {'exp': [], 'norm': [], 'wobi': []}
            for i in range(NT):
                rng = np.random.default_rng([SEED, di, gi, i]); P = problem(gen(rng), draw(rng))
                f['exp'].append(P.f(round_to_binary(exp_penalty(P), s)))
                f['norm'].append(P.f(round_to_binary(norm_penalty(P)[0], s)))
                f['wobi'].append(wobi(P, random_init(P, rng))[1])
            out[dn][gn] = {k: dict(median=float(np.median(v)), mean=float(np.mean(v)), n_over_100=int(np.sum(np.array(v) > 100)),
                                   q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75))) for k, v in f.items()}
            print(dn, gn, {k: (round(v['median'], 2), v['n_over_100']) for k, v in out[dn][gn].items()}, flush=True)
    json.dump(out, open('fig3.json', 'w'), indent=1)
