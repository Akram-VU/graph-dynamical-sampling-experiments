"""Figure 4 of the paper, recomputed with the code of Section 3.3.4.
Top: median trace inverse and median CPU time, 100 test problems, 15 nodes (45 edges) and 20 nodes (50 edges),
     dim PW = 5, s = 6. Brute force, Wo-Bi (one random initialization), exponential penalty, norm penalty.
Bottom: CPU time of the brute force algorithm for 15 to 35 nodes (dim PW = 5, s = 6, 3d edges), median of 10 problems."""
import os, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from dsg import *
SEED = 20261227
clock = time.perf_counter

def problem(d, m, s, n_edges, rng):
    P = Problem.__new__(Problem); P.d, P.m, P.s = d, m, s
    _, Phi = random_connected_graph(d, n_edges, rng)
    lam = rng.uniform(0, 1, size=d)
    P.lam = np.sort(lam)[:m]; P.Bm = Phi[:, :m]
    P.K = 1.0 / (1.0 - np.outer(P.lam, P.lam)); P.Cv = P.K[None] * np.einsum('vi,vj->vij', P.Bm, P.Bm)
    return P

top = {}
for d, n_edges in [(15, 45), (20, 50)]:
    rec = {k: {'f': [], 't': []} for k in ['brute', 'wobi', 'exp', 'norm']}
    for i in range(100):
        rng = np.random.default_rng([SEED, d, i]); P = problem(d, 5, 6, n_edges, rng)
        t0 = clock(); fb, _ = brute_force(P); rec['brute']['t'].append(clock() - t0); rec['brute']['f'].append(fb)
        t0 = clock(); x0 = random_init(P, rng); _, fw, _ = wobi(P, x0); rec['wobi']['t'].append(clock() - t0); rec['wobi']['f'].append(fw)
        t0 = clock(); xb = round_to_binary(exp_penalty(P), 6); rec['exp']['t'].append(clock() - t0); rec['exp']['f'].append(P.f(xb))
        t0 = clock(); xn, _ = norm_penalty(P); xb = round_to_binary(xn, 6); rec['norm']['t'].append(clock() - t0); rec['norm']['f'].append(P.f(xb))
        for k in ['wobi', 'exp', 'norm']: assert rec[k]['f'][-1] >= fb * (1 - 1e-9)
    top[d] = {k: dict(f_median=float(np.median(v['f'])), t_median=float(np.median(v['t'])),
                      hit=float(np.mean(np.array(v['f']) <= np.array(rec['brute']['f']) * (1 + 1e-9))),
                      f_max_ratio=float((np.array(v['f']) / np.array(rec['brute']['f'])).max())) for k, v in rec.items()}
    print(d, json.dumps(top[d], indent=0), flush=True)

bottom = {}
for d in [15, 20, 25, 30, 35]:
    ts = []
    for i in range(10):
        rng = np.random.default_rng([SEED, 1000 + d, i]); P = problem(d, 5, 6, 3 * d, rng)
        t0 = clock(); brute_force(P); ts.append(clock() - t0)
    bottom[d] = float(np.median(ts)); print("brute force", d, bottom[d], flush=True)
json.dump({'top': top, 'bottom': bottom}, open('fig4.json', 'w'), indent=1)
