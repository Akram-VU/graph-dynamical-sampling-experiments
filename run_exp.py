"""Runs all algorithms on common test problems.  usage: run_exp.py d m s first last [n_restarts] [pairing]
Problem number i of size d is generated from the seed (20261223, d, i), so every run sees the same problems.
pairing: 'ordered' (default, the setup of the paper) or 'random' (the variant described in the README)."""
import sys, time, os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from dsg import *
d, m, s, first, last = map(int, sys.argv[1:6]); R = int(sys.argv[6]) if len(sys.argv) > 6 else 100
PAIRING = sys.argv[7] if len(sys.argv) > 7 else 'ordered'
SEED = 20261223
names = ['relax', 'norm', 'exp', 'greedy']
out = {k: [] for k in ['idx', 'lb', 'gap_relax', 'cccp_it', 'rand_f0', 'rand_f', 'rand_pass', 'rand_t', 'Cv', 'brute']}
for nm in names:
    for q in ['f', 't', 'fw', 'passw', 'tw']: out[nm + '_' + q] = []
clock = time.perf_counter
for i in range(first, last):
    rng = np.random.default_rng([SEED, d, i])
    P = Problem(d, m, s, rng, pairing=PAIRING)
    out['idx'].append(i)
    if d <= 30: out['Cv'].append(P.Cv)
    # ---- the four initialization methods, each followed by Wo-Bi
    xs = {}
    t0 = clock(); xr = relaxation(P); xb = round_to_binary(xr, s); t = clock() - t0; xs['relax'] = (xb, t)
    out['lb'].append(lower_bound(P, xr)); out['gap_relax'].append(P.f(xr) - out['lb'][-1])
    t0 = clock(); xn, itn = norm_penalty(P); xb = round_to_binary(xn, s); t = clock() - t0; xs['norm'] = (xb, t); out['cccp_it'].append(itn)
    t0 = clock(); xe = exp_penalty(P); xb = round_to_binary(xe, s); t = clock() - t0; xs['exp'] = (xb, t)
    t0 = clock(); xg = greedy(P); t = clock() - t0; xs['greedy'] = (xg, t)
    for nm in names:
        xb, t = xs[nm]
        out[nm + '_f'].append(P.f(xb)); out[nm + '_t'].append(t)
        t0 = clock(); _, fw, ps = wobi(P, xb); tw = clock() - t0
        out[nm + '_fw'].append(fw); out[nm + '_passw'].append(ps); out[nm + '_tw'].append(tw)
    # ---- Wo-Bi from R random initializations
    f0s, fs, pss, ts = [], [], [], []
    for r in range(R):
        t0 = clock(); x0 = random_init(P, rng); _, fw, ps = wobi(P, x0); tt = clock() - t0
        f0s.append(P.f(x0)); fs.append(fw); pss.append(ps); ts.append(tt)
    out['rand_f0'].append(f0s); out['rand_f'].append(fs); out['rand_pass'].append(pss); out['rand_t'].append(ts)
    out['brute'].append(brute_force(P)[0] if d <= 20 else np.nan)
    print(d, i, flush=True)
np.savez(f"res_d{d}_{first}_{last}.npz", **{k: np.array(v) for k, v in out.items()}, d=d, m=m, s=s)
print("done", d, first, last)
