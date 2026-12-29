"""Reads the result files and prints the tables used in the paper."""
import glob, json, sys
import numpy as np

SIZES = [int(a) for a in sys.argv[1:]] or [15, 30, 45, 60, 75, 100, 200]
TOL = 1e-9
names = ['relax', 'norm', 'exp', 'greedy']

def load(d):
    files = sorted(glob.glob(f"res_d{d}_*.npz"), key=lambda s: int(s.split('_')[2]))
    zs = [np.load(f) for f in files]
    keys = [k for k in zs[0].files if k not in ('d', 'm', 's', 'Cv')]
    z = {k: np.concatenate([q[k] for q in zs]) for k in keys}
    z['m'] = int(zs[0]['m']); z['s'] = int(zs[0]['s'])
    if d == 30:
        z['brute'] = np.loadtxt('brute30.txt')[:, 1]
    return z

summary = {}
for d in SIZES:
    z = load(d); n = len(z['lb']); R = z['rand_f'].shape[1]
    # best value known for each problem: optimum if brute force is available, else best over all runs
    allruns = np.column_stack([z['rand_f']] + [z[nm + '_fw'] for nm in names] + [z[nm + '_f'] for nm in names])
    best = allruns.min(1)
    have_opt = not np.isnan(z['brute']).any()
    if have_opt:
        assert np.all(z['brute'] <= best * (1 + TOL)); best = z['brute']
    assert np.all(z['lb'] <= best * (1 + TOL))
    S = dict(n=n, m=z['m'], s=z['s'], have_opt=bool(have_opt), R=R)
    # monotonicity of Wo-Bi on every run
    S['wobi_never_worse'] = bool(np.all(z['rand_f'] <= z['rand_f0'] * (1 + TOL)) and
                                 all(np.all(z[nm + '_fw'] <= z[nm + '_f'] * (1 + TOL)) for nm in names))
    # ---- (i) sensitivity of Wo-Bi to the random initialization
    ratio = z['rand_f'] / best[:, None]                      # n x R
    S['rand_hit'] = float(np.mean(ratio <= 1 + TOL))         # fraction of runs that reach the best value
    S['rand_within1'] = float(np.mean(ratio <= 1.01))
    S['rand_within5'] = float(np.mean(ratio <= 1.05))
    S['rand_within10'] = float(np.mean(ratio <= 1.10))
    S['rand_ratio_median'] = float(np.median(ratio))
    S['rand_ratio_q90'] = float(np.quantile(ratio, .9))
    S['rand_ratio_max'] = float(ratio.max())
    S['rand_init_ratio_median'] = float(np.median(z['rand_f0'] / best[:, None]))
    S['rand_distinct_values_median'] = float(np.median([len(np.unique(np.round(np.log(r), 9))) for r in ratio]))
    S['rand_spread_median'] = float(np.median(ratio.max(1)))            # worst of the 100 runs, median over problems
    # ---- single run of each algorithm, before and after Wo-Bi
    cols = {'wobi': (z['rand_f'][:, 0], z['rand_t'][:, 0])}
    for nm in names:
        cols[nm] = (z[nm + '_f'], z[nm + '_t'])
        cols[nm + '+'] = (z[nm + '_fw'], z[nm + '_t'] + z[nm + '_tw'])
    for k, (f, t) in cols.items():
        S[k] = dict(mean=float(f.mean()), median=float(np.median(f)), max=float(f.max()),
                    n_over_100=int(np.sum(f > 100)),
                    hit=float(np.mean(f <= best * (1 + TOL))),
                    ratio_best_median=float(np.median(f / best)), ratio_best_max=float((f / best).max()),
                    gap_lb_median=float(np.median(f / z['lb'] - 1)), gap_lb_q90=float(np.quantile(f / z['lb'] - 1, .9)),
                    gap_lb_max=float((f / z['lb'] - 1).max()),
                    t_median=float(np.median(t)), t_mean=float(t.mean()))
    S['best_gap_lb_median'] = float(np.median(best / z['lb'] - 1))
    # ---- (ii) cost of Wo-Bi after each initialization
    S['cost'] = {'random': dict(passes_median=float(np.median(z['rand_pass'])), passes_mean=float(z['rand_pass'].mean()),
                                passes_max=int(z['rand_pass'].max()), t_median=float(np.median(z['rand_t'])))}
    for nm in names:
        S['cost'][nm] = dict(passes_median=float(np.median(z[nm + '_passw'])), passes_mean=float(z[nm + '_passw'].mean()),
                             passes_max=int(z[nm + '_passw'].max()), t_median=float(np.median(z[nm + '_tw'])),
                             t_init_median=float(np.median(z[nm + '_t'])),
                             unchanged=float(np.mean(z[nm + '_passw'] == 1)))
    S['cccp_it_median'] = float(np.median(z['cccp_it']))
    # ---- (iii) exponential penalty + Wo-Bi against random restarts of Wo-Bi in the same time
    for nm in ['exp', 'norm', 'relax']:
        T = z[nm + '_t'] + z[nm + '_tw']
        cum = np.cumsum(z['rand_t'], axis=1)
        k = np.maximum(1, (cum <= T[:, None]).sum(1))                       # restarts that fit in time T (at least one)
        capped = float(np.mean(k >= R))
        fr = np.array([z['rand_f'][i, :k[i]].min() for i in range(n)])
        fe = z[nm + '_fw']
        S['equal_time_' + nm] = dict(restarts_median=float(np.median(k)), capped=capped,
                                     restart_better=float(np.mean(fr < fe * (1 - TOL))),
                                     tie=float(np.mean(np.abs(fr - fe) <= TOL * fe)),
                                     penalty_better=float(np.mean(fe < fr * (1 - TOL))),
                                     restart_hit=float(np.mean(fr <= best * (1 + TOL))), penalty_hit=float(np.mean(fe <= best * (1 + TOL))),
                                     restart_ratio_median=float(np.median(fr / best)), penalty_ratio_median=float(np.median(fe / best)),
                                     restart_ratio_max=float((fr / best).max()), penalty_ratio_max=float((fe / best).max()))
    # how many restarts are needed to match the best value with probability 1/2 (median over problems)
    p = (ratio <= 1 + TOL).mean(1)
    S['p_hit_median'] = float(np.median(p)); S['p_hit_min'] = float(p.min()); S['problems_never_hit'] = int(np.sum(p == 0))
    summary[d] = S

json.dump(summary, open('summary.json', 'w'), indent=1)

def row(label, f):
    print(f"{label:38s}" + "".join(f"{f(summary[d]):>10}" for d in SIZES))
print(f"{'|V|':38s}" + "".join(f"{d:>10}" for d in SIZES))
row("problems", lambda S: S['n']); row("s", lambda S: S['s']); row("dim PW", lambda S: S['m'])
row("optimum known (brute force)", lambda S: S['have_opt']); row("Wo-Bi never worse than init", lambda S: S['wobi_never_worse'])
print("\n(i) Wo-Bi from random initializations (100 per problem)")
row(" init value / best, median", lambda S: f"{S['rand_init_ratio_median']:.2f}")
row(" runs reaching best value %", lambda S: f"{100*S['rand_hit']:.0f}")
row(" runs within 1% of best %", lambda S: f"{100*S['rand_within1']:.0f}")
row(" runs within 5% of best %", lambda S: f"{100*S['rand_within5']:.0f}")
row(" runs within 10% of best %", lambda S: f"{100*S['rand_within10']:.0f}")
row(" value/best median", lambda S: f"{S['rand_ratio_median']:.3f}")
row(" value/best 90th pct", lambda S: f"{S['rand_ratio_q90']:.3f}")
row(" value/best max", lambda S: f"{S['rand_ratio_max']:.2f}")
row(" worst of 100 runs, median", lambda S: f"{S['rand_spread_median']:.3f}")
row(" distinct outputs per problem (med)", lambda S: f"{S['rand_distinct_values_median']:.0f}")
row(" P(hit) per problem median", lambda S: f"{S['p_hit_median']:.2f}")
row(" problems where no run hits best", lambda S: S['problems_never_hit'])
print("\nsingle run: % of problems reaching best value | median gap to lower bound % | median trace inverse | mean | max")
for k in ['wobi', 'relax', 'norm', 'exp', 'greedy', 'relax+', 'norm+', 'exp+', 'greedy+']:
    row(f" {k} hit %", lambda S: f"{100*S[k]['hit']:.0f}")
for k in ['wobi', 'relax', 'norm', 'exp', 'greedy', 'relax+', 'norm+', 'exp+', 'greedy+']:
    row(f" {k} gap to LB % (median)", lambda S: f"{100*S[k]['gap_lb_median']:.1f}")
row(" best known gap to LB % (median)", lambda S: f"{100*S['best_gap_lb_median']:.1f}")
for k in ['wobi', 'relax', 'norm', 'exp', 'greedy', 'relax+', 'norm+', 'exp+', 'greedy+']:
    row(f" {k} median", lambda S: f"{S[k]['median']:.2f}")
for k in ['wobi', 'relax', 'norm', 'exp', 'greedy', 'relax+', 'norm+', 'exp+', 'greedy+']:
    row(f" {k} mean", lambda S: f"{S[k]['mean']:.4g}")
for k in ['wobi', 'relax', 'norm', 'exp', 'greedy', 'relax+', 'norm+', 'exp+', 'greedy+']:
    row(f" {k} max value/best", lambda S: f"{S[k]['ratio_best_max']:.4g}")
print("\n(ii) cost of Wo-Bi after each initialization: passes (median / max), time of Wo-Bi ms, time of initialization ms")
for k in ['random', 'relax', 'norm', 'exp', 'greedy']:
    row(f" {k} passes median", lambda S: f"{S['cost'][k]['passes_median']:.0f}")
    row(f" {k} passes mean", lambda S: f"{S['cost'][k]['passes_mean']:.1f}")
    row(f" {k} passes max", lambda S: f"{S['cost'][k]['passes_max']}")
    row(f" {k} Wo-Bi time ms", lambda S: f"{1000*S['cost'][k]['t_median']:.2f}")
    if k != 'random':
        row(f" {k} init time ms", lambda S: f"{1000*S['cost'][k]['t_init_median']:.1f}")
        row(f" {k} output unchanged by Wo-Bi %", lambda S: f"{100*S['cost'][k]['unchanged']:.0f}")
row(" CCCP iterations median", lambda S: f"{S['cccp_it_median']:.0f}")
for nm in ['exp', 'norm', 'relax']:
    print(f"\n(iii) {nm} + Wo-Bi against random restarts of Wo-Bi in the same time")
    e = 'equal_time_' + nm
    row(" restarts in the same time (median)", lambda S: f"{S[e]['restarts_median']:.0f}")
    row(" problems where cap of 100 reached %", lambda S: f"{100*S[e]['capped']:.0f}")
    row(" restarts better %", lambda S: f"{100*S[e]['restart_better']:.0f}")
    row(" tie %", lambda S: f"{100*S[e]['tie']:.0f}")
    row(" penalty better %", lambda S: f"{100*S[e]['penalty_better']:.0f}")
    row(" restarts reach best %", lambda S: f"{100*S[e]['restart_hit']:.0f}")
    row(" penalty+WoBi reach best %", lambda S: f"{100*S[e]['penalty_hit']:.0f}")
    row(" restarts max value/best", lambda S: f"{S[e]['restart_ratio_max']:.3f}")
    row(" penalty max value/best", lambda S: f"{S[e]['penalty_ratio_max']:.3f}")
