import json
S=json.load(open('summary.json')); D=['15','30','45','60','75','100','200']
def row(label, f, fmt): return label+" & "+" & ".join(fmt.format(f(S[d])) for d in D)+r" \\"
hdr=r"Number of nodes & "+" & ".join(D)+r" \\"
t1=[hdr,r"\midrule",
 row(r"Runs that reach the best value (\%)", lambda s:100*s['rand_hit'], "{:.0f}"),
 row(r"Runs within 5\% of the best value (\%)", lambda s:100*s['rand_within5'], "{:.0f}"),
 row(r"Largest output divided by the best value", lambda s:s['rand_ratio_max'], "{:.2f}"),
 row(r"Passes of the while loop (median)", lambda s:s['cost']['random']['passes_median'], "{:.0f}"),
 row(r"CPU time in ms (median)", lambda s:1000*s['cost']['random']['t_median'], "{:.1f}")]
t2=[hdr,r"\midrule",
 row(r"Convex relaxation", lambda s:1000*s['cost']['relax']['t_init_median'], "{:.1f}"),
 row(r"\quad Wo-Bi after it", lambda s:1000*s['cost']['relax']['t_median'], "{:.1f}"),
 row(r"Norm penalty", lambda s:1000*s['cost']['norm']['t_init_median'], "{:.1f}"),
 row(r"\quad Wo-Bi after it", lambda s:1000*s['cost']['norm']['t_median'], "{:.1f}"),
 row(r"Exponential penalty", lambda s:1000*s['cost']['exp']['t_init_median'], "{:.1f}"),
 row(r"\quad Wo-Bi after it", lambda s:1000*s['cost']['exp']['t_median'], "{:.1f}")]
t3=[hdr,r"\midrule",r"\multicolumn{8}{l}{\emph{Tests in which the best value is reached (\%)}}\\",
 row(r"Convex relaxation and Wo-Bi", lambda s:100*s['relax+']['hit'], "{:.0f}"),
 row(r"Norm penalty and Wo-Bi", lambda s:100*s['norm+']['hit'], "{:.0f}"),
 row(r"Exponential penalty and Wo-Bi", lambda s:100*s['exp+']['hit'], "{:.0f}"),
 row(r"Wo-Bi restarted for the same CPU time", lambda s:100*s['equal_time_exp']['restart_hit'], "{:.0f}"),
 r"\midrule",r"\multicolumn{8}{l}{\emph{Median gap to the lower bound (\%)}}\\",
 row(r"Convex relaxation and Wo-Bi", lambda s:100*s['relax+']['gap_lb_median'], "{:.1f}"),
 row(r"Norm penalty and Wo-Bi", lambda s:100*s['norm+']['gap_lb_median'], "{:.1f}"),
 row(r"Exponential penalty and Wo-Bi", lambda s:100*s['exp+']['gap_lb_median'], "{:.1f}"),
 row(r"Greedy \cite{CPR17} and Wo-Bi", lambda s:100*s['greedy+']['gap_lb_median'], "{:.1f}"),
 row(r"Wo-Bi, one random initialization", lambda s:100*s['wobi']['gap_lb_median'], "{:.1f}"),
 row(r"Greedy \cite{CPR17}", lambda s:100*s['greedy']['gap_lb_median'], "{:.1f}")]
open('t1.tex','w').write("\n".join(t1)+"\n"); open('t2.tex','w').write("\n".join(t2)+"\n"); open('t3.tex','w').write("\n".join(t3)+"\n")
print("\n".join(t1)); print(); print("\n".join(t2)); print(); print("\n".join(t3))
# numbers quoted in the text
print("\nrestarts in same time as exp+WoBi (median):",[S[d]['equal_time_exp']['restarts_median'] for d in D])
print("restart better / tie / exp better %:",[(round(100*S[d]['equal_time_exp']['restart_better']),round(100*S[d]['equal_time_exp']['tie']),round(100*S[d]['equal_time_exp']['penalty_better'])) for d in D])
print("exp time / relax time:",[round(S[d]['cost']['exp']['t_init_median']/S[d]['cost']['relax']['t_init_median'],2) for d in D])
print("WoBi time / init time %:",{k:[round(100*S[d]['cost'][k]['t_median']/S[d]['cost'][k]['t_init_median'],1) for d in D] for k in ['relax','norm','exp']})
print("passes median after:",{k:[S[d]['cost'][k]['passes_median'] for d in D] for k in ['relax','norm','exp','greedy']}, "max:",{k:max(S[d]['cost'][k]['passes_max'] for d in D) for k in ['relax','norm','exp']}, 'random max', max(S[d]['cost']['random']['passes_max'] for d in D))
print(">100:",{k:[S[d][k]['n_over_100'] for d in D] for k in ['relax','norm','exp','greedy','wobi']})
print("best gap to LB:",[round(100*S[d]['best_gap_lb_median'],1) for d in D])
print("max ratio after wobi:",{k:max(S[d][k]['ratio_best_max'] for d in D) for k in ['relax+','norm+','exp+']})
print("single wobi time ms:",[round(1000*S[d]['wobi']['t_median'],1) for d in D])
