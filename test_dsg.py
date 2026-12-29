import numpy as np, time
from dsg import *
rng = np.random.default_rng(1)
# 1. gradient check
P = Problem(15, 4, 6, rng)
x = rng.uniform(0.2, 0.8, 15); v, g = P.f_grad(x); h = 1e-6
num = np.array([(P.f(x + h*np.eye(15)[i]) - P.f(x - h*np.eye(15)[i]))/(2*h) for i in range(15)])
print("grad rel err", np.abs(num-g).max()/np.abs(g).max())
# formula (8) against a long finite sum
L=4000; lam=P.lam; Bm=P.Bm; v0=3
Cfin=sum(np.outer(lam**n*Bm[v0], lam**n*Bm[v0]) for n in range(L)); print("formula (8) err", np.abs(Cfin-P.Cv[v0]).max())
# 2. compare with brute force on 30 problems, d=15
cnt = {k:0 for k in ['wobi','relax','norm','exp','greedy','relax+','norm+','exp+','greedy+']}
gaps=[]; mono=True
for t in range(30):
    P = Problem(15, 4, 6, rng); best,_ = brute_force(P)
    x0 = random_init(P, rng); f0=P.f(x0); xw, fw, ps = wobi(P, x0); mono &= fw <= f0*(1+1e-12)
    xr = relaxation(P); lb = lower_bound(P, xr); gaps.append((P.f(xr)-lb)/P.f(xr)); assert lb <= best*(1+1e-9), (lb,best)
    outs = {'wobi': fw, 'relax': P.f(round_to_binary(xr,6))}
    xn,itn = norm_penalty(P); outs['norm']=P.f(round_to_binary(xn,6))
    xe = exp_penalty(P); outs['exp']=P.f(round_to_binary(xe,6))
    xg = greedy(P); outs['greedy']=P.f(xg)
    for nm,xx in [('relax',xr),('norm',xn),('exp',xe),('greedy',xg)]:
        xb = round_to_binary(xx,6); fb=P.f(xb); _,fa,_ = wobi(P,xb); mono &= fa<=fb*(1+1e-12); outs[nm+'+']=fa
    for k in cnt: 
        assert outs[k] >= best*(1-1e-9)
        cnt[k]+= outs[k] <= best*(1+1e-9)
    if t<5: print(round(best,3), round(lb,3), {k: round(v,3) for k,v in outs.items()}, 'cccp it',itn)
print("optimal out of 30:", cnt); print("max relaxation duality gap", max(gaps)); print("Wo-Bi monotone", mono)
