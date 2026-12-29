"""
Sensor selection for dynamical sampling on graphs.
Problem (10) of the paper:  min tr(C_W(x)^{-1})  s.t. sum(x)=s, x binary,
with C_W(x) = sum_v x_v C_(W,{v}),  C_(W,{v}) given by formula (8) (infinitely many time samples).

All choices that the paper does not specify are marked with  # CHOICE.
"""
import itertools, time
import numpy as np
from scipy.optimize import minimize

BIG = 1e30

# ----------------------------------------------------------------------------- test problems
def random_connected_graph(d, n_edges, rng):
    """Graph with d nodes and n_edges edges, drawn uniformly, redrawn until connected.  # CHOICE"""
    iu = np.triu_indices(d, 1)
    while True:
        pick = rng.choice(len(iu[0]), size=n_edges, replace=False)
        Adj = np.zeros((d, d)); Adj[iu[0][pick], iu[1][pick]] = 1; Adj += Adj.T
        Lap = np.diag(Adj.sum(1)) - Adj
        w, Phi = np.linalg.eigh(Lap)
        if w[1] > 1e-9:
            return Lap, Phi

class Problem:
    """d nodes, m = dim PW_k, s sensors. Bm[v,:] = values at node v of the m eigenvectors spanning W."""
    def __init__(self, d, m, s, rng, edges_per_node=3, pairing='ordered'):
        self.d, self.m, self.s = d, m, s
        _, Phi = random_connected_graph(d, edges_per_node * d, rng)       # CHOICE: 3d edges
        lam = rng.uniform(0, 1, size=d)        # eigenvalues of A, uniform on (0,1)
        if pairing == 'ordered':
            # CHOICE: the eigenvalues of A increase with the eigenvalues of the Laplacian.
            # Then W = PW_k is spanned by the m eigenvectors of the Laplacian with the lowest frequencies.
            self.lam = np.sort(lam)[:m]
            self.Bm = Phi[:, :m]               # d x m   (eigh returns the eigenvalues in increasing order)
        else:
            # alternative: eigenvalues of A attached to the Laplacian eigenvectors in random order
            idx = np.argsort(lam)[:m]          # W = PW_k: the m smallest eigenvalues of A (Definition 2)
            self.lam = lam[idx]
            self.Bm = Phi[:, idx]
        self.K = 1.0 / (1.0 - np.outer(self.lam, self.lam))               # formula (8)
        self.Cv = self.K[None] * np.einsum('vi,vj->vij', self.Bm, self.Bm)  # d x m x m

    # ---- objective
    def C(self, x):
        return self.K * (self.Bm.T @ (x[:, None] * self.Bm))
    def f(self, x):
        try:
            Lc = np.linalg.cholesky(self.C(x))
        except np.linalg.LinAlgError:
            return BIG
        Li = np.linalg.inv(Lc)
        val = float(np.sum(Li * Li))
        return val if np.isfinite(val) else BIG
    def f_grad(self, x):
        try:
            Lc = np.linalg.cholesky(self.C(x))
        except np.linalg.LinAlgError:
            return BIG, np.zeros(self.d)
        Li = np.linalg.inv(Lc); Ci = Li.T @ Li
        M = self.K * (Ci @ Ci)
        g = -np.einsum('vi,ij,vj->v', self.Bm, M, self.Bm)
        return float(np.trace(Ci)), g
    def f_batch(self, Cs):
        """tr(C^{-1}) for a stack of matrices; BIG where singular or not positive definite."""
        out = np.full(len(Cs), BIG)
        w = np.linalg.eigvalsh(Cs)
        ok = w[:, 0] > 1e-13 * np.maximum(w[:, -1], 1e-300)
        out[ok] = np.sum(1.0 / w[ok], axis=1)
        return out
    def f_set(self, Om):
        x = np.zeros(self.d); x[list(Om)] = 1
        return self.f(x)

# ----------------------------------------------------------------------------- Algorithm 1 (Wo-Bi)
def wobi(P, x0, max_pass=10000):
    """Worst-Out Best-In, Algorithm 1. Returns x, value, number of passes of the while loop."""
    x = x0.copy().astype(float)
    C = P.C(x); passes = 0
    while passes < max_pass:
        passes += 1
        on = np.flatnonzero(x > 0.5)
        fo = P.f_batch(C[None] - P.Cv[on])
        vo = on[np.argmin(fo)]                       # ties: smallest index
        C1 = C - P.Cv[vo]
        off = np.flatnonzero(x < 0.5); off = np.sort(np.append(off, vo))
        fi = P.f_batch(C1[None] + P.Cv[off])
        vi = off[np.argmin(fi)]
        if vi == vo:                                 # x did not change: stop
            break
        x[vo] = 0; x[vi] = 1; C = C1 + P.Cv[vi]
    return x, P.f(x), passes

def random_init(P, rng):
    x = np.zeros(P.d); x[rng.choice(P.d, P.s, replace=False)] = 1
    return x

def round_to_binary(x, s):
    """Closest binary vector with s ones: keep the s largest entries."""
    y = np.zeros_like(x); y[np.argsort(-x, kind='stable')[:s]] = 1
    return y

# ----------------------------------------------------------------------------- convex solves
def solve_convex(P, extra=None, x0=None, tol=1e-10, maxiter=500):
    """min f(x) + extra(x) over {sum x = s, 0<=x<=1} with SciPy SLSQP.  # CHOICE of solver
    extra(x) returns (value, gradient) of a convex term. Start: uniform vector s/d."""
    d, s = P.d, P.s
    if x0 is None:
        x0 = np.full(d, s / d)
    def fun(x):
        v, g = P.f_grad(x)
        if extra is not None:
            ev, eg = extra(x); v += ev; g = g + eg
        return v, g
    res = minimize(fun, x0, jac=True, method='SLSQP', bounds=[(0, 1)] * d,
                   constraints=[{'type': 'eq', 'fun': lambda x: x.sum() - s, 'jac': lambda x: np.ones(d)}],
                   options={'ftol': tol, 'maxiter': maxiter})
    x = np.clip(res.x, 0, 1)
    return x, res.nit

def lower_bound(P, x):
    """Certified lower bound for (10) and (11) from any feasible x of (11):
    by convexity f(y) >= f(x) + <g, y-x>, and min <g,y> over the feasible set is the sum of the s smallest g_v."""
    v, g = P.f_grad(x)
    return v + np.sort(g)[:P.s].sum() - g @ x

def relaxation(P):
    x, nit = solve_convex(P)
    return x

def norm_penalty(P, lam=None, max_iter=100, tol=1e-6):
    """CCCP for the DC program: x_{n+1} = argmin tr C(x)^{-1} - 2 lam <x, x_n>.  lam = s.  # CHOICE (authors' notes)"""
    if lam is None: lam = P.s
    x = np.full(P.d, P.s / P.d); it = 0
    for it in range(1, max_iter + 1):
        xn = x
        x, _ = solve_convex(P, extra=lambda z: (-2 * lam * (z @ xn), -2 * lam * xn), x0=xn)
        if np.abs(x - xn).max() < tol: break
    return x, it

def exp_penalty(P, delta=0.01):
    """min tr C(x)^{-1} + sum_v exp(-x_v/delta).  delta = 0.01.  # CHOICE (authors' notes)"""
    def extra(z):
        e = np.exp(-z / delta)
        return e.sum(), -e / delta
    x, nit = solve_convex(P, extra=extra)
    return x

def greedy(P, eps=1e-9):
    """Greedy selection of [CPR17]: add, one node at a time, the node that minimizes tr (C + eps I)^{-1}.  # CHOICE of eps"""
    x = np.zeros(P.d); C = eps * np.eye(P.m)
    for _ in range(P.s):
        off = np.flatnonzero(x < 0.5)
        w = np.linalg.eigvalsh(C[None] + P.Cv[off])
        vals = np.sum(1.0 / np.maximum(w, 1e-300), axis=1)
        v = off[np.argmin(vals)]
        x[v] = 1; C = C + P.Cv[v]
    return x

def brute_force(P):
    best = BIG; arg = None
    combos = np.array(list(itertools.combinations(range(P.d), P.s)))
    for i in range(0, len(combos), 20000):
        cc = combos[i:i + 20000]
        Cs = P.Cv[cc].sum(1)
        vals = P.f_batch(Cs)
        j = np.argmin(vals)
        if vals[j] < best: best = vals[j]; arg = cc[j]
    return best, arg
