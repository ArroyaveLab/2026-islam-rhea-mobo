# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "joblib>=1.3",
#     "matplotlib>=3.8",
#     "numpy>=1.26",
#     "pandas>=2",
#     "scikit-learn>=1.4",
#     "scipy>=1.11",
# ]
# ///
"""Benchmark of the risk-aware EHVI search against baseline strategies (revision, Section 3.4 and Fig. 14).

The evaluation function is the GP-inferred property table for all 1,716 candidates
(data/predictions.csv), used as a cheap stand-in for the Thermo-Calc / MaterialsFramework
calculations. Settings follow the paper:

- objectives (maximization form): P, YS/10, -CSC, -|misfit|, E/10
- reference point: (0, 15, -3.5, -3.5, 15)
- constraint: Pugh ratio B/G > 2.5 (column "Ductility"); rejected proposals are not counted
- initial design: 50 compositions at equal index spacing; 200 accepted sequential additions (q = 1)

Strategies: EHVI / supply risk (this work), plain EHVI, NSGA-II on the discrete grid,
filter-then-optimize (screen by predicted printability and crack susceptibility, then EI on
yield strength) and random search. GPs are scikit-learn Matern-5/2 ARD models with white noise
(one per objective); EHVI is a Monte-Carlo estimate evaluated over the whole discrete grid,
and hypervolume is computed exactly (WFG).

Each run is saved to <outdir>/<method>_s<seed>.json, so an interrupted benchmark resumes.
A full benchmark (5 strategies x 5 seeds x 200 iterations) takes several hours on a laptop.

Example:
    uv run scripts/baseline_benchmark.py --n-jobs -1
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
METHODS = ["EHVI_risk", "EHVI", "NSGA2", "filter_then_EI", "random"]
LABELS = {
    "EHVI_risk": "EHVI / Risk (this work)",
    "EHVI": "EHVI (no risk term)",
    "NSGA2": "NSGA-II",
    "filter_then_EI": "Filter-then-optimize (EI on YS)",
    "random": "Random search",
}
COLORS = {"EHVI_risk": "#1f4e9c", "EHVI": "#5b9bd5", "NSGA2": "#d9822b", "filter_then_EI": "#7a7a7a", "random": "#b23a48"}

D = pd.read_csv(ROOT / "data" / "predictions.csv")
X = D[["Nb", "Mo", "Ta", "W", "Co", "Hf"]].to_numpy()
Y = np.c_[
    D["Printability"],
    D["Yield Strength"] / 10,
    -D["Crack Susceptibility"],
    -np.abs(D["Lattice Misfit"]),
    D["Young Modulus"] / 10,
]
REF = np.array([0, 15, -3.5, -3.5, 15.0])
FEAS = D["Ductility"].to_numpy() > 2.5
RISK = D["Risk"].to_numpy()
N = len(D)
INIT = np.round(np.linspace(0, N - 1, 50)).astype(int)  # equal index spacing


# ---------------- Pareto filter and exact hypervolume (WFG) ----------------
def pareto(pts):
    pts = pts[np.all(pts > REF, 1)]
    keep = np.ones(len(pts), bool)
    for i in range(len(pts)):
        if keep[i] and np.any(np.all(pts >= pts[i], 1) & np.any(pts > pts[i], 1)):
            keep[i] = False
    return np.unique(pts[keep], axis=0)


def _nds(pts):
    if len(pts) <= 1:
        return pts
    pts = pts[np.argsort(-pts.sum(1))]
    keep = []
    for p in pts:
        if not any(np.all(q >= p) for q in keep):
            keep.append(p)
    return np.array(keep)


def wfg(pts, r):
    """Exact hypervolume for maximization; points assumed to dominate r."""
    if len(pts) == 0:
        return 0.0
    if len(pts) == 1:
        return float(np.prod(pts[0] - r))
    if pts.shape[1] == 2:
        pts = pts[np.argsort(-pts[:, 0])]
        v = 0.0
        ymax = r[1]
        for x, y in pts:
            if y > ymax:
                v += (x - r[0]) * (y - ymax)
                ymax = y
        return v
    pts = pts[np.argsort(-pts[:, -1])]
    v = 0.0
    for k in range(len(pts)):
        v += np.prod(pts[k] - r)
        if k + 1 < len(pts):
            low = _nds(np.minimum(pts[k + 1 :], pts[k]))
            low = low[np.all(low > r, 1)]
            v -= wfg(low, r)
    return v


def hv(Yev):
    return wfg(pareto(Yev), REF)


# ---------------- independent GPs (one per objective) ----------------
class GPs:
    def __init__(self, d_out):
        self.k = [
            ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(6) * 0.3, (1e-2, 1e2), nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-1))
            for _ in range(d_out)
        ]
        self.m = []

    def fit(self, Xt, Yt):
        self.m = []
        for j in range(Yt.shape[1]):
            g = GaussianProcessRegressor(self.k[j], normalize_y=True, n_restarts_optimizer=0, random_state=0).fit(Xt, Yt[:, j])
            self.k[j] = g.kernel_  # warm start next fit
            self.m.append(g)
        return self

    def predict(self, Xc):
        out = [g.predict(Xc, return_std=True) for g in self.m]
        return np.stack([o[0] for o in out], 1), np.stack([o[1] for o in out], 1)


# ---------------- Monte-Carlo EHVI ----------------
def mc_ehvi(mu, sd, Ytrain, rng, n_samples=32, m_points=4096):
    front = pareto(Ytrain)
    up = np.maximum((mu + 3 * sd).max(0), Ytrain.max(0)) + 1e-9
    vol = np.prod(up - REF)
    grid = REF + rng.random((m_points, 5)) * (up - REF)  # integration points
    if len(front):
        domd = np.zeros(m_points, bool)
        for p in front:
            domd |= np.all(grid <= p, 1)
        grid = grid[~domd]  # keep only the non-dominated region
    a = np.zeros(len(mu))
    if len(grid) == 0:
        return a
    opt = mu + 3 * sd  # prune hopeless candidates
    alive = np.ones(len(mu), bool)
    for p in front:
        alive &= ~np.all(opt <= p, 1)
    idx = np.where(alive)[0]
    z = rng.standard_normal((n_samples, 5))
    for c in np.array_split(idx, max(1, len(idx) // 64)):
        y = mu[c, None, :] + sd[c, None, :] * z[None]
        dom = np.ones((len(c), n_samples, len(grid)), bool)
        for k in range(5):
            dom &= y[:, :, None, k] >= grid[None, None, :, k]
        a[c] = dom.sum(2).mean(1) * vol / m_points
    return a


# ---------------- NSGA-II offspring on the discrete grid ----------------
def nd_rank_crowd(F):
    n = len(F)
    rank = np.zeros(n, int)
    rem = np.arange(n)
    r = 0
    while len(rem):
        Fr = F[rem]
        nd = np.array([not np.any(np.all(Fr >= Fr[i], 1) & np.any(Fr > Fr[i], 1)) for i in range(len(rem))])
        rank[rem[nd]] = r
        rem = rem[~nd]
        r += 1
    crowd = np.zeros(n)
    for r in np.unique(rank):
        ids = np.where(rank == r)[0]
        if len(ids) <= 2:
            crowd[ids] = np.inf
            continue
        for k in range(F.shape[1]):
            o = ids[np.argsort(F[ids, k])]
            span = F[o[-1], k] - F[o[0], k] + 1e-12
            crowd[o[0]] = crowd[o[-1]] = np.inf
            crowd[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return rank, crowd


def nsga2_child(ev, cand, rng, pop=50, eta_c=15, eta_m=20):
    F = Y[ev]
    rank, crowd = nd_rank_crowd(F)
    order = np.lexsort((-crowd, rank))[:pop]  # (mu + lambda) survivors

    def tour():
        a, b = rng.choice(order, 2, replace=False)
        return a if (rank[a], -crowd[a]) < (rank[b], -crowd[b]) else b

    p1, p2 = X[ev[tour()], :4], X[ev[tour()], :4]  # free variables Nb, Mo, Ta, W
    u = rng.random(4)  # SBX crossover
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
    c = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2) if rng.random() < 0.9 else p1.copy()
    for k in range(4):  # polynomial mutation
        if rng.random() < 0.25:
            u = rng.random()
            d = (2 * u) ** (1 / (eta_m + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta_m + 1))
            c[k] += d * 0.7
    c = np.clip(c, 0.05, 0.75)
    coh = max((1 - c.sum()) / 2, 0.05)  # Co = Hf
    full = np.r_[c, coh, coh]
    full = full / full.sum()
    return cand[np.argmin(np.linalg.norm(X[cand] - full, axis=1))]  # snap to grid


# ---------------- one optimization run ----------------
def first_feasible(ranked, blocked):
    """Pick the best-ranked feasible candidate; block the infeasible ones ranked above it (Pugh rejections)."""
    ok = ranked[FEAS[ranked]]
    pos = int(np.where(ranked == ok[0])[0][0])
    blocked.update(int(j) for j in ranked[:pos])
    return ok[0], pos


def expected_improvement(gp, ev, pool):
    m, s = gp.fit(X[ev], Y[ev][:, [1]]).predict(X[pool])
    m, s = m[:, 0], s[:, 0] + 1e-9
    best = Y[ev][:, 1].max()
    z = (m - best) / s
    return (m - best) * norm.cdf(z) + s * norm.pdf(z)


def run(method, seed, n_iter, outdir, verbose=False):
    with threadpool_limits(1):  # one thread per run; parallelism comes from joblib
        return _run(method, seed, n_iter, outdir, verbose)


def _run(method, seed, n_iter, outdir, verbose):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    ev, blocked = list(INIT), set()
    hist = [hv(Y[ev])]
    n_rej = 0
    gp = GPs(5)
    if method == "filter_then_EI":
        mu0, _ = GPs(5).fit(X[ev], Y[ev]).predict(X)
        pool = np.where((mu0[:, 0] >= np.median(mu0[:, 0])) & (mu0[:, 2] >= np.median(mu0[:, 2])))[0]
        gys = GPs(1)
    while len(hist) <= n_iter:
        used = set(ev) | blocked
        cand = np.array([i for i in range(N) if i not in used])
        if method in {"EHVI_risk", "EHVI"}:
            mu, sd = gp.fit(X[ev], Y[ev]).predict(X[cand])
            a = mc_ehvi(mu, sd, Y[ev], rng)
            if method == "EHVI_risk":
                a = a / RISK[cand]
            score = a if a.max() > 0 else mu.sum(1)
            pick, pos = first_feasible(cand[np.argsort(-score)], blocked)
            n_rej += pos
        elif method == "random":
            pick = rng.choice(cand)
        elif method == "filter_then_EI":
            c2 = np.array([i for i in pool if i not in used]) if len(pool) else cand
            if len(c2) == 0:
                c2 = cand
            score = expected_improvement(gys, ev, c2)
            pick, pos = first_feasible(c2[np.argsort(-score)], blocked)
            n_rej += pos
        else:  # NSGA2
            pick = nsga2_child(ev, cand, rng)
        if not FEAS[pick]:  # Pugh rejection: not counted
            blocked.add(pick)
            n_rej += 1
            continue
        ev.append(pick)
        hist.append(hv(Y[ev]))
        if verbose and len(hist) % 20 == 1:
            print(
                f"{method} s{seed}: iter {len(hist) - 1}, dHVx100 = {100 * (hist[-1] - hist[0]):.1f}, {time.time() - t0:.0f}s",
                flush=True,
            )
    res = {
        "method": method,
        "seed": seed,
        "hv": hist,
        "evaluated": [int(i) for i in ev],
        "n_rejected": int(n_rej),
        "time_s": time.time() - t0,
    }
    (outdir / f"{method}_s{seed}.json").write_text(json.dumps(res))
    return res


def is_done(path, n_iter):
    return path.exists() and len(json.loads(path.read_text())["hv"]) >= n_iter + 1


def summarize(methods, seeds, n_iter, outdir):
    results = {}
    for m in methods:
        for s in seeds:
            path = outdir / f"{m}_s{s}.json"
            if path.exists():
                h = json.loads(path.read_text())["hv"]
                if len(h) == n_iter + 1:
                    results.setdefault(m, []).append(np.array(h))

    hv0 = hv(Y[INIT])
    hv_max = hv(Y[np.r_[INIT, np.where(FEAS)[0]]])  # all feasible candidates evaluated
    gain_max = 100 * (hv_max - hv0)

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=200)
    rows = []
    for m in [m for m in methods if m in results]:
        H = 100 * (np.stack(results[m]) - hv0)
        frac = 100 * H / gain_max
        mu, sd = frac.mean(0), frac.std(0)
        it = np.arange(len(mu))
        ax.plot(it, mu, color=COLORS[m], lw=2, label=LABELS[m])
        ax.fill_between(it, mu - sd, mu + sd, color=COLORS[m], alpha=0.18, lw=0)
        to_half = [int(np.argmax(f >= 50)) if (f >= 50).any() else np.nan for f in frac]
        rows.append(
            {
                "Method": LABELS[m],
                "Seeds": len(H),
                "% of max gain at 50": f"{frac[:, min(50, n_iter)].mean():.1f}",
                "% of max gain at 100": f"{frac[:, min(100, n_iter)].mean():.1f}",
                f"% of max gain at {n_iter}": f"{frac[:, -1].mean():.1f} ± {frac[:, -1].std():.1f}",
                "Evaluations to 50% of max gain": f"{np.nanmean(to_half):.0f}" if not np.isnan(to_half).all() else "not reached",
            }
        )
    ax.set_xlabel("Iteration (accepted evaluations)")
    ax.set_ylabel("Fraction of maximum hypervolume improvement (%)")
    ax.set_xlim(0, n_iter)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outdir / "baseline_hv.png")
    fig.savefig(outdir / "baseline_hv.pdf")

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "baseline_table.csv", index=False)
    print(f"HV_initial = {hv0:.2f}, HV_max = {hv_max:.2f}, maximum possible gain x100 = {gain_max:.0f}")
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-iter", type=int, default=200, help="accepted iterations after the 50-point initial design")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel runs (-1 = all CPU cores)")
    parser.add_argument("--outdir", type=Path, default=ROOT / "results" / "benchmark")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    print(N, "candidates;", FEAS.mean().round(3), "feasible fraction")
    jobs = [(m, s) for s in args.seeds for m in args.methods if not is_done(args.outdir / f"{m}_s{s}.json", args.n_iter)]
    print(len(jobs), "runs to do")
    Parallel(n_jobs=args.n_jobs, verbose=10)(delayed(run)(m, s, args.n_iter, args.outdir, True) for m, s in jobs)
    summarize(args.methods, args.seeds, args.n_iter, args.outdir)


if __name__ == "__main__":
    main()
