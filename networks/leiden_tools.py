"""Leiden community detection for the whole pipeline.

Reference partition = highest-Q partition of N_RUNS weighted Leiden runs (seeds 0..N_RUNS-1,
resolution 1, run to convergence). Ties go to the lowest seed; communities are numbered by size."""
import numpy as np, igraph as ig, leidenalg as la

N_RUNS = 200

def _graph(Wc):
    n = len(Wc); iu = np.triu_indices(n, 1); m = Wc[iu] > 0
    g = ig.Graph(n=n, edges=list(zip(iu[0][m].tolist(), iu[1][m].tolist())))
    g.es["weight"] = Wc[iu][m].tolist(); return g

def by_size(m):
    m = np.asarray(m); labs, cnt = np.unique(m, return_counts=True)
    order = labs[np.lexsort((labs, -cnt))]; mp = {c: i for i, c in enumerate(order)}
    return np.array([mp[x] for x in m], int)

def leiden_runs(Wc, n_runs=N_RUNS):
    # list of (Q, membership) for all runs on the connected compounds
    g = _graph(np.asarray(Wc, float)); out = []
    for s in range(n_runs):
        p = la.find_partition(g, la.ModularityVertexPartition, weights="weight", n_iterations=-1, seed=s)
        out.append((g.modularity(p.membership, weights="weight"), by_size(p.membership)))
    return out

def best_of(runs):
    qs = np.array([r[0] for r in runs]); i = int(np.argmax(qs)); return runs[i][1], float(qs[i])

def leiden_best(Wc, n_runs=N_RUNS):
    return best_of(leiden_runs(Wc, n_runs))

def leiden_full(W, n_runs=N_RUNS):
    # isolated compounds get -1
    W = np.asarray(W, float); keep = (W > 0).sum(1) > 0; idx = np.where(keep)[0]
    mem = np.full(len(W), -1)
    if len(idx): mem[idx] = leiden_best(W[np.ix_(idx, idx)], n_runs)[0]
    return mem
