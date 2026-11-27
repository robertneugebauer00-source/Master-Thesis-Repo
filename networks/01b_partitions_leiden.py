"""01b_partitions_leiden.py - Leiden reference partitions for all networks of 01_networks.R.

Run after 01_networks.R and before 02_analyses.py. Overwrites the partition files and the
partition columns of the R tables in outputs/R/ (01_networks.R keeps the fast-greedy
partitions in outputs/R/partitions_fastgreedy/). C1 = largest community; isolated
compounds get singleton numbers after the connected communities."""
from pathlib import Path
import numpy as np, pandas as pd, igraph as ig
from sklearn.metrics import adjusted_rand_score as ARI
from leiden_tools import leiden_full, _graph
RO = Path(__file__).resolve().parent / "outputs" / "R"
UNITS = pd.read_csv(RO / "units.csv").unit.tolist()

def part(W):
    m = leiden_full(W); k = m.max() + 1; out = m + 1
    iso = np.where(m < 0)[0]; out[iso] = k + 1 + np.arange(len(iso)); return out, m >= 0

def load(path):
    A = pd.read_csv(path, index_col=0); A.index = A.index.astype(str); return A

seeds = sorted(int(p.name.split("_")[1]) for p in (RO / "networks").glob("seed_*"))
P = {}
for s in seeds:
    rows = []
    for u in UNITS:
        A = load(RO / "networks" / f"seed_{s}" / f"{u}.csv"); m, c = part(A.to_numpy(float))
        rows.append(pd.DataFrame(dict(unit=u, compound=A.index, community_R=m, connected=c)))
    P[s] = pd.concat(rows, ignore_index=True); P[s].to_csv(RO / "partitions" / f"seed_{s}.csv", index=False)
    print("partitions seed", s, flush=True)
def ref(u, s=42):
    d = P[s][(P[s].unit == u) & P[s].connected]; return d.set_index("compound").community_R

# table 1
T = pd.read_csv(RO / "table1_network_summary.csv")
for i, u in enumerate(T.unit):
    A = load(RO / "networks" / "seed_42" / f"{u}.csv"); W = A.to_numpy(float); c = (W > 0).sum(1) > 0
    r = ref(u).reindex(A.index[c]).to_numpy(); g = _graph(W[np.ix_(c, c)])
    T.loc[i, "communities"] = len(np.unique(r)); T.loc[i, "Q_weighted"] = g.modularity((r - 1).tolist(), weights="weight")
T.to_csv(RO / "table1_network_summary.csv", index=False); print(T[["unit", "communities", "Q_weighted"]].round(3).to_string())

# seed comparison (only if seeds 1-9 were fitted, i.e. not with --quick)
if (RO / "seed_comparison.csv").exists():
    S = pd.read_csv(RO / "seed_comparison.csv")
    for i, r in S.iterrows():
        a, b = ref(r.unit), ref(r.unit, int(r.seed)); cm = a.index.intersection(b.index)
        S.loc[i, "ARI_vs_seed42"] = ARI(a[cm], b[cm])
    S.to_csv(RO / "seed_comparison.csv", index=False)
    SS = pd.read_csv(RO / "seed_comparison_summary.csv").set_index("unit")
    E42 = pd.read_csv(RO / "networks_manifest.csv").query("seed == 42").set_index("unit").n_edges
    SS["ARI_min"] = S.groupby("unit").ARI_vs_seed42.min()
    SS["identical_to_reference"] = (SS.ARI_min > 1 - 1e-9) & (SS.edges_min == SS.edges_max) & (SS.edges_min == E42.reindex(SS.index))
    SS.reset_index().to_csv(RO / "seed_comparison_summary.csv", index=False)
    print("[seeds] partition unchanged under seeds 1-9 in", int(SS.identical_to_reference.sum()), "of", len(SS))

# spatial-scale pairs
PA = pd.read_csv(RO / "unit_pairs_ari.csv")
for i, r in PA.iterrows():
    a, b = ref(r.unit_1), ref(r.unit_2); cm = a.index.intersection(b.index)
    PA.loc[i, "n_common"] = len(cm); PA.loc[i, "ARI"] = ARI(a[cm], b[cm]) if len(cm) >= 5 else np.nan
PA.to_csv(RO / "unit_pairs_ari.csv", index=False)

# covariate-adjusted networks
AP, AC = [], pd.read_csv(RO / "adjusted_partition_change.csv")
for i, u in enumerate(AC.unit):
    A = load(RO / "networks_adjusted" / f"{u}.csv"); m, c = part(A.to_numpy(float))
    AP.append(pd.DataFrame(dict(unit=u, compound=A.index, community_adjusted=m, connected=c)))
    a = ref(u); fa = pd.Series(m, A.index)[c]; cm = a.index.intersection(fa.index)
    AC.loc[i, "communities"] = fa.nunique(); AC.loc[i, "ARI_adjusted_vs_reference"] = ARI(a[cm], fa[cm])
pd.concat(AP, ignore_index=True).to_csv(RO / "partitions_adjusted.csv", index=False)
AC.to_csv(RO / "adjusted_partition_change.csv", index=False)
print("[done] Leiden partitions written", flush=True)
