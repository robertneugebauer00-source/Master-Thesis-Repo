"""02_analyses.py - all network analyses of the thesis (Python part).

Run after 01_networks.R and 01b_partitions_leiden.py, from this folder:
    python 02_analyses.py                                 all steps
    python 02_analyses.py --steps lens_test,enrichment    selected steps only
    python 02_analyses.py --quick                         smoke test (few surrogates and permutations)
    python 02_analyses.py --jobs 6                        parallel surrogates

Tables go to outputs/python/. The surrogate steps cache each unit, so an interrupted
run continues where it stopped (full run: ~30 core-hours, mostly surrogates).

Units: MAIN = the 5 basins, CROSS = the 10 non-overlapping units (8 sections, Tajo,
Basque Country). Every step runs on all 13 units.

Step                thesis section
lenses              2.8      lens table and the 5 site-derived lenses
surrogates          2.6, 2.7 modularity null, VI null, optimiser agreement
seed_nulls          2.6.2    modularity null for the networks of seeds 1-9
mb                  2.7      Meinshausen-Buehlmann vs glasso
lens_test           2.8      label-shuffle test (also covariate-adjusted partitions, 2.10.1)
enrichment          2.9      hypergeometric enrichment of communities
parent_tp           2.9      parent-TP co-assignment (Equation 7)
surrogate_lens      2.10.1   lens agreement against the surrogate partitions
detection_variants  2.10.1   Kendall-tau and strict-prevalence networks
source_fate         2.10.2   stratified shuffles, continuous properties, attainable ARI
detection_tests     2.10.3   detection-stratified shuffles, random imputation, random subsets
topology            2.4      topology, node roles, Kruskal-Wallis, edge classes
gradient            2.5      excess modularity vs median sum-TU (CROSS units)
summary             -        cross-unit numbers of the Results
"""
import os
os.environ.setdefault("TQDM_DISABLE", "1")
import sys, argparse, json, time, warnings, zlib
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from leiden_tools import leiden_runs, best_of, leiden_full
from scipy.stats import hypergeom, spearmanr, rankdata, kruskal
from sklearn.metrics import adjusted_rand_score as ARI, adjusted_mutual_info_score as AMI
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
IN, RO, PO = ROOT / "inputs", ROOT / "outputs" / "R", ROOT / "outputs" / "python"
PO.mkdir(parents=True, exist_ok=True)

ALL_STEPS = ["lenses", "surrogates", "seed_nulls", "mb", "lens_test", "enrichment", "parent_tp",
             "surrogate_lens", "detection_variants", "source_fate", "detection_tests", "topology",
             "gradient", "summary"]
ap = argparse.ArgumentParser()
ap.add_argument("--steps", default=",".join(ALL_STEPS))
ap.add_argument("--units", default="", help="comma-separated subset (testing)")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--jobs", type=int, default=1)
ARGS = ap.parse_args()
STEPS = [s.strip() for s in ARGS.steps.split(",") if s.strip()]

# -------------------------
# Parameters
# -------------------------
MAIN_SEED = 42
B_SURR = 10 if ARGS.quick else 200            # surrogates per unit
B_SEEDS = 5 if ARGS.quick else 100            # surrogates per unit, seeds 1-9
N_LOUVAIN = 20 if ARGS.quick else 200         # Louvain runs (comparison only)
N_LEIDEN = 20 if ARGS.quick else 200          # Leiden runs: best Q = partition, all runs = VI
N_LEIDEN_SEEDS = 10 if ARGS.quick else 50     # Leiden runs in the seeds 1-9 null
N_ORDERS = 5 if ARGS.quick else 50            # fast-greedy node orders
N_SHUFFLE = 50 if ARGS.quick else 200         # label shuffles, lens test
N_PERM = 100 if ARGS.quick else 1000          # permutations, robustness tests
N_ENRICH_NULL = 10 if ARGS.quick else 50      # label shuffles, enrichment share
N_TOPO = 20 if ARGS.quick else 200            # null graphs / permutations, topology
N_REPS = 2 if ARGS.quick else 10              # replicates, imputation and subsets
BASE_SEED = 20260920                          # surrogate b uses seed BASE_SEED + b
ANNEAL = dict(rewiring_iter=10, nstage=100, niter=10_000, temp=1000, frac=0.5)   # netneurotools "paper" profile
def null_base(k): return BASE_SEED if k == MAIN_SEED else BASE_SEED + 1000 * k

# -------------------------
# Loaders
# -------------------------
UNITS = pd.read_csv(RO / "units.csv")
if ARGS.units:
    UNITS = UNITS[UNITS.unit.isin(ARGS.units.split(","))]
ALL = UNITS.unit.tolist()
MAIN = UNITS.unit[UNITS.in_main].tolist()
CROSS = UNITS.unit[UNITS.in_cross].tolist()
BASIN_OF = dict(zip(UNITS.unit, UNITS.basin))
SITES = pd.read_csv(RO / "sites.csv").set_index("site_id")
SHORT = {"Basque Country internal basins": "Basque Country"}
def river(u): return SHORT.get(BASIN_OF[u], BASIN_OF[u])

def network(u, seed=MAIN_SEED, folder="networks"):
    d = RO / folder / (f"seed_{seed}" if folder == "networks" else "") / f"{u}.csv"
    A = pd.read_csv(d, index_col=0); A.index = A.index.astype(str); A.columns = A.columns.astype(str)
    return A

def partition(u, seed=MAIN_SEED):
    # reference partition of the connected compounds (C1 = largest)
    P = pd.read_csv(RO / "partitions" / f"seed_{seed}.csv").astype({"compound": str})
    P = P[(P.unit == u) & P.connected]
    return P.set_index("compound").community_R

def adjusted_partition(u):
    P = pd.read_csv(RO / "partitions_adjusted.csv").astype({"compound": str})
    P = P[(P.unit == u) & P.connected]
    return P.set_index("compound").community_adjusted

def unit_matrices(u):
    X = pd.read_csv(RO / "unit_data" / f"{u}__Xlog.csv", index_col=0)
    R = pd.read_csv(RO / "unit_data" / f"{u}__raw.csv", index_col=0)
    X.columns = X.columns.astype(str); R.columns = R.columns.astype(str)
    return X, R.loc[X.index, X.columns]          # sites x compounds

def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); r = np.empty_like(p)
    r[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(r, 1)

def mc_p_upper(null, obs): return (1 + np.sum(np.asarray(null) >= obs)) / (len(null) + 1)

def save(df, name):
    df.to_csv(PO / name, index=False); print(f"  -> outputs/python/{name} ({len(df)} rows)", flush=True); return df

def lens_table():
    f = PO / "lens_table.csv"
    if not f.exists(): step_lenses()
    L = pd.read_csv(f, index_col=0); L.index = L.index.astype(str); return L

CHEM = ["charge_at_pH7.5", "classyfire_class", "classyfire_superclass", "crop", "emission_route",
        "hydrophobicity_logKow", "mobility_Koc", "mode_of_action", "parent_family", "parent_family_pubchem",
        "parent_or_TP", "pathway", "persistence", "potency_PNEC", "sensitive_taxon", "source",
        "source_with_crop", "source_x_parent_TP", "structure_cluster", "use_detail", "use_group"]
SITE_LENSES = ["wastewater_response", "dominant_gradient", "detection_frequency", "source_x_wastewater", "hotspot_region"]
SOURCE4 = ["emission_route", "source", "use_group", "pathway"]
FATE4 = ["hydrophobicity_logKow", "mobility_Koc", "persistence", "charge_at_pH7.5"]
SRC6 = ["emission_route", "source", "source_with_crop", "source_x_parent_TP", "pathway", "use_group"]

# -------------------------
# Helpers
# -------------------------
def vi_d(a, b):
    # VI / ln N (Delmotte et al. 2011)
    n = len(a); ka, kb = a.max() + 1, b.max() + 1
    J = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb) / n
    pa, pb = J.sum(1), J.sum(0); nz = J > 0
    H = lambda x: float(-(x[x > 0] * np.log(x[x > 0])).sum())
    I = float((J[nz] * np.log(J[nz] / np.outer(pa, pb)[nz])).sum())
    return max(0.0, H(pa) + H(pb) - 2 * I) / np.log(n)

def membership(comms, n):
    m = np.empty(n, int)
    for k, c in enumerate(sorted(comms, key=len, reverse=True)):
        m[list(c)] = k
    return m

def fast_ari(a, b):
    a = pd.factorize(a)[0]; b = pd.factorize(b)[0]
    c2 = lambda x: (x * (x - 1) / 2).sum()
    sa = c2(np.bincount(a).astype(float)); sb = c2(np.bincount(b).astype(float))
    sij = c2(np.bincount(a * (b.max() + 1) + b).astype(float)); tot = len(a) * (len(a) - 1) / 2
    exp = sa * sb / tot; mx = (sa + sb) / 2
    return np.nan if mx == exp else (sij - exp) / (mx - exp)

def ari_shuffle(memb, labels, rng, n_sh):
    # observed ARI and 95th percentile of the label shuffles
    a = pd.factorize(memb)[0]; b = pd.factorize(labels)[0]; n = len(a); ka, kb = a.max() + 1, b.max() + 1
    c2 = lambda x: x * (x - 1) / 2.0
    sa, sb = c2(np.bincount(a, minlength=ka)).sum(), c2(np.bincount(b, minlength=kb)).sum()
    exp = sa * sb / c2(n); mx = 0.5 * (sa + sb)
    if mx == exp: return np.nan, np.nan
    one = lambda bc: (c2(np.bincount(a * kb + bc, minlength=ka * kb)).sum() - exp) / (mx - exp)
    return one(b), np.percentile([one(rng.permutation(b)) for _ in range(n_sh)], 95)

def corr(X):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12); return (Z.T @ Z) / len(Z)

def glasso_matched(R, target_edges):
    # glasso with the penalty bisected to a target edge count
    from sklearn.covariance import graphical_lasso
    p = len(R); lo, hi = 1e-3, 0.99; best = None
    for _ in range(18):
        a = np.sqrt(lo * hi)
        try:
            _, Om = graphical_lasso(R + 1e-4 * np.eye(p), alpha=a, max_iter=200, tol=1e-3, mode="cd")
        except Exception:
            lo = a; continue
        E = int((np.abs(np.triu(Om, 1)) > 1e-8).sum())
        if best is None or abs(E - target_edges) < abs(best[1] - target_edges): best = (Om, E, a)
        if E > target_edges: lo = a
        else: hi = a
        if abs(E - target_edges) <= max(2, 0.01 * target_edges): break
    Om, E, a = best
    d = np.sqrt(np.diag(Om)); pc = -Om / np.outer(d, d); np.fill_diagonal(pc, 0)
    pc[np.abs(np.triu(pc, 1) + np.triu(pc, 1).T) < 1e-8] = 0
    return np.abs(pc), E, a

def communities(W):
    # best of N_LEIDEN runs, -1 = isolated
    return leiden_full(W, N_LEIDEN)


# -------------------------
# Lenses (2.8)
# -------------------------
def step_lenses():
    # rebuilt from the CompTox and PubChem exports; frozen copy if they are missing
    print("[lenses]", flush=True)
    ccd = sorted(IN.glob("CCD-Batch-Search*.csv")); pubchem = IN / "PubChem_all_transformations_wExtraInfo.csv"
    if ccd and pubchem.exists():
        L = build_lens_table(ccd[0], pubchem)
    else:
        print("  CompTox/PubChem exports not in inputs/ -> using the frozen inputs/lens_table.csv", flush=True)
        L = pd.read_csv(IN / "lens_table.csv").set_index("compound")
    L.index = L.index.astype(str)
    L[CHEM].to_csv(PO / "lens_table.csv")

    # five site-derived lenses per unit
    from sklearn.cluster import KMeans
    COVN = {"udf": "wastewater share", "stream_order": "stream order", "position": "position", "year": "year", "month": "month"}
    rows = []
    for u in ALL:
        X, raw = unit_matrices(u); nodes = list(X.columns); cov = SITES.loc[X.index]
        rho = pd.DataFrame(index=nodes, columns=list(COVN), dtype=float)
        for c in COVN:
            v = cov[c].astype(float); ok = v.notna().to_numpy()
            if ok.sum() < 8 or v[ok].nunique() < 3: continue
            for cpd in nodes:
                x = raw[cpd].to_numpy()[ok]
                rho.loc[cpd, c] = spearmanr(x, v.to_numpy()[ok])[0] if x.std() > 0 else 0.0
        S = pd.DataFrame(index=nodes)
        if rho["udf"].notna().sum() > 10:
            S["wastewater_response"] = pd.qcut(rho["udf"].rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
            S.loc[rho["udf"].isna(), "wastewater_response"] = np.nan
            S["source_x_wastewater"] = [f"{s}|{w}" if pd.notna(s) and pd.notna(w) else np.nan
                                        for s, w in zip(L["source"].reindex(nodes), S["wastewater_response"])]
        dom = []
        for cpd in nodes:
            r = rho.loc[cpd].dropna()
            if not len(r): dom.append(np.nan); continue
            j = r.abs().idxmax(); dom.append(f"{COVN[j]} {'+' if r[j] > 0 else '-'}" if abs(r[j]) >= 0.3 else "none")
        S["dominant_gradient"] = dom
        detf = (raw > 0).mean(axis=0)
        S["detection_frequency"] = pd.qcut(detf.rank(method="first"), 3, labels=["rare", "mid", "frequent"]).astype(str)
        xy = cov[["lat", "lon"]].to_numpy(float); okc = np.isfinite(xy).all(1); xy = xy[okc]
        k = int(np.clip(len(X) // 10, 2, 4))
        lab = KMeans(k, n_init=10, random_state=0).fit_predict((xy - xy.mean(0)) / (xy.std(0) + 1e-12))
        rk = np.apply_along_axis(rankdata, 1, raw.to_numpy().T[:, okc])
        S["hotspot_region"] = [f"region {np.argmax([rk[i, lab == g].mean() for g in range(k)]) + 1}" for i in range(len(nodes))]
        S.insert(0, "unit", u); S.index.name = "compound"; rows.append(S.reset_index())
    save(pd.concat(rows, ignore_index=True), "site_lenses.csv")

def site_lenses(u):
    S = pd.read_csv(PO / "site_lenses.csv").astype({"compound": str})
    return S[S.unit == u].set_index("compound").drop(columns="unit")

def build_lens_table(ccd_file, pubchem_file):
    from scipy.cluster.hierarchy import linkage, fcluster
    ann = pd.read_csv(IN / "compound_pathways.csv").set_index("compound")
    L = pd.DataFrame(index=ann.index)
    L["use_group"] = ann["use_group"].replace("unassigned", np.nan)
    L["use_detail"] = ann["kr_use_detail"]
    L["pathway"] = ann["pathway"].replace("unassigned", np.nan)
    L["source"] = ann["source"]
    L.loc["Diazinon", "use_group"] = "pesticide"; L.loc["Diazinon", "pathway"] = "pesticide parent"
    route = {"wastewater: pharmaceuticals": "wastewater", "wastewater: household/personal care": "wastewater",
             "agriculture: current-use pesticides": "agriculture", "agriculture: TPs + legacy (groundwater)": "agriculture",
             "urban runoff: facade/roof biocides": "urban runoff", "urban runoff: tire/road": "urban runoff",
             "industrial/other": "industrial/other"}
    L["emission_route"] = ann["source"].map(route)
    swc = ann["source"].copy(); agri = ann["source"].str.startswith("agriculture") & ann["crop"].notna()
    swc[agri] = "agriculture: " + ann["crop"][agri]; L["source_with_crop"] = swc
    L["source_x_parent_TP"] = ann["source"] + " | " + ann["kr_parent_tp"]
    L["parent_or_TP"] = ann["kr_parent_tp"]
    fam = {}
    for c in ann.index:
        par, tpo = ann.loc[c, "parent"], ann.loc[c, "kr_tp_of"]
        if isinstance(par, str): fam[c] = par.split("/")[0].strip()
        elif isinstance(tpo, str) and tpo.split(",")[0].strip() in ann.index: fam[c] = tpo.split(",")[0].strip()
        else: fam[c] = c
    fam = pd.Series(fam); L["parent_family"] = fam.where(fam.map(fam.value_counts()) >= 2)
    L["crop"] = ann["crop"]
    L["mode_of_action"] = ann["kr_moa_broad"].replace("unknown", np.nan)
    ds = pd.read_excel(IN / "Finckh_Carmona_2023_PANGAEA_R1.xlsx", sheet_name="A_B_results", header=3).dropna(subset=["Name"]).set_index("Name")
    pcol = [c for c in ds.columns if str(c).startswith("Lowest PNEC")][0]
    pnec = pd.to_numeric(ds[pcol], errors="coerce").reindex(L.index)
    L["potency_PNEC"] = pd.cut(pnec, [0, 1, 10, np.inf], right=False, labels=["PNEC < 1 ug/L", "PNEC 1-10 ug/L", "PNEC > 10 ug/L"]).astype(object)
    tax = ds["PNEC taxonomic group"].reindex(L.index)
    L["sensitive_taxon"] = tax.where(tax.isin(["algae and plants", "crustacean", "fish"]) | tax.isna(), "other taxa")
    ct = pd.read_csv(ccd_file, low_memory=False); ct = ct[ct["FOUND_BY"] == "DSSTox_Substance_Id"].set_index("INPUT")
    dtx = ds["DSSTox substance ID (DTXSID)"].reindex(L.index); has = dtx.isin(ct.index)
    ct = ct.reindex(dtx.to_numpy()); ct.index = L.index
    num = lambda c: pd.to_numeric(ct[c], errors="coerce")
    L["hydrophobicity_logKow"] = pd.cut(num("OCTANOL_WATER_PARTITION_LOGP_OPERA_PRED"), [-np.inf, 1, 3, np.inf], right=False,
                                        labels=["logKow < 1", "logKow 1-3", "logKow > 3"]).astype(object)
    L["mobility_Koc"] = pd.cut(np.log10(num("SOIL_ADSORPTION_COEFFICIENT_KOC_L/KG_OPERA_PRED")), [-np.inf, 2, 3, np.inf], right=False,
                               labels=["very mobile (logKoc < 2)", "mobile (logKoc 2-3)", "not mobile (logKoc > 3)"]).astype(object)
    pa, pb = num("OPERA_PKAA_OPERA_PRED"), num("OPERA_PKAB_OPERA_PRED")
    ch = pd.Series("neutral", index=L.index); ch[pa < 6.5] = "anion"; ch[pb > 8.5] = "cation"
    ch[(pa < 6.5) & (pb > 8.5)] = "zwitterion"; ch[~has] = np.nan; L["charge_at_pH7.5"] = ch
    L["persistence"] = num("READY_BIO_DEG").map({1.0: "readily biodegradable", 0.0: "not readily biodegradable"})
    tpc = [c for c in ct.columns if str(c).split(":")[0] in ["atom", "bond", "chain", "ring", "group"]]
    cl = fcluster(linkage(ct.loc[has, tpc].fillna(0).to_numpy(float), method="ward"), t=20, criterion="maxclust")
    L["structure_cluster"] = pd.Series([f"structure {c}" for c in cl], index=L.index[has.to_numpy()])
    tr = pd.read_csv(pubchem_file, low_memory=False)
    tr["parent_key"] = tr["IKFB_to_IKFB"].str.split(">>").str[0]; tr["tp_key"] = tr["IKFB_to_IKFB"].str.split(">>").str[1]
    ikb = ds["InChIKey"].astype(str).str[:14]; measured = set(ikb); named = set()
    for t in pd.concat([ann["parent"], ann["kr_tp_of"]]).dropna():
        for nm in t.replace("/", ",").split(","): named.add(nm.strip().lower())
    key2c = {ikb[c]: c for c in L.index}; links = []
    for pk, d in tr.groupby("parent_key"):
        tps = sorted(set(key2c[k] for k in d.tp_key if k in key2c and k != pk))
        if pk in key2c: links += [(key2c[pk], t, "parent -> TP") for t in tps]
        if pk in measured or d.predecessor.str.lower().isin(named).any():
            links += [(tps[i], tps[j], "TPs of the same parent") for i in range(len(tps)) for j in range(i + 1, len(tps))]
    for _, mem in fam.groupby(fam).groups.items():
        mem = list(mem); links += [(mem[i], mem[j], "compound_pathways.csv") for i in range(len(mem)) for j in range(i + 1, len(mem))]
    lg = nx.Graph(); lg.add_edges_from((a, b) for a, b, _ in links)
    fp = {}
    for comp in nx.connected_components(lg):
        cand = [fam[m] for m in comp] + [a for a, b, l in links if l == "parent -> TP" and a in comp]
        name = max(sorted(set(cand)), key=cand.count)
        for m in comp: fp[m] = name + " family"
    L["parent_family_pubchem"] = pd.Series(fp).reindex(L.index)
    pan = pd.read_excel(IN / "Finckh_Carmona_2023_PANGAEA_R1.xlsx", sheet_name="A_B_results", header=3, usecols=[0, 5])
    pan.columns = ["compound", "InChIKey"]; pan["InChIKey"] = pan.InChIKey.astype(str).str.strip().str.upper()
    cf = pd.read_csv(IN / "classyfire_lookup.csv"); cf["InChIKey"] = cf.InChIKey.astype(str).str.strip().str.upper()
    cfl = pan.merge(cf, on="InChIKey", how="left").drop_duplicates("compound").set_index("compound")
    L["classyfire_class"] = cfl["class"].reindex(L.index); L["classyfire_superclass"] = cfl["superclass"].reindex(L.index)
    return L


# -------------------------
# Surrogates and null tests (2.6, 2.7)
# -------------------------
def _one_surrogate(W, conn, seed, n_louvain):
    # one surrogate: best Leiden Q and partition, VI over all runs (n_louvain = 0: no VI)
    from netneurotools.networks import strength_preserving_rand_sa_mse_opt
    B, _ = strength_preserving_rand_sa_mse_opt(W, seed=int(seed), **ANNEAL)
    s, sb = W.sum(1), B.sum(1)
    rmse = float(np.sqrt(np.mean((sb - s) ** 2)) / s.mean())
    deg_err = int(np.abs((B > 0).sum(1) - (W > 0).sum(1)).max())
    Bc = B[np.ix_(conn, conn)]; G = nx.from_numpy_array(Bc); n = len(conn)
    runs = leiden_runs(Bc, n_louvain if n_louvain else N_LEIDEN_SEEDS); best, q = best_of(runs)
    vi = np.nan
    if n_louvain:
        parts = [r[1] for r in runs]
        vi = float(np.mean([vi_d(parts[i], parts[j]) for i, j in combinations(range(len(parts)), 2)]))
    return dict(seed=int(seed), Q_null=q, k_null=int(best.max() + 1), VI_null=vi, strength_rel_rmse=rmse, degree_err=deg_err,
                cnm=best)

def _run_surrogates(u, seed, B, n_louvain, tag):
    from joblib import Parallel, delayed
    f = PO / "surrogates" / f"{u}__{tag}.npz"; f.parent.mkdir(exist_ok=True)
    A = network(u, seed); W = A.to_numpy(float); conn = np.where((W > 0).sum(1) > 0)[0]
    base = null_base(seed)
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if int(z["B"]) == B and int(z["n_louvain"]) == n_louvain: return z, A, conn
    res = Parallel(n_jobs=ARGS.jobs)(delayed(_one_surrogate)(W, conn, base + b, n_louvain) for b in range(B))
    np.savez_compressed(f, B=B, n_louvain=n_louvain, seed=[r["seed"] for r in res], Q_null=[r["Q_null"] for r in res],
                        k_null=[r["k_null"] for r in res], VI_null=[r["VI_null"] for r in res],
                        strength_rel_rmse=[r["strength_rel_rmse"] for r in res], degree_err=[r["degree_err"] for r in res],
                        cnm=np.vstack([r["cnm"] for r in res]), compounds=A.index[conn].to_numpy())
    return np.load(f, allow_pickle=True), A, conn

def step_surrogates():
    # one surrogate set per unit, reused for the Q null, the VI null and the lens null
    print(f"[surrogates] B = {B_SURR}, Louvain runs = {N_LOUVAIN}, jobs = {ARGS.jobs}", flush=True)
    qrows, vrows, orows = [], [], []
    for u in ALL:
        t0 = time.time()
        z, A, conn = _run_surrogates(u, MAIN_SEED, B_SURR, N_LEIDEN, f"seed{MAIN_SEED}")
        W = A.to_numpy(float); Gc = nx.from_numpy_array(W[np.ix_(conn, conn)]); n = len(conn)
        runs = leiden_runs(W[np.ix_(conn, conn)], N_LEIDEN); best, q_obs = best_of(runs); cc = np.unique(best)
        qn = z["Q_null"]; mu, sd = qn.mean(), qn.std(ddof=1)
        qrows.append(dict(unit=u, network_seed=MAIN_SEED, n_nodes=W.shape[0], n_connected=n,
                          n_edges=int((np.triu(W, 1) > 0).sum()), n_communities_obs=len(cc), Q_obs=q_obs,
                          null_mean=mu, null_sd=sd, delta_Q=q_obs - mu, z_Q=(q_obs - mu) / sd,
                          p_mc_upper=mc_p_upper(qn, q_obs), B=len(qn),
                          median_strength_rel_rmse=np.median(z["strength_rel_rmse"]),
                          max_strength_rel_rmse=z["strength_rel_rmse"].max(), max_degree_error=int(z["degree_err"].max())))
        # VI of the observed Leiden runs
        parts = [r[1] for r in runs]
        vi_obs = float(np.mean([vi_d(parts[i], parts[j]) for i, j in combinations(range(len(parts)), 2)]))
        vn = z["VI_null"]; vmu, vsd = vn.mean(), vn.std(ddof=1)
        vrows.append(dict(unit=u, VI_obs=vi_obs, n_distinct_partitions_obs=len({tuple(p) for p in parts}),
                          null_mean=vmu, null_sd=vsd, delta_VI=vi_obs - vmu, z_VI=(vi_obs - vmu) / vsd if vsd > 0 else np.nan,
                          p_mc_left=(1 + np.sum(vn <= vi_obs + 1e-9)) / (len(vn) + 1),   # ties count against the observed
                          n_null_identical=int(np.sum(vn <= 1e-9)), B=len(vn)))
        ref = partition(u).reindex(A.index[conn]).to_numpy()
        # optimiser agreement: single Leiden runs, Louvain, fast-greedy
        lou = [membership(nx.community.louvain_communities(Gc, weight="weight", resolution=1.0, seed=k), n) for k in range(N_LOUVAIN)]
        aris = [ARI(ref, p) for p in lou]; laris = [ARI(ref, p) for p in parts]
        fg = membership(nx.community.greedy_modularity_communities(Gc, weight="weight"), n)
        orows.append(dict(unit=u, n=n, k_leiden=int(pd.Series(ref).nunique()), Q_leiden=q_obs,
                          Q_fastgreedy=float(nx.community.modularity(Gc, [set(np.where(fg == c)[0]) for c in np.unique(fg)], weight="weight")),
                          fastgreedy_ARI=ARI(ref, fg), louvain_ARI_mean=np.mean(aris), louvain_ARI_min=np.min(aris),
                          leiden_single_run_ARI_mean=np.mean(laris), leiden_single_run_ARI_min=np.min(laris),
                          leiden_distinct_partitions=len({tuple(p) for p in parts})))
        print(f"  {u:40s} dQ {q_obs - mu:.3f} (z {qrows[-1]['z_Q']:.1f})  VI {vi_obs:.3f} vs {vmu:.3f} "
              f"(p {vrows[-1]['p_mc_left']:.3f})  Louvain ARI {np.mean(aris):.2f}  [{time.time() - t0:.0f}s]", flush=True)
    save(pd.DataFrame(qrows), "modularity_null.csv")
    save(pd.DataFrame(vrows), "vi_null.csv")
    save(pd.DataFrame(orows), "optimiser_agreement.csv")

def step_seed_nulls():
    # null seeds for network seed k: 20260920 + 1000 k
    seeds = sorted(int(p.name.split("_")[1]) for p in (RO / "networks").glob("seed_*") if p.name != f"seed_{MAIN_SEED}")
    print(f"[seed_nulls] seeds {seeds}, B = {B_SEEDS}", flush=True)
    if not seeds:
        print("  no networks for seeds 1-9 in outputs/R/networks (01_networks.R --quick?) -> skipped", flush=True); return
    rows = []
    for k in seeds:
        for u in ALL:
            z, A, conn = _run_surrogates(u, k, B_SEEDS, 0, f"seed{k}")
            W = A.to_numpy(float); Gc = nx.from_numpy_array(W[np.ix_(conn, conn)])
            q = best_of(leiden_runs(W[np.ix_(conn, conn)], N_LEIDEN_SEEDS))[1]
            qn = z["Q_null"]
            rows.append(dict(unit=u, network_seed=k, null_base_seed=null_base(k), n_edges=int((np.triu(W, 1) > 0).sum()),
                             Q_obs=q, null_mean=qn.mean(), null_sd=qn.std(ddof=1), delta_Q=q - qn.mean(),
                             z_Q=(q - qn.mean()) / qn.std(ddof=1), p_mc_upper=mc_p_upper(qn, q), B=len(qn)))
        print(f"  seed {k} done", flush=True)
    S = save(pd.DataFrame(rows), "modularity_null_seeds.csv")
    m = pd.read_csv(PO / "modularity_null.csv") if (PO / "modularity_null.csv").exists() else None
    allr = pd.concat([S, m[S.columns.intersection(m.columns)]]) if m is not None else S
    save(allr.groupby("unit").agg(n_runs=("network_seed", "nunique"), dQ_mean=("delta_Q", "mean"), dQ_sd=("delta_Q", "std"),
                                  dQ_min=("delta_Q", "min"), dQ_max=("delta_Q", "max"), p_upper_max=("p_mc_upper", "max"),
                                  edges_min=("n_edges", "min"), edges_max=("n_edges", "max")).reset_index(), "modularity_null_seed_stability.csv")


# -------------------------
# Meinshausen-Buehlmann (2.7)
# -------------------------
def step_mb():
    # AND rule, edge count matched to glasso; ARI over compounds connected in both
    from sklearn.linear_model import lars_path
    print("[mb]", flush=True)
    rows = []
    for u in ALL:
        t0 = time.time(); X, _ = unit_matrices(u); A = network(u).loc[X.columns, X.columns].to_numpy(float)
        Z = ((X - X.mean(0)) / (X.std(0, ddof=0) + 1e-12)).to_numpy(); n, p = Z.shape
        target = int((np.triu(A, 1) > 0).sum())
        paths = []
        for j in range(p):
            idx = [i for i in range(p) if i != j]
            al, _, coef = lars_path(Z[:, idx], Z[:, j], method="lasso"); paths.append((idx, al, coef))
        def knot(al, lam): return min(max(int(np.searchsorted(-al, -lam, side="right")) - 1, 0), len(al) - 1)
        def edges(lam):
            act = [set(np.asarray(idx)[np.abs(coef[:, knot(al, lam)]) > 1e-8]) for idx, al, coef in paths]
            return {(min(i, j), max(i, j)) for j in range(p) for i in act[j] if j in act[i]}
        lo, hi, best = 1e-6, 0.99, None
        for _ in range(24):
            a = np.sqrt(lo * hi); E = edges(a)
            if best is None or abs(len(E) - target) < abs(len(best[0]) - target): best = (E, a)
            if len(E) > target: lo = a
            else: hi = a
            if abs(len(E) - target) <= max(2, 0.01 * target): break
        E, lam = best
        Wm = np.zeros((p, p))
        for (i, j) in E:
            for (r, c) in [(i, j), (j, i)]:
                idx, al, coef = paths[c]; Wm[r, c] = abs(coef[idx.index(r), knot(al, lam)])
        Wm = np.maximum(Wm, Wm.T)
        Eg = set(map(tuple, np.argwhere(np.triu(A, 1) > 0))); Em = set(map(tuple, np.argwhere(np.triu(Wm, 1) > 0)))
        mem = communities(Wm); ref = partition(u).reindex(X.columns).to_numpy()
        ok = (mem >= 0) & ~pd.isna(ref)
        rows.append(dict(unit=u, n_sites=n, p=p, e_glasso=target, e_mb=len(Em), lambda_mb=lam, shared=len(Eg & Em),
                         jaccard=len(Eg & Em) / len(Eg | Em), shared_frac_glasso=len(Eg & Em) / target,
                         n_connected_both=int(ok.sum()), partition_ARI=ARI(ref[ok], mem[ok])))
        print(f"  {u:40s} shared {rows[-1]['shared_frac_glasso']:.2f}  Jaccard {rows[-1]['jaccard']:.2f}  ARI {rows[-1]['partition_ARI']:.2f}  [{time.time() - t0:.0f}s]", flush=True)
    save(pd.DataFrame(rows), "mb_vs_glasso.csv")


# -------------------------
# Lens test (2.8)
# -------------------------
def step_lens_test():
    # 'above' = ARI > 95th percentile of the shuffles
    print("[lens_test]", flush=True)
    L = lens_table(); rng = np.random.default_rng(11); rows = []
    have_adj = (RO / "partitions_adjusted.csv").exists()
    for u in ALL:
        S = site_lenses(u); allL = pd.concat([L.reindex(S.index)[CHEM], S], axis=1)
        for pname, memb in [("reference", partition(u))] + ([("adjusted", adjusted_partition(u))] if have_adj else []):
            for l in CHEM + SITE_LENSES:
                if l not in allL: continue
                lab = allL[l].reindex(memb.index).to_numpy(dtype=object); has = pd.notna(lab)
                if has.sum() < 8 or len(set(lab[has])) < 2: continue
                a, q = ari_shuffle(memb.to_numpy()[has], lab[has], rng, N_SHUFFLE)
                rows.append(dict(unit=u, river=river(u), partition=pname, lens=l, kind="site-derived" if l in SITE_LENSES else "chemical",
                                 n=int(has.sum()), k=len(set(lab[has])), ARI=a, q95=q, above=bool(a > q)))
    save(pd.DataFrame(rows), "lens_tests.csv")


# -------------------------
# Enrichment and parent-TP (2.9)
# -------------------------
ENRICH_LENSES = ["source", "use_group", "pathway", "parent_family", "mode_of_action", "structure_cluster"]
# BH correction runs over all six lenses
def _enrich_tests(comm, L):
    rows = []
    for l in ENRICH_LENSES:
        lab = L[l].to_numpy(); has = pd.notna(lab); N = int(has.sum())
        if N < 8: continue
        for c in np.unique(comm):
            inc = (comm == c) & has; n = int(inc.sum())
            if (comm == c).sum() < 3 or n < 2: continue
            for g, k in pd.Series(lab[inc]).value_counts().items():
                if k < 2: continue
                K = int((lab[has] == g).sum())
                rows.append(dict(community=int(c), community_size=int((comm == c).sum()), lens=l, label=g, k=int(k), n=n, K=K, N=N,
                                 fold=(k / n) / (K / N), p=hypergeom.sf(k - 1, N, K, n)))
    T = pd.DataFrame(rows)
    if len(T): T["q"] = bh(T.p.to_numpy())
    return T

def _explained(comm, L, T):
    ex = np.zeros(len(comm), bool)
    if len(T):
        for _, r in T[T.q < 0.05].iterrows(): ex |= (comm == r.community) & (L[r.lens].to_numpy() == r.label)
    return ex

def step_enrichment():
    print("[enrichment]", flush=True)
    LT = lens_table(); rng = np.random.default_rng(2026); allT, share = [], []
    for u in ALL:
        p = partition(u); comm = p.to_numpy(); L = LT.reindex(p.index)
        T = _enrich_tests(comm, L); ex = _explained(comm, L, T); null = []
        for _ in range(N_ENRICH_NULL):
            Ls = L.copy()
            for l in ENRICH_LENSES:
                v = Ls[l].to_numpy().copy(); h = pd.notna(v); v[h] = rng.permutation(v[h]); Ls[l] = v
            null.append(_explained(comm, Ls, _enrich_tests(comm, Ls)).mean())
        share.append(dict(unit=u, n_compounds=len(comm), n_communities=int(comm.max()),
                          n_enriched_communities=int(T[T.q < 0.05].community.nunique()) if len(T) else 0,
                          share_explained=ex.mean(), null_mean=np.mean(null), null_p95=np.percentile(null, 95)))
        if len(T): T.insert(0, "unit", u); allT.append(T)
    save(pd.concat(allT, ignore_index=True), "enrichment_tests.csv")
    save(pd.DataFrame(share), "enrichment_share.csv")

def step_parent_tp():
    # expected share E = sum_c n_c (n_c - 1) / (N (N - 1)), Equation 7
    print("[parent_tp]", flush=True)
    L = lens_table(); rows, prow = [], []
    for u in ALL:
        p = partition(u); N = len(p); nc = p.value_counts().to_numpy()
        E = float((nc * (nc - 1)).sum() / (N * (N - 1)))
        fam = L["parent_family"].reindex(p.index).dropna()
        for f, members in fam.groupby(fam):
            mem = members.index.tolist()
            ug = L["use_group"].reindex(mem).dropna()
            cls = ug.value_counts().index[0] if len(ug) else "other"
            for a, b in combinations(mem, 2):
                ta, tb = L.at[a, "parent_or_TP"], L.at[b, "parent_or_TP"]
                ptype = "parent-TP" if {ta, tb} == {"parent", "TP"} else ("TP-TP" if ta == tb == "TP" else "parent-parent")
                prow.append(dict(unit=u, family=f, compound_1=a, compound_2=b, pair_type=ptype, compound_class=cls,
                                 same_community=bool(p[a] == p[b]), expected_same=E))
        d = [r for r in prow if r["unit"] == u]
        rows.append(dict(unit=u, n_pairs=len(d), n_same=sum(r["same_community"] for r in d),
                         share_same=np.mean([r["same_community"] for r in d]) if d else np.nan, expected_same=E))
    P = save(pd.DataFrame(prow), "parent_tp_pairs.csv")
    save(pd.DataFrame(rows), "parent_tp_per_unit.csv")
    big = [u for u in MAIN if (P.unit == u).sum() >= 10]
    g = P[P.unit.isin(big)].groupby(["compound_class", "pair_type"]).agg(pairs=("same_community", "size"), same=("same_community", "sum"),
                                                                          expected=("expected_same", "mean")).reset_index()
    g["share_same"] = g.same / g.pairs; save(g, "parent_tp_pooled_basins.csv")


# -------------------------
# Robustness: null model and estimation (2.10.1)
# -------------------------
def step_surrogate_lens():
    # observed lens ARI vs the Leiden partitions of the surrogates (stored as 'cnm')
    print("[surrogate_lens]", flush=True)
    L = lens_table(); rows = []
    for u in ALL:
        f = PO / "surrogates" / f"{u}__seed{MAIN_SEED}.npz"
        if not f.exists(): print(f"  {u}: run the surrogates step first"); continue
        z = np.load(f, allow_pickle=True); comp = pd.Index(z["compounds"].astype(str)); ref = partition(u).reindex(comp)
        for l in CHEM:
            lab = L[l].reindex(comp).to_numpy(dtype=object); ok = pd.notna(lab)
            if ok.sum() < 3 or len(set(lab[ok])) < 2: continue
            obs = fast_ari(lab[ok], ref.to_numpy()[ok]); nl = np.array([fast_ari(lab[ok], m[ok]) for m in z["cnm"]])
            rows.append(dict(unit=u, lens=l, B=len(nl), ARI_obs=obs, ARI_null_mean=np.nanmean(nl), ARI_null_q95=np.nanquantile(nl, .95),
                             z=(obs - np.nanmean(nl)) / np.nanstd(nl, ddof=1), p_right=mc_p_upper(nl[~np.isnan(nl)], obs)))
    T = pd.DataFrame(rows); T["q_BH_within_unit"] = T.groupby("unit").p_right.transform(bh)
    save(T, "surrogate_lens_null.csv")


def kendall_corr(raw):
    n, p = raw.shape; iu = np.triu_indices(n, 1)
    S = np.sign(raw[iu[0]] - raw[iu[1]]); num = S.T @ S
    t1 = (S != 0).sum(0).astype(float); tau = num / np.sqrt(np.outer(t1, t1) + 1e-12)
    np.fill_diagonal(tau, 1.0); return tau

def step_detection_variants():
    # standard, Kendall-tau_b and strict (>= 30 %) networks at the reference edge count
    print("[detection_variants]", flush=True)
    L = lens_table(); rng = np.random.default_rng(5)
    LENS10 = ["source", "use_group", "pathway", "emission_route", "parent_family", "mode_of_action", "structure_cluster", "crop", "mobility_Koc", "persistence"]
    rows = []
    for u in ALL:
        X, raw = unit_matrices(u); nodes = np.array(X.columns); A = network(u).loc[nodes, nodes].to_numpy(float)
        Xl, R = X.to_numpy(), raw.to_numpy(); detf = (R > 0).mean(0); p = len(nodes)
        target = int((np.triu(A, 1) > 0).sum()); dens = target / (p * (p - 1) / 2)
        nets = {"standard": (np.arange(p), glasso_matched(corr(Xl), target)[0])}
        Sig = np.sin(np.pi / 2 * kendall_corr(R)); ev, evec = np.linalg.eigh(Sig); Sig = evec @ np.diag(np.maximum(ev, 1e-3)) @ evec.T
        dd = np.sqrt(np.diag(Sig)); nets["kendall"] = (np.arange(p), glasso_matched(Sig / np.outer(dd, dd), target)[0])
        keep = np.where(detf >= 0.30)[0]; pk = len(keep)
        nets["strict"] = (keep, glasso_matched(corr(Xl[:, keep]), int(round(dens * pk * (pk - 1) / 2)))[0])
        rare = detf < 0.30; parts = {}
        for nm, (idx, W) in nets.items():
            mem = communities(W); parts[nm] = (idx, mem)
            iu = np.triu_indices(len(idx), 1); e = W[iu] > 0; rr = rare[idx][iu[0]] & rare[idx][iu[1]]
            r = dict(unit=u, network=nm, compounds=len(idx), edges=int(e.sum()), communities=int(mem.max() + 1),
                     rare_rare_edge_share=rr[e].mean() if e.any() else np.nan, rare_rare_pair_share=rr.mean())
            ri, rm = parts["standard"]; cm = np.intersect1d(idx, ri)
            a = mem[np.searchsorted(idx, cm)]; b = rm[np.searchsorted(ri, cm)]; ok = (a >= 0) & (b >= 0)
            r["ARI_vs_standard"] = ARI(a[ok], b[ok])
            # also against the reference partition
            ref = partition(u).reindex(nodes[idx]).to_numpy(); ok2 = (mem >= 0) & ~pd.isna(ref)
            r["ARI_vs_reference"] = ARI(ref[ok2], mem[ok2])
            ldf = L.reindex(nodes[idx])[LENS10].copy()
            ldf["detection_frequency"] = pd.qcut(pd.Series(detf[idx]).rank(method="first"), 3, labels=["rare", "mid", "frequent"]).astype(str).to_numpy()
            for l in ldf.columns:
                lab = ldf[l].to_numpy(dtype=object); has = pd.notna(lab) & (mem >= 0)
                if has.sum() < 8 or len(set(lab[has])) < 2: continue
                av, q = ari_shuffle(mem[has], lab[has], rng, N_SHUFFLE); r[f"ARI {l}"] = av; r[f"above {l}"] = bool(av > q)
            rows.append(r)
        print(f"  {u}", flush=True)
    save(pd.DataFrame(rows), "detection_variants.csv")


# -------------------------
# Robustness: source vs fate (2.10.2)
# -------------------------
def physchem():
    f = PO / "physchem_continuous.csv"
    if f.exists(): return pd.read_csv(f, index_col=0)
    from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
    from rdkit.Chem import Crippen, rdMolDescriptors, Descriptors
    sk = pd.read_csv(IN / "compound_smiles.csv").drop_duplicates("compound").set_index("compound")
    rows = []
    for c in sorted(set(lens_table().index)):
        if c not in sk.index: continue
        m = Chem.MolFromSmiles(sk.loc[c, "SMILES"])
        if m is None: continue
        rows.append(dict(compound=c, logKow_crippen=Crippen.MolLogP(m), TPSA=rdMolDescriptors.CalcTPSA(m), MW=Descriptors.MolWt(m)))
    D = pd.DataFrame(rows).set_index("compound"); D.to_csv(f); return D

def step_source_fate():
    print("[source_fate]", flush=True)
    L = lens_table().copy(); D = physchem()
    fc = ["hydrophobicity_logKow", "mobility_Koc", "persistence"]
    L["fate_combined"] = L[fc].apply(lambda r: " | ".join(map(str, r)), axis=1); L.loc[L[fc].isna().any(axis=1), "fate_combined"] = np.nan
    B = N_PERM; srows, crows, grows, nrows = [], [], [], []
    for u in ALL:
        rng = np.random.default_rng(20261024 + ALL.index(u))
        def shuffle_within(lab, strata):
            out = np.array(lab, dtype=object).copy()
            for s in pd.unique(strata):
                i = np.where(strata == s)[0]; out[i] = rng.permutation(out[i])
            return out
        def strat_test(p, lens, stratum):
            lab = L[lens].reindex(p.index); st = L[stratum].reindex(p.index); m = lab.notna() & st.notna()
            if m.sum() < 10 or lab[m].nunique() < 2: return None
            pp, ll, ss = p[m].to_numpy(), lab[m].to_numpy(object), st[m].to_numpy()
            obs = ARI(pp, ll); ns = np.array([ARI(pp, shuffle_within(ll, ss)) for _ in range(B)])
            nu = np.array([ARI(pp, rng.permutation(ll)) for _ in range(B)])
            return dict(n=int(m.sum()), ARI=obs, q95_unstrat=np.quantile(nu, .95), p_unstrat=mc_p_upper(nu, obs),
                        null_mean_strat=ns.mean(), q95_strat=np.quantile(ns, .95), p_strat=mc_p_upper(ns, obs))
        def eta2(p, x):
            g = pd.Series(x).groupby(p).transform("mean").to_numpy(); return 1 - ((x - g) ** 2).sum() / ((x - x.mean()) ** 2).sum()
        def cont_test(p, prop, stratum="emission_route"):
            x = D[prop].reindex(p.index); st = L[stratum].reindex(p.index); m = x.notna() & st.notna()
            pp, xx, ss = p[m].to_numpy(), x[m].to_numpy(float), st[m].to_numpy(); obs = eta2(pp, xx)
            nu = np.array([eta2(pp, rng.permutation(xx)) for _ in range(B)])
            ns = np.array([eta2(pp, shuffle_within(xx, ss).astype(float)) for _ in range(B)])
            return dict(n=int(m.sum()), eta2=obs, null_mean_unstrat=nu.mean(), p_unstrat=mc_p_upper(nu, obs),
                        null_mean_strat=ns.mean(), p_strat=mc_p_upper(ns, obs))
        def ceiling(pp, ll, iters=4000):
            pp = np.asarray(pp); classes = pd.Series(ll).value_counts()
            order = sorted(range(len(pp)), key=lambda i: (-(pp == pp[i]).sum(), pp[i]))
            best = np.empty(len(pp), object); pos = 0
            for c, k in classes.items(): best[order[pos:pos + k]] = c; pos += k
            cur = ARI(pp, best)
            for _ in range(iters):
                i, j = rng.integers(len(pp), size=2)
                if best[i] == best[j]: continue
                best[i], best[j] = best[j], best[i]; v = ARI(pp, best)
                if v >= cur: cur = v
                else: best[i], best[j] = best[j], best[i]
            return cur
        p = partition(u)
        for f in FATE4:
            r = strat_test(p, f, "emission_route")
            if r: srows.append(dict(unit=u, test="fate | emission route", lens=f, stratum="emission_route", **r))
        for s in SOURCE4:
            for f in FATE4 + ["fate_combined"]:
                r = strat_test(p, s, f)
                if r: srows.append(dict(unit=u, test="source | fate", lens=s, stratum=f, **r))
        for prop in ["logKow_crippen", "TPSA", "MW"]:
            crows.append(dict(unit=u, property=prop, **cont_test(p, prop)))
        if u in MAIN:
            x = D.logKow_crippen.reindex(p.index)
            for lens in SOURCE4 + FATE4 + ["logKow_q4", "logKow_q7", "logKow_q17"]:
                lab = pd.qcut(x, int(lens[8:]), labels=False).astype(str) if lens.startswith("logKow_q") else L[lens].reindex(p.index)
                m = lab.notna() & (lab != "nan"); pp, ll = p[m].to_numpy(), lab[m].to_numpy(object)
                nul = [ARI(pp, rng.permutation(ll)) for _ in range(200)]
                grows.append(dict(unit=u, lens=lens, k=len(set(ll)), n=int(m.sum()), ARI=ARI(pp, ll), AMI=AMI(pp, ll),
                                  q95=np.quantile(nul, .95), ceiling=ceiling(pp, ll, 400 if ARGS.quick else 4000)))
            for st in SOURCE4:     # logKow within source/use classes
                r = cont_test(p, "logKow_crippen", st)
                nrows.append(dict(unit=u, stratum=st, eta2=r["eta2"], null_mean=r["null_mean_strat"], p=r["p_strat"]))
        print(f"  {u}", flush=True)
    save(pd.DataFrame(srows), "fate_stratified_tests.csv"); save(pd.DataFrame(crows), "fate_continuous_tests.csv")
    save(pd.DataFrame(grows), "fate_granularity_ceiling.csv"); save(pd.DataFrame(nrows), "logKow_nested_tests.csv")


# -------------------------
# Robustness: detection and non-detects (2.10.3)
# -------------------------
def step_detection_tests():
    print("[detection_tests]", flush=True)
    L = lens_table(); floor = pd.read_csv(RO / "compound_floor.csv").set_index("compound").mdl_half_ngL
    out_a, out_bc = [], []
    for u in ALL:
        rng = np.random.default_rng(20261024 + zlib.crc32(u.encode()) % 1000)
        def shuffle_within(lab, strata):
            out = np.array(lab, dtype=object).copy()
            for s in pd.unique(strata):
                i = np.where(strata == s)[0]; out[i] = rng.permutation(out[i])
            return out
        def test(mem, lab, strata=None, B=N_PERM):
            lab = np.asarray(lab, dtype=object); ok = (mem >= 0) & pd.notna(lab)
            if strata is not None: ok &= pd.notna(strata)
            if ok.sum() < 8 or len(set(lab[ok])) < 2: return np.nan, np.nan, np.nan
            m, l = mem[ok], lab[ok]; obs = ARI(m, l); st = np.asarray(strata, dtype=object)[ok] if strata is not None else None
            nul = np.array([ARI(m, shuffle_within(l, st) if st is not None else rng.permutation(l)) for _ in range(B)])
            return obs, np.quantile(nul, .95), mc_p_upper(nul, obs)
        X, raw = unit_matrices(u); nodes = np.array(X.columns); R = raw.to_numpy(); detf = (R > 0).mean(0)
        dft = pd.qcut(pd.Series(detf).rank(method="first"), 3, labels=["rare", "mid", "frequent"]).astype(str).to_numpy()
        Lu = L.reindex(nodes); ref = partition(u).reindex(nodes); mem = np.where(ref.notna(), ref.fillna(-1), -1).astype(int)
        # 1) detection-stratified shuffles, all units
        for s in SOURCE4:
            o, q, p = test(mem, Lu[s].to_numpy(), strata=dft); out_a.append(dict(unit=u, test="source | detection tertile", lens=s, ARI=o, q95=q, p=p))
            fr = np.where(detf >= 0.30, mem, -1)
            o, q, p = test(fr, Lu[s].to_numpy()); out_a.append(dict(unit=u, test="source, frequent compounds only", lens=s, ARI=o, q95=q, p=p, n=int((fr >= 0).sum())))
        o, q, p = test(mem, dft, strata=Lu.emission_route.to_numpy()); out_a.append(dict(unit=u, test="detection tertile | emission route", lens="detection_frequency", ARI=o, q95=q, p=p))
        o, q, p = test(mem, dft); out_a.append(dict(unit=u, test="detection tertile (unstratified)", lens="detection_frequency", ARI=o, q95=q, p=p))
        if u not in MAIN: continue
        # 2) random imputation, 3) random subsets, basins only
        A = network(u).loc[nodes, nodes].to_numpy(float); target = int((np.triu(A, 1) > 0).sum()); p_ = len(nodes)
        dens = target / (p_ * (p_ - 1) / 2); fl = floor.reindex(nodes).to_numpy(float)
        def run(Xm, idx, label, rep):
            pk = len(idx); tgt = target if pk == p_ else int(round(dens * pk * (pk - 1) / 2))
            W, E, _ = glasso_matched(corr(Xm[:, idx]), tgt); m = communities(W)
            r = dict(unit=u, variant=label, rep=rep, compounds=pk, edges=E)
            for s in SOURCE4 + ["detection_frequency"]:
                lab = (dft if s == "detection_frequency" else Lu[s].to_numpy())[idx]
                o, q, _ = test(m, lab, B=200); r[f"ARI {s}"] = o; r[f"above {s}"] = bool(o > q)
            out_bc.append(r); return m
        base = run(X.to_numpy(), np.arange(p_), "standard (MDL/2), edge-count matched", 0)
        for rep in range(1, N_REPS + 1):
            Xr = np.where(R > 0, np.log10(np.where(R > 0, R, 1)), rng.uniform(np.log10(fl / 5), np.log10(fl * 2), size=R.shape))  # MDL/10 .. MDL
            m = run(Xr, np.arange(p_), "random sub-MDL imputation", rep)
            ok = (m >= 0) & (base >= 0); out_bc[-1]["ARI_vs_standard"] = ARI(m[ok], base[ok])
        keep = np.where(detf >= 0.30)[0]; k = len(keep)
        run(X.to_numpy(), keep, "strict (>= 30 %)", 0)
        route = Lu.emission_route.fillna("NA").to_numpy()
        for rep in range(1, N_REPS + 1):
            run(X.to_numpy(), np.sort(rng.choice(p_, k, replace=False)), "random subset, same size", rep)
            idx = []
            for r_, cnt in pd.Series(route[keep]).value_counts().items():
                idx += list(rng.choice(np.where(route == r_)[0], cnt, replace=False))
            run(X.to_numpy(), np.sort(np.array(idx)), "random subset, same route composition", rep)
        print(f"  {u}", flush=True)
    A_ = pd.DataFrame(out_a); A_["sig"] = A_.p < 0.05
    save(A_, "detection_stratified_tests.csv"); save(pd.DataFrame(out_bc), "detection_imputation_subsets.csv")


# -------------------------
# Topology and node roles (2.4)
# -------------------------
def step_topology():
    # basins only; rewiring with 10 swaps per edge, node roles after Guimera & Amaral
    print("[topology]", flush=True)
    L = lens_table(); trows, nrows, erows, krows, nullrows = [], [], [], [], []
    def metrics(G):
        gc = G.subgraph(max(nx.connected_components(G), key=len))
        return dict(C=nx.transitivity(G), L=nx.average_shortest_path_length(gc), r=nx.degree_assortativity_coefficient(G))
    for u in MAIN:
        b = river(u); rng = np.random.default_rng(20261024 + MAIN.index(u))
        A = network(u); W = A.to_numpy(float); nm = list(A.index); G = nx.Graph()
        for i, j in zip(*np.nonzero(np.triu(W, 1))): G.add_edge(nm[i], nm[j], weight=W[i, j])
        part = partition(u).reindex(list(G.nodes)).to_dict(); n, m = G.number_of_nodes(), G.number_of_edges()
        obs = metrics(G); null = []
        for _ in range(N_TOPO):
            H = G.copy(); nx.double_edge_swap(H, nswap=10 * m, max_tries=10 ** 7, seed=int(rng.integers(1e9))); null.append(metrics(H))
        null = pd.DataFrame(null); nullrows += [dict(basin=b, kind="rewired", **r) for r in null.to_dict("records")]
        er = [nx.transitivity(nx.gnm_random_graph(n, m, seed=int(rng.integers(1e9)))) for _ in range(N_TOPO)]
        route = {v: L.emission_route.get(v, np.nan) for v in G}; lab = [v for v in G if isinstance(route[v], str)]
        Gl = G.subgraph(lab).copy(); nx.set_node_attributes(Gl, {v: route[v] for v in lab}, "route")
        r_route = nx.attribute_assortativity_coefficient(Gl, "route"); vals = [route[v] for v in lab]; perm = []
        for _ in range(N_TOPO):
            nx.set_node_attributes(Gl, dict(zip(lab, rng.permutation(vals))), "route"); perm.append(nx.attribute_assortativity_coefficient(Gl, "route"))
        mods = {}
        for v, c in part.items(): mods.setdefault(c, []).append(v)
        kin = {v: sum(1 for w in G[v] if part[w] == part[v]) for v in G}; z = {}
        for c, vs in mods.items():
            k = np.array([kin[v] for v in vs], float)
            for v in vs: z[v] = (kin[v] - k.mean()) / k.std() if k.std() > 0 else 0.0
        pc = {v: 1 - sum((x / G.degree(v)) ** 2 for x in pd.Series([part[w] for w in G[v]]).value_counts().values) for v in G}
        role = lambda zz, pp: "network hub" if zz > 2.5 and pp > 0.62 else ("module hub" if zz > 2.5 else ("connector" if pp > 0.62 else "peripheral"))
        btw = nx.betweenness_centrality(G)
        for v in G:
            nrows.append(dict(basin=b, compound=v, community=part[v], degree=G.degree(v), strength=G.degree(v, weight="weight"),
                              betweenness=btw[v], Zi=z[v], Pi=pc[v], role=role(z[v], pc[v]), emission_route=route[v],
                              use_group=L.use_group.get(v, np.nan), parent_or_TP=L.parent_or_TP.get(v, np.nan),
                              persistence=L.persistence.get(v, np.nan), mobility=L.mobility_Koc.get(v, np.nan)))
        for a, c in G.edges:
            erows.append(dict(basin=b, within_community=part[a] == part[c],
                              route_pair=" - ".join(sorted([str(route[a]), str(route[c])]))))
        zs = lambda k: (obs[k] - null[k].mean()) / null[k].std()
        trows.append(dict(basin=b, nodes=n, edges=m, C=obs["C"], C_null=null.C.mean(), z_C=zs("C"), C_ER=np.mean(er),
                          C_over_ER=obs["C"] / np.mean(er), C_over_null=obs["C"] / null.C.mean(),
                          L=obs["L"], L_null=null.L.mean(), z_L=zs("L"), r_deg=obs["r"], r_deg_null=null.r.mean(), z_r=zs("r"),
                          r_route=r_route, r_route_null=np.mean(perm), r_route_p=mc_p_upper(perm, r_route),
                          share_between=sum(part[a] != part[c] for a, c in G.edges) / m))
        # Kruskal-Wallis within the basin
        N = pd.DataFrame([r for r in nrows if r["basin"] == b])
        for var in ["degree", "Pi"]:
            for grp in ["emission_route", "persistence", "mobility", "parent_or_TP"]:
                g = [d[var].to_numpy() for _, d in N.dropna(subset=[grp]).groupby(grp) if len(d) >= 2]
                if len(g) >= 2:
                    H, pk = kruskal(*g)
                    krows.append(dict(basin=b, variable=var, grouping=grp, groups=len(g), H=H, p=pk,
                                      medians="; ".join(f"{k}: {d[var].median():.3g}" for k, d in N.dropna(subset=[grp]).groupby(grp))))
        print(f"  {u}", flush=True)
    save(pd.DataFrame(trows), "topology_basins.csv"); save(pd.DataFrame(nrows), "node_roles_basins.csv")
    save(pd.DataFrame(erows), "edge_classes_basins.csv"); save(pd.DataFrame(krows), "kruskal_wallis_basins.csv")
    save(pd.DataFrame(nullrows), "topology_nulls.csv")


# -------------------------
# Stress gradient (2.5)
# -------------------------
def step_gradient():
    # tested across the 10 CROSS units; basins (n = 5) descriptive only
    print("[gradient]", flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Q = pd.read_csv(PO / "modularity_null.csv"); S = pd.read_csv(RO / "stress_units.csv")
    nsites = UNITS.set_index("unit").n_sites
    fs = PO / "modularity_null_seeds.csv"
    seeds = pd.read_csv(fs) if fs.exists() and fs.stat().st_size > 10 else None
    def wls(x, y, w):
        X = np.column_stack([np.ones_like(x), x]); Wd = np.diag(w); b = np.linalg.solve(X.T @ Wd @ X, X.T @ Wd @ y)
        r = y - X @ b; n = len(x); s2 = (w * r ** 2).sum() / (n - 2); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ Wd @ X)))
        yb = (w * y).sum() / w.sum()
        return dict(slope=b[1], intercept=b[0], se_slope=se[1], p=2 * stats.t.sf(abs(b[1] / se[1]), n - 2), r2=1 - (w * r ** 2).sum() / (w * (y - yb) ** 2).sum())
    rows = []
    for setname, U in [("CROSS", CROSS), ("MAIN", MAIN)]:
        for tv in ["original", "corrected"]:
            st = S[S.tu_version == tv][["unit", "median"]]
            d = Q.merge(st, on="unit"); d = d[d.unit.isin(U)]; d["n_sites"] = d.unit.map(nsites)
            if len(d) < 4: continue
            rho, p = spearmanr(d["median"], d.delta_Q); rz, pz = spearmanr(d["median"], d.z_Q)
            f = wls(d["median"].to_numpy(float), d.delta_Q.to_numpy(float), d.n_sites.to_numpy(float))
            r = dict(unit_set=setname, tu_version=tv, n_units=len(d), rho_dQ=rho, p_dQ=p, rho_zQ=rz, p_zQ=pz,
                     **{f"wls_{k}": v for k, v in f.items()})
            if seeds is not None:
                rs = []
                for k, g in seeds.groupby("network_seed"):
                    g = g.merge(st, on="unit"); g = g[g.unit.isin(U)]
                    if len(g) == len(d): rs.append(spearmanr(g["median"], g.delta_Q))
                if rs: r.update(seed_rho_min=min(x[0] for x in rs), seed_rho_max=max(x[0] for x in rs),
                                seed_p_min=min(x[1] for x in rs), seed_p_max=max(x[1] for x in rs), n_seeds=len(rs))
            rows.append(r)
    G = save(pd.DataFrame(rows), "gradient_tests.csv")
    if G.empty: print("  fewer than 4 units -> no gradient test", flush=True); return
    # figure: CROSS units, both stress axes
    pal = {"Danube": "#0072B2", "Elbe": "#009E73", "Rhine": "#E69F00", "Tajo": "#D55E00", "Basque Country": "#CC79A7"}
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.4), dpi=300, sharey=True)
    for ax, tv, lab in [(axs[0], "original", "b"), (axs[1], "corrected", "c")]:
        d = Q.merge(S[S.tu_version == tv][["unit", "median"]], on="unit"); d = d[d.unit.isin(CROSS)]
        for bn, col in pal.items():
            s = d[d.unit.map(river) == bn]
            ax.scatter(s["median"], s.delta_Q, s=12 + 1.6 * s.unit.map(nsites), c=col, label=bn, alpha=.85, edgecolors="white", lw=.6)
        g = G[(G.unit_set == "CROSS") & (G.tu_version == tv)]
        if len(g): ax.text(*((.97, .97, ) if tv == "original" else (.04, .5)),
                           f"Spearman ρ = {g.rho_dQ.iloc[0]:.2f}, p = {g.p_dQ.iloc[0]:.2f}\nn = {int(g.n_units.iloc[0])} non-overlapping units",
                           transform=ax.transAxes, va="top", ha="right" if tv == "original" else "left", fontsize=7, color="0.25",
                           bbox=dict(fc="white", ec="none", alpha=.85, pad=1.5))
        ax.set_xscale("log"); ax.set_xlabel(("Median ΣTU, TRIDENT EC10" if tv == "original" else "Median ΣTU, corrected") + " (log)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False); ax.text(-0.02, 1.02, lab, transform=ax.transAxes, fontweight="bold", ha="right")
    axs[0].set_ylabel("Excess modularity ΔQ", fontsize=8)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower center", ncol=5, markerscale=.5)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(PO / "fig_gradient_deltaQ_vs_sumTU.png"); plt.close(fig)


# -------------------------
# Summary
# -------------------------
def step_summary():
    print("[summary]", flush=True)
    rows = []
    def add(key, setname, val): rows.append(dict(statistic=key, unit_set=setname, value=val))
    rd = lambda f: pd.read_csv(PO / f) if (PO / f).exists() else None
    q, v, o, mb, lt, sl, dv, ds, fs, ct = map(rd, ["modularity_null.csv", "vi_null.csv", "optimiser_agreement.csv", "mb_vs_glasso.csv",
                                                     "lens_tests.csv", "surrogate_lens_null.csv", "detection_variants.csv",
                                                     "detection_stratified_tests.csv", "fate_stratified_tests.csv", "fate_continuous_tests.csv"])
    for sn, U in [("MAIN", MAIN), ("CROSS", CROSS)]:
        if q is not None:
            d = q[q.unit.isin(U)]
            add("modularity null: units with p at its bound", sn, f"{int((d.p_mc_upper <= 1 / (d.B + 1) + 1e-12).sum())} of {len(d)}")
            add("modularity null: dQ range", sn, f"{d.delta_Q.min():.3f}-{d.delta_Q.max():.3f}")
            add("modularity null: z range", sn, f"{d.z_Q.min():.1f}-{d.z_Q.max():.1f}")
        if v is not None:
            d = v[v.unit.isin(U)]; add("VI null: units p <= 0.05", sn, f"{int((d.p_mc_left <= 0.05).sum())} of {len(d)}")
        if o is not None:
            d = o[o.unit.isin(U)]; add("Louvain vs Leiden reference ARI: median (range)", sn, f"{d.louvain_ARI_mean.median():.2f} ({d.louvain_ARI_mean.min():.2f}-{d.louvain_ARI_mean.max():.2f})")
        if mb is not None:
            d = mb[mb.unit.isin(U)]; add("MB: median Jaccard / median partition ARI", sn, f"{d.jaccard.median():.2f} / {d.partition_ARI.median():.2f}")
        if lt is not None:
            d = lt[lt.unit.isin(U) & (lt.partition == "reference")]
            add("lens test: exceedances (expected by chance)", sn, f"{int(d.above.sum())} of {len(d)} (~{0.05 * len(d):.0f})")
            for l in SRC6 + FATE4 + ["detection_frequency", "dominant_gradient"]:
                g = d[d.lens == l]; add(f"lens {l}: units above / median ARI", sn, f"{int(g.above.sum())}/{len(g)} / {g.ARI.median():.2f}")
            a = lt[lt.unit.isin(U) & (lt.partition == "adjusted")]
            for l in SOURCE4:
                g = a[a.lens == l]; add(f"covariate-adjusted {l}: units above", sn, f"{int(g.above.sum())}/{len(g)}")
        if sl is not None:
            d = sl[sl.unit.isin(U)]
            for l in ["emission_route", "source", "use_group", "pathway", "parent_family"]:
                g = d[d.lens == l]; add(f"surrogate lens null {l}: units q <= 0.05", sn, f"{int((g.q_BH_within_unit <= 0.05).sum())}/{len(g)}")
        if dv is not None:
            d = dv[dv.unit.isin(U)]
            add("Kendall: median ARI vs standard", sn, f"{d[d.network == 'kendall'].ARI_vs_standard.median():.2f}")
            ab = [c for c in d.columns if c.startswith("above ") and c != "above detection_frequency"]
            for nw in ["standard", "strict"]:
                g = d[d.network == nw]; add(f"{nw}: median units per chemical lens above chance", sn, f"{np.median([g[c].fillna(False).astype(bool).sum() for c in ab]):.1f}")
            add("rare-rare edge share (median) vs pair share", sn, f"{d[d.network == 'standard'].rare_rare_edge_share.median():.2f} vs {d[d.network == 'standard'].rare_rare_pair_share.median():.2f}")
        if ds is not None:
            d = ds[ds.unit.isin(U) & (ds.test == "source | detection tertile")]
            for l in SOURCE4: g = d[d.lens == l]; add(f"{l} | detection tertile: units p < 0.05", sn, f"{int(g.sig.sum())}/{len(g)}")
        if fs is not None:
            d = fs[fs.unit.isin(U)]
            for l in SOURCE4:
                g = d[(d.test == "source | fate") & (d.lens == l)]
                add(f"{l} | fate: units p <= 0.05 (all strata)", sn, f"{int(g.groupby('unit').p_strat.max().le(0.05).sum())}/{g.unit.nunique()}")
            f = d[d.test == "fate | emission route"]; add("fate | emission route: exceedances", sn, f"{int((f.ARI > f.q95_strat).sum())} of {len(f)} (~{0.05 * len(f):.1f})")
        if ct is not None:
            d = ct[ct.unit.isin(U)]
            for pr in ["logKow_crippen", "TPSA", "MW"]: add(f"continuous {pr}: units p_strat <= 0.05", sn, f"{int((d[d.property == pr].p_strat <= 0.05).sum())}/{len(U)}")
    pp = PO.parent / "R" / "unit_pairs_ari.csv"
    if pp.exists():
        P = pd.read_csv(pp)
        for rel in ["same_river", "different_river"]:
            g = P[P.in_cross & (P.relation == rel)].ARI
            add(f"spatial scale ARI, {rel} (CROSS pairs): median [IQR]", "CROSS", f"{g.median():.2f} [{g.quantile(.25):.2f}-{g.quantile(.75):.2f}], n = {len(g)}")
        g = P[P.relation == "nested"]; add("basin vs own section ARI", "MAIN", "; ".join(f"{a}~{b}: {x:.2f}" for a, b, x in zip(g.unit_1, g.unit_2, g.ARI)))
    T = save(pd.DataFrame(rows), "summary_cross_units.csv")
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 120)
    print(T.to_string(index=False))


if __name__ == "__main__":
    print(f"MAIN ({len(MAIN)}): {', '.join(MAIN)}\nCROSS ({len(CROSS)}): {', '.join(CROSS)}", flush=True)
    for s in STEPS:
        t0 = time.time(); globals()[f"step_{s}"](); print(f"[{s}] {time.time() - t0:.0f}s", flush=True)
