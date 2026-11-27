#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""analysis.py - toxic units and mixture risk (thesis Sections 2.5 and 3.7, Figure 12, Table 6).

Reads networks/inputs/ and networks/outputs/ (run the networks/ pipeline first) and writes
to mixture_risk/results/ and mixture_risk/figures/.

TU = concentration / EC10 (TRIDENT, algal growth), site sum-TU by concentration addition.
Corrected axis: DEET and methocarbamol dropped, caffeine EC10 = 10 mg/L.
Risk axis: the 182 node-set compounds, non-detects = 0. The same analyses with
non-detects = MDL/2 are written as *_sensitivity_mdl2.csv. The sanity check reproduces
the site sum-TU of 01_networks.R exactly.

Run:  python analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# -------------------------
# Paths and parameters
# -------------------------
ROOT = Path(__file__).resolve().parent
FA = ROOT.parent / "networks"
INP = FA / "inputs"
ROUT = FA / "outputs" / "R"
POUT = FA / "outputs" / "python"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# as in 01_networks.R
TUC_DROP = ["DEET", "Methocarbamol"]
TUC_EC10_OVERRIDE = {"Caffeine": 1e7}            # ng/L
DEFAULT_PSEUDO = 1.0                             # ng/L floor where no MDL known
RANDOM_SEED = 42
N_RANDOM = 500                                   # random-removal permutations
K_MAX = 50                                       # removal-curve depth
RQ_SOFT = 0.1                                    # conservative chronic screening level
# non-detects = 0 in every TU calculation, MDL/2 only as sensitivity
ND_PRIMARY = "zeros"

BASIN_ORDER = ["Rhine", "Elbe", "Danube", "Tajo", "Basque Country internal basins"]
BASIN_SHORT = {"Rhine": "Rhine", "Elbe": "Elbe", "Danube": "Danube",
               "Tajo": "Tajo", "Basque Country internal basins": "Basque"}
ROLE_SHORT = {"Basque Country": "Basque"}
BASIN_COLORS = {"Rhine": "#2166ac", "Elbe": "#4dac26", "Danube": "#762a83",
                "Tajo": "#d6604d", "Basque": "#e08214"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "figure.dpi": 110, "savefig.dpi": 400, "savefig.bbox": "tight",
})

log = []


def note(msg):
    log.append(msg)
    print(msg)


# -------------------------
# 0. Load the data (as in 01_networks.R)
# -------------------------
def load_concentrations():
    # compounds x sites, ng/L, non-detects = 0
    ab = pd.read_excel(INP / "Finckh_Carmona_2023_PANGAEA_R1.xlsx",
                       sheet_name="A_B_results", header=None)
    name_row = ab.index[ab[0] == "Name"][0]
    data_rows = range(name_row + 1, len(ab))
    eus_cols = [c for c in ab.columns
                if str(ab.loc[name_row, c]).startswith("EUS_")]
    conc = ab.loc[data_rows, eus_cols].apply(pd.to_numeric, errors="coerce")
    conc.index = ab.loc[data_rows, 0].astype(str)
    conc.columns = [str(x) for x in ab.loc[name_row, eus_cols]]
    conc = conc[~conc.index.duplicated(keep="first")]
    return conc.fillna(0.0)


def load_mdl_half(compounds):
    # matched by InChIKey, then by name; 1 ng/L where unmatched
    mdl = pd.read_csv(INP / "MDL_CECs_summary.csv")
    by_ik = dict(zip(mdl["inchikey"].str.upper().str.strip(), mdl["mdl_value_ng_L"]))
    by_nm = dict(zip(mdl["chemical_name"].str.lower().str.strip(), mdl["mdl_value_ng_L"]))
    out = pd.Series(np.nan, index=compounds)
    # InChIKey is column 5
    ab = pd.read_excel(INP / "Finckh_Carmona_2023_PANGAEA_R1.xlsx",
                       sheet_name="A_B_results", header=None)
    name_row = ab.index[ab[0] == "Name"][0]
    ikeys = ab.loc[name_row + 1:, 5].astype(str).values
    cnames = ab.loc[name_row + 1:, 0].astype(str).values
    ik_map = {}
    for nm, ik in zip(cnames, ikeys):
        if nm not in ik_map:
            ik_map[nm] = "" if not isinstance(ik, str) else ik
    n_ik = 0
    for c in compounds:
        ik = ik_map.get(c, "")
        if ik.upper() in by_ik:
            out[c] = by_ik[ik.upper()] / 2
            n_ik += 1
        elif c.lower() in by_nm:
            out[c] = by_nm[c.lower()] / 2
    out = out.fillna(DEFAULT_PSEUDO)
    return out, n_ik


def load_ec10():
    # first mapping row per compound, same lookup as in R
    pred = pd.read_csv(INP / "TRIDENT_prediction_results_EC10_GRO.csv")
    mapping = pd.read_csv(INP / "Danube_TRIDENT_mapping.csv")
    smi_to_ec10 = {}
    for smi, ec in zip(pred["SMILES"], pred["predictions (mg/L)"]):
        if smi not in smi_to_ec10:
            smi_to_ec10[smi] = ec
    ec10 = {}
    for name, smi in zip(mapping["cmpdname"], mapping["SMILES"]):
        if name not in ec10:
            v = smi_to_ec10.get(smi, np.nan)
            if np.isfinite(v):
                ec10[name] = v * 1e6              # mg/L -> ng/L
    return ec10


def build_tu_matrices(conc, mdl_half, ec10):
    have = [c for c in conc.index if c in ec10]
    note(f"[prep] {conc.shape[0]} compounds in workbook, {len(have)} with usable "
         f"TRIDENT EC10 across {conc.shape[1]} sites")

    ec10_used = {c: ec10[c] for c in have}
    for c, v in TUC_EC10_OVERRIDE.items():
        if c in ec10_used:
            ec10_used[c] = v

    def tu_of(compounds, impute, ec10_axis):
        sub = conc.loc[compounds]
        c = sub.copy()
        if impute == "mdl2":
            floor = mdl_half.loc[c.index].values[:, None]
            c = c.mask(c.values == 0, np.broadcast_to(floor, c.shape))
        return c.div(pd.Series(ec10_axis)[c.index], axis=0).fillna(0.0)

    return {
        # original axis: full compound set, raw TRIDENT EC10s, non-detects = 0
        "original_zeros": tu_of(have, "zeros", ec10),
        # corrected axes: DEET/Methocarbamol dropped, Caffeine EC10 overridden
        "corrected_zeros": tu_of([c for c in have if c not in TUC_DROP],
                                 "zeros", ec10_used),
        "corrected_mdl2": tu_of([c for c in have if c not in TUC_DROP],
                                "mdl2", ec10_used),
    }, ec10_used


def load_aux():
    units = pd.read_csv(ROUT / "units.csv")
    unit_sites = pd.read_csv(ROUT / "unit_sites.csv")
    sites = pd.read_csv(ROUT / "sites.csv")
    table1 = pd.read_csv(ROUT / "table1_network_summary.csv")
    part = pd.read_csv(ROUT / "partitions" / "seed_42.csv")
    floor_tab = pd.read_csv(ROUT / "compound_floor.csv")
    roles = pd.read_csv(POUT / "node_roles_basins.csv")
    lens = pd.read_csv(INP / "lens_table.csv")
    ref_tu = pd.read_csv(ROUT / "sites_sumTU.csv")
    return units, unit_sites, sites, table1, part, floor_tab, roles, lens, ref_tu


# -------------------------
# Analysis 0: sanity check against the R sum-TU
# -------------------------
def sanity_check(tu_orig0, tu_corr0, ref_tu):
    rep_o = tu_orig0.sum(axis=0)
    rep_c = tu_corr0.sum(axis=0)
    ref = ref_tu.set_index("site_id")
    common = [s for s in ref.index if s in rep_o.index]
    d_o = float(np.max(np.abs(rep_o[common].values - ref.loc[common, "sumTU_original"].values)))
    d_c = float(np.max(np.abs(rep_c[common].values - ref.loc[common, "sumTU_corrected"].values)))
    share = tu_orig0.sum(axis=1) / tu_orig0.values.sum()
    key = [c for c in TUC_DROP if c in share.index]
    deet_share = float(share["DEET"]) if "DEET" in share.index else np.nan
    meth_share = float(share["Methocarbamol"]) if "Methocarbamol" in share.index else np.nan
    tab = pd.DataFrame({
        "check": ["n_sites_reproduced", "max_abs_diff_sumTU_original",
                  "max_abs_diff_sumTU_corrected", "DEET_share_of_total_sumTU",
                  "Methocarbamol_share_of_total_sumTU", "DEET_plus_Methocarbamol_share"],
        "value": [len(common), d_o, d_c, deet_share, meth_share, deet_share + meth_share],
    })
    tab.to_csv(RESULTS / "sanity_check.csv", index=False)
    note(f"[sanity] reproduced {len(common)} sites; max |diff| original {d_o:.2e}, "
         f"corrected {d_c:.2e}")
    note(f"[sanity] DEET + Methocarbamol = {100 * (deet_share + meth_share):.1f} % of "
         f"the original summed sumTU (thesis quote: 94.4 %)")
    return tab


# -------------------------
# Analysis 1: site-level risk per basin
# -------------------------
def site_risk(tu, unit_sites, sites_meta, write=True):
    sumtu = tu.sum(axis=0)
    maxtu = tu.max(axis=0)
    df = pd.DataFrame({"site_id": sumtu.index, "sumTU": sumtu.values,
                       "maxTU": maxtu.values})
    df["ratio_sumtu_maxtu"] = df["sumTU"] / df["maxTU"].replace(0, np.nan)
    df = df.merge(sites_meta[["site_id", "river_basin"]], on="site_id", how="left")
    df["basin"] = df["river_basin"].map(BASIN_SHORT).fillna(df["river_basin"])
    keep_units = unit_sites["site_id"]
    df = df[df["site_id"].isin(keep_units)].copy()

    rows = []
    for b in BASIN_ORDER:
        d = df[df["river_basin"] == b]
        r = d["ratio_sumtu_maxtu"]
        rows.append({
            "basin": BASIN_SHORT[b], "n_sites": len(d),
            "median_sumTU": d["sumTU"].median(),
            "q1_sumTU": d["sumTU"].quantile(0.25),
            "q3_sumTU": d["sumTU"].quantile(0.75),
            "mean_sumTU": d["sumTU"].mean(),
            "median_maxTU": d["maxTU"].median(),
            "pct_sites_RQ_gt_1": 100 * (d["sumTU"] > 1).mean(),
            "pct_sites_RQ_gt_0.1": 100 * (d["sumTU"] > RQ_SOFT).mean(),
            "mean_ratio_sumTU_maxTU": r.mean(),
            "median_ratio_sumTU_maxTU": r.median(),
            "pct_sites_ratio_gt_2": 100 * (r > 2).mean(),
            "n_sites_maxTU_ge_RQ1": int((d["maxTU"] >= 1).sum()),
        })
    tab = pd.DataFrame(rows)
    if write:                                   # only the primary axis is written
        df.to_csv(RESULTS / "site_level_risk_sites.csv", index=False)
        tab.to_csv(RESULTS / "site_level_risk.csv", index=False)
    return df, tab


def axis_comparison(axes, unit_sites, sites_meta):
    rows = []
    for label, tu in axes.items():
        _, tab = site_risk(tu, unit_sites, sites_meta, write=False)
        tab.insert(0, "axis", label)
        rows.append(tab)
    comp = pd.concat(rows)
    comp.to_csv(RESULTS / "axis_comparison.csv", index=False)
    return comp


# -------------------------
# Analysis 2: risk by community
# -------------------------
def community_risk(tu, part, lens, unit_sites, node_set):
    comp_out, site_out = [], []
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        sites_b = unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
        sites_b = [s for s in sites_b if s in tu.columns]
        p = part[(part["unit"] == unit)].set_index("compound")
        routes = lens.set_index("compound")["emission_route"]
        tu_b = tu[sites_b]
        # community assignment: partition community, else 'not in node set'
        comm = {}
        for c in tu_b.index:
            if c in p.index and bool(p.loc[c, "connected"]):
                comm[c] = f"C{p.loc[c, 'community_R']}"
            elif c in p.index:
                comm[c] = f"isolated: {c}"
            elif c in node_set:
                comm[c] = "in node set, unassigned"
            else:
                comm[c] = "outside node set"
        tu_b = tu_b.copy()
        tu_b["community"] = pd.Series(comm)
        tu_long = tu_b.drop(columns=["community"]).groupby(tu_b["community"]).sum()
        tot = tu_long.values.sum()
        n_by_comm = tu_b.groupby("community").size()
        conn_by_comm = (tu_b.join(p[["connected"]], how="left")
                        .groupby("community")["connected"].sum())
        route_by_comp = {}
        for c, k in comm.items():
            route_by_comp.setdefault(k, []).append(routes.get(c, "unassigned"))
        order = tu_long.sum(axis=1).sort_values(ascending=False)
        cum, cum_share = 0.0, {}
        for k in order.index:
            cum += order[k] / tot
            cum_share[k] = cum
            comp_out.append({
                "basin": BASIN_SHORT[b], "community": k,
                "n_compounds": int(n_by_comm[k]),
                "n_connected": int(conn_by_comm.get(k, 0)),
                "sum_TU": float(order[k]),
                "share_of_sumTU": float(order[k] / tot),
                "cumulative_share_ranked": float(cum_share[k]),
                "rank": int(list(order.index).index(k) + 1),
                "dominant_route_by_compounds": pd.Series(route_by_comp[k]).mode()[0],
                "share_wastewater_compounds":
                    float(np.mean([r == "wastewater" for r in route_by_comp[k]])),
            })
        # per-site breadth: min #communities to cover >50 % of site sumTU
        for s in sites_b:
            v = tu_long[s]
            sv = v.sort_values(ascending=False) / v.sum() if v.sum() > 0 else v * 0
            cumv, n50 = 0.0, 0
            for sh in sv.values:
                cumv += sh
                n50 += 1
                if cumv > 0.5:
                    break
            site_out.append({
                "site_id": s, "basin": BASIN_SHORT[b], "sumTU": float(v.sum()),
                "n_communities_to_50pct": n50,
                "top_community_share": float(sv.iloc[0]),
                "n_communities_present": int((v > 0).sum()),
            })
    comp_tab = pd.DataFrame(comp_out)
    site_tab = pd.DataFrame(site_out)
    comp_tab.to_csv(RESULTS / "community_tu_share.csv", index=False)
    site_tab.to_csv(RESULTS / "site_community_breadth.csv", index=False)

    summ = (site_tab.groupby("basin")
            .agg(n_sites=("site_id", "size"),
                 median_n_communities_to_50pct=("n_communities_to_50pct", "median"),
                 mean_n_communities_to_50pct=("n_communities_to_50pct", "mean"),
                 mean_top_community_share=("top_community_share", "mean"),
                 median_sumTU=("sumTU", "median"))
            .reset_index())
    summ["basin"] = pd.Categorical(summ["basin"], BASIN_SHORT.values(), ordered=True)
    summ = summ.sort_values("basin")
    summ.to_csv(RESULTS / "site_community_summary.csv", index=False)
    return comp_tab, site_tab, summ


# -------------------------
# Analysis 3: risk vs network position
# -------------------------
def risk_vs_degree(tu, part, roles, node_set, unit_sites):
    rows = []
    degrees = {}
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        sites_b = [s for s in unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
                   if s in tu.columns]
        # degree from the seed-42 adjacency matrix (0 for isolates)
        W = pd.read_csv(ROUT / "networks" / "seed_42" / f"{unit}.csv", index_col=0)
        deg = (W > 0).sum(axis=1)
        degrees[BASIN_SHORT[b]] = deg
        tot_tu = tu[sites_b].values.sum()
        tu_sum = tu[sites_b].sum(axis=1)
        r_b = roles[roles["basin"].map(lambda x: ROLE_SHORT.get(x, x))
                    == BASIN_SHORT[b]].set_index("compound")
        for c in node_set:
            share = float(tu_sum.get(c, 0.0) / tot_tu)
            row = {"basin": BASIN_SHORT[b], "compound": c,
                   "sum_TU": float(tu_sum.get(c, 0.0)),
                   "share_of_basin_sumTU": share,
                   "degree": int(deg.get(c, 0)),
                   "in_node_set": True}
            if c in r_b.index:
                row.update({"role": r_b.loc[c, "role"], "Zi": r_b.loc[c, "Zi"],
                            "Pi": r_b.loc[c, "Pi"], "strength": r_b.loc[c, "strength"],
                            "connected": deg.get(c, 0) > 0})
            else:
                row.update({"role": "not connected" if deg.get(c, 0) == 0 else "unmapped",
                            "Zi": np.nan, "Pi": np.nan, "strength": np.nan,
                            "connected": deg.get(c, 0) > 0})
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "risk_vs_degree.csv", index=False)

    sp = []
    for b in BASIN_SHORT.values():
        d = tab[tab["basin"] == b]
        for scope, dd in [("all_node_set", d),
                          ("connected_only", d[d["role"].isin(
                              ["peripheral", "connector", "module hub"])])]:
            rho, p = stats.spearmanr(dd["degree"], dd["share_of_basin_sumTU"])
            sp.append({"basin": b, "scope": scope, "n": len(dd),
                       "spearman_rho": rho, "p_value": p})
    sp = pd.DataFrame(sp)
    sp.to_csv(RESULTS / "spearman_degree_tu.csv", index=False)

    role_tab = (tab[tab["role"].isin(["peripheral", "connector", "module hub"])]
                .groupby(["basin", "role"])
                .agg(n=("compound", "size"),
                     mean_share=("share_of_basin_sumTU", "mean"),
                     total_share=("share_of_basin_sumTU", "sum"),
                     mean_degree=("degree", "mean"))
                .reset_index())
    role_tab.to_csv(RESULTS / "role_tu_summary.csv", index=False)
    return tab, sp, role_tab, degrees


# -------------------------
# Analysis 4: removal curves
# -------------------------
def removal_curves(tu, degrees, node_set, unit_sites):
    rng = np.random.default_rng(RANDOM_SEED)
    curves, summary = [], []
    node_list = sorted(node_set)
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        sites_b = [s for s in unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
                   if s in tu.columns]
        tot = float(tu[sites_b].values.sum())
        tu_sum = tu[sites_b].sum(axis=1)
        deg = degrees[BASIN_SHORT[b]]
        # removal pool = node set compounds in the unit network
        pool = [c for c in node_list if c in tu_sum.index and c in deg.index]
        rank_tu = tu_sum[pool].sort_values(ascending=False).index.tolist()
        rank_deg = deg[pool].sort_values(ascending=False, kind="mergesort").index.tolist()

        def cum_share(ranking):
            s = tu_sum[ranking[:K_MAX]].cumsum() / tot
            return [float(s.iloc[k]) for k in range(min(K_MAX, len(s)))]

        c_tu, c_deg = cum_share(rank_tu), cum_share(rank_deg)
        rand = np.zeros((N_RANDOM, K_MAX))
        for i in range(N_RANDOM):
            perm = rng.permutation(pool)
            rand[i, :] = (tu_sum[perm[:K_MAX]].cumsum() / tot).values[:K_MAX]
        c_rand = rand.mean(axis=0)
        for k in range(K_MAX):
            curves.append({"basin": BASIN_SHORT[b], "k": k + 1,
                           "by_TU": c_tu[k] if k < len(c_tu) else np.nan,
                           "by_degree": c_deg[k] if k < len(c_deg) else np.nan,
                           "by_random_mean": c_rand[k],
                           "by_random_p02": np.percentile(rand[:, k], 2.5),
                           "by_random_p98": np.percentile(rand[:, k], 97.5)})
        k10 = 9
        auc_tu = np.trapezoid(c_tu)
        auc_deg = np.trapezoid(c_deg)
        summary.append({
            "basin": BASIN_SHORT[b], "n_pool": len(pool),
            "share_top10_by_TU": c_tu[k10],
            "share_top10_by_degree": c_deg[k10],
            "share_top10_by_random_mean": float(c_rand[k10]),
            "gap_top10_TU_minus_degree": c_tu[k10] - c_deg[k10],
            "relative_AUC_gap": (auc_tu - auc_deg) / auc_tu,
            "share_top1_by_TU": c_tu[0], "share_top1_by_degree": c_deg[0],
        })
    cur = pd.DataFrame(curves)
    summ = pd.DataFrame(summary)
    cur.to_csv(RESULTS / "removal_curves.csv", index=False)
    summ.to_csv(RESULTS / "removal_summary.csv", index=False)
    return cur, summ


# -------------------------
# Analysis 5: risk by emission route
# -------------------------
def emission_routes(tu, lens, node_set, unit_sites):
    rows = []
    route_map = lens.set_index("compound")["emission_route"].to_dict()
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        sites_b = [s for s in unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
                   if s in tu.columns]
        tu_b = tu[sites_b].copy()
        tu_b["route"] = [route_map.get(c, "outside node set") for c in tu_b.index]
        tot = tu_b.drop(columns="route").values.sum()
        g = tu_b.drop(columns="route").groupby(tu_b["route"]).sum().sum(axis=1)
        for route, val in g.items():
            rows.append({"basin": BASIN_SHORT[b], "route": route,
                         "sum_TU": float(val), "share_of_sumTU": float(val / tot)})
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "emission_route_share.csv", index=False)
    return tab


# -------------------------
# Figures
# -------------------------
def fig_risk_by_basin(risk_tab, routes_tab):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    basins = risk_tab["basin"].tolist()
    x = np.arange(len(basins))
    w = 0.38
    b1 = ax1.bar(x - w / 2, risk_tab["pct_sites_RQ_gt_0.1"], w,
                 color=[BASIN_COLORS[b] for b in basins], alpha=0.55,
                 label=f"RQ$^{{mix}}$ > {RQ_SOFT:g}")
    b2 = ax1.bar(x + w / 2, risk_tab["pct_sites_RQ_gt_1"], w,
                 color=[BASIN_COLORS[b] for b in basins],
                 label="RQ$^{mix}$ > 1")
    for bars in (b1, b2):
        for r in bars:
            ax1.annotate(f"{r.get_height():.0f}", (r.get_x() + r.get_width() / 2,
                         r.get_height()), ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x, basins)
    ax1.set_ylabel("sites (%)")
    ax1.set_ylim(0, 109)
    ax1.legend(frameon=False, loc="upper right", fontsize=8)
    ax1.set_xlabel("basin")
    ax1.text(-0.16, 1.02, "a", transform=ax1.transAxes, fontweight="bold")

    order = ["wastewater", "agriculture", "industrial/other", "urban runoff",
             "outside node set"]
    colors = {"wastewater": "#7b3294", "agriculture": "#4dac26",
              "industrial/other": "#636363", "urban runoff": "#d8b365",
              "outside node set": "#c7e9c0"}
    piv = routes_tab.pivot_table(index="basin", columns="route",
                                 values="share_of_sumTU", fill_value=0)
    piv = piv.reindex([BASIN_SHORT[b] for b in BASIN_ORDER])
    bottoms = np.zeros(len(piv))
    for r_ in order:
        if r_ not in piv.columns:
            continue
        vals = 100 * piv[r_].values
        ax2.bar(piv.index, vals, 0.62, bottom=bottoms, color=colors[r_],
                label=r_.replace("outside node set", "other / not in node set"))
        for i, (v, bot) in enumerate(zip(vals, bottoms)):
            if v > 6:
                ax2.text(i, bot + v / 2, f"{v:.0f}", ha="center", va="center",
                         fontsize=7.5, color="white" if r_ == "wastewater" else "black")
        bottoms += vals
    ax2.set_ylabel("share of basin $\\Sigma$TU (%)")
    ax2.set_ylim(0, 100)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax2.set_xlabel("basin")
    ax2.text(-0.14, 1.02, "b", transform=ax2.transAxes, fontweight="bold")
    fig.savefig(FIGURES / "risk_by_basin.png")
    plt.close(fig)


def fig_community_tu(comp_tab):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    basins = [BASIN_SHORT[b] for b in BASIN_ORDER]
    palette = (plt.cm.tab20(np.linspace(0, 1, 20)))
    comp_colors = {f"C{i}": palette[i - 1] for i in range(1, 13)}
    comp_colors["outside node set"] = "#bdbdbd"
    comp_colors["in node set, unassigned"] = "#f0f0f0"
    y = np.arange(len(basins))[::-1]
    for yi, b in zip(y, basins):
        d = comp_tab[comp_tab["basin"] == b].sort_values("rank")
        left = 0.0
        for _, row in d.iterrows():
            v = 100 * row["share_of_sumTU"]
            ax.barh(yi, v, 0.62, left=left,
                    color=comp_colors.get(row["community"], "#dddddd"),
                    edgecolor="white", linewidth=0.4)
            if v > 5:
                ax.text(left + v / 2, yi, row["community"], ha="center",
                        va="center", fontsize=7,
                        color="white" if row["community"] in ("C1", "C2") else "black")
            left += v
        top3 = d[d["rank"] <= 3]["share_of_sumTU"].sum()
        ax.text(101, yi, f"{100 * top3:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y, basins)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of basin $\\Sigma$TU (%)   (right margin: cumulative top-3 share)")
    ax.spines["right"].set_visible(True)
    fig.savefig(FIGURES / "community_tu_share.png")
    plt.close(fig)


def fig_risk_vs_degree(rv_tab, sp_tab):
    fig, axes = plt.subplots(1, 5, figsize=(9.2, 2.6), sharey=True)
    role_colors = {"module hub": "#d73027", "connector": "#fc8d59",
                 "peripheral": "#92c5de", "not connected": "#cccccc"}
    for ax, b in zip(axes, [BASIN_SHORT[x] for x in BASIN_ORDER]):
        d = rv_tab[rv_tab["basin"] == b].copy()
        d["share_plot"] = d["share_of_basin_sumTU"] + 1e-6
        for role, col in role_colors.items():
            dd = d[d["role"] == role]
            ax.scatter(dd["degree"], dd["share_plot"] * 100, s=9, color=col,
                       alpha=0.75, linewidths=0, label=role)
        rho = sp_tab[(sp_tab["basin"] == b) & (sp_tab["scope"] == "all_node_set")]
        ax.annotate(f"$\\rho_s$ = {rho['spearman_rho'].values[0]:.2f}",
                    (0.04, 0.94), xycoords="axes fraction", fontsize=8)
        ax.set_yscale("log")
        ax.set_xlabel("degree")
        ax.set_title(b, fontsize=9)
        ax.set_ylim(8e-5, 60)
    axes[0].set_ylabel("share of basin $\\Sigma$TU (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.savefig(FIGURES / "risk_vs_degree.png")
    plt.close(fig)


def fig_removal(cur_tab, summ_tab):
    fig, axes = plt.subplots(1, 5, figsize=(9.4, 3.0), sharey=True)
    fig.subplots_adjust(wspace=0.18, bottom=0.30)
    ks = np.arange(1, K_MAX + 1)
    for ax, b in zip(axes, [BASIN_SHORT[x] for x in BASIN_ORDER]):
        d = cur_tab[cur_tab["basin"] == b]
        ax.plot(ks, 100 * d["by_TU"], color="#2166ac", lw=1.8,
                label="ranked by TU contribution")
        ax.plot(ks, 100 * d["by_degree"], color="#d6604d", lw=1.6, ls="--",
                label="ranked by network degree")
        ax.fill_between(ks, 100 * d["by_random_p02"], 100 * d["by_random_p98"],
                        color="#bdbdbd", alpha=0.6, lw=0)
        ax.plot(ks, 100 * d["by_random_mean"], color="#636363", lw=1.1, ls=":",
                label="random (mean of 500, 95% band)")
        s = summ_tab[summ_tab["basin"] == b].iloc[0]
        ax.annotate(f"top-10: TU {100 * s['share_top10_by_TU']:.0f}%\n"
                    f"deg {100 * s['share_top10_by_degree']:.0f}%",
                    (0.97, 0.04), xycoords="axes fraction", ha="right", fontsize=7.5)
        ax.set_title(b, fontsize=9)
    fig.text(0.53, 0.065, "top-$k$ compounds removed", ha="center")
    axes[0].set_ylabel("cumulative $\\Sigma$TU captured (%)")
    axes[0].set_ylim(0, 102)
    handles, labels_ = axes[0].get_legend_handles_labels()
    seen, h2, l2 = set(), [], []
    for h, l in zip(handles, labels_):
        if l not in seen:
            seen.add(l)
            h2.append(h)
            l2.append(l)
    fig.legend(h2, l2, frameon=False, fontsize=7.5, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIGURES / "removal_curves.png")
    plt.close(fig)


def fig12_removal_thesis(cur_tab, summ_tab):
    # Figure 12
    order = [("Danube", "Danube"), ("Elbe", "Elbe"), ("Rhine", "Rhine"), ("Tajo", "Tajo"),
             ("Basque", "Basque Country")]
    with plt.rc_context({"font.family": "Arial" if "Arial" in {f.name for f in matplotlib.font_manager.fontManager.ttflist} else "DejaVu Sans",
                         "font.size": 9}):
        fig, axes = plt.subplots(1, 5, figsize=(6.6, 2.65), sharey=True)
        fig.subplots_adjust(wspace=0.22, left=0.08, right=0.99, top=0.70, bottom=0.30)
        ks = np.arange(1, K_MAX + 1)
        for i, (ax, (b, lab)) in enumerate(zip(axes, order)):
            d = cur_tab[cur_tab["basin"] == b]
            ax.fill_between(ks, 100 * d["by_random_p02"], 100 * d["by_random_p98"], color="#d9d9d9", lw=0)
            ax.plot(ks, 100 * d["by_random_mean"], color="#444444", lw=1.0, ls=":")
            ax.plot(ks, 100 * d["by_degree"], color="#D55E00", lw=1.5, ls="--")
            ax.plot(ks, 100 * d["by_TU"], color="#0072B2", lw=2.0)
            ax.axvline(10, color="#888888", lw=0.7, zorder=0)
            s = summ_tab[summ_tab["basin"] == b].iloc[0]
            ax.text(0.0, 1.30, f"{'abcde'[i]}  {lab}", transform=ax.transAxes, fontweight="bold", fontsize=10)
            ax.text(0.0, 1.04, f"Top 10 by TU: {100 * s['share_top10_by_TU']:.0f} %\n"
                    f"Top 10 by degree: {100 * s['share_top10_by_degree']:.0f} %",
                    transform=ax.transAxes, fontsize=7, color="#555555", va="bottom")
            ax.set_xticks([0, 10, 25, 50]); ax.set_xlim(0, 50); ax.set_ylim(0, 102)
            ax.set_yticks([0, 25, 50, 75, 100])
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("Basin \u2211TU captured (%)")
        fig.text(0.535, 0.17, "Number of compounds removed (k)", ha="center")
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        h = [Line2D([], [], color="#0072B2", lw=2.0, label="Ranked by TU contribution"),
             Line2D([], [], color="#D55E00", lw=1.5, ls="--", label="Ranked by network degree"),
             Line2D([], [], color="#444444", lw=1.0, ls=":", label="Random order (mean of 500)"),
             Patch(color="#d9d9d9", label="Random, 2nd\u201398th percentile")]
        fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.535, -0.03))
        fig.savefig(FIGURES / "fig12_removal_curves.png", dpi=400, facecolor="white")
        plt.close(fig)


def fig_site_mixture(site_tab):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    basins = [BASIN_SHORT[b] for b in BASIN_ORDER]
    data = [site_tab[site_tab["basin"] == b]["ratio_sumtu_maxtu"].dropna()
            for b in basins]
    parts = ax.violinplot(data, positions=range(len(basins)), showextrema=False,
                          widths=0.8)
    for pc, b in zip(parts["bodies"], basins):
        pc.set_facecolor(BASIN_COLORS[b])
        pc.set_alpha(0.55)
        pc.set_edgecolor("none")
    rng = np.random.default_rng(7)
    for i, (d, b) in enumerate(zip(data, basins)):
        jitter = rng.normal(i, 0.05, len(d))
        ax.scatter(jitter, d, s=5, color=BASIN_COLORS[b], alpha=0.45,
                   linewidths=0, zorder=3)
        med = d.median()
        ax.hlines(med, i - 0.28, i + 0.28, color="black", lw=1.4, zorder=4)
        ax.annotate(f"{med:.1f}", (i + 0.30, med), fontsize=7.5, va="center")
    ax.axhline(2, color="#636363", lw=0.8, ls=":")
    ax.text(0.02, 0.96, "dotted line = 2: the top substance carries\n< 50% of the "
            " site's risk", transform=ax.transAxes, fontsize=7, va="top",
            color="#636363")
    ax.set_xticks(range(len(basins)), basins)
    ax.set_ylabel("$\\Sigma$TU / max single-substance TU")
    ax.set_ylim(0, 26)
    fig.savefig(FIGURES / "site_mixture.png")
    plt.close(fig)


# -------------------------
# Main
# -------------------------
def main():
    note("== mixture-risk analysis ==")
    conc = load_concentrations()
    mdl_half, n_ik = load_mdl_half(conc.index)
    note(f"[prep] MDL/2 matched by InChIKey for {n_ik} of {len(conc.index)} compounds; "
         f"pseudo-floor {DEFAULT_PSEUDO:g} ng/L for the rest")
    ec10 = load_ec10()
    tus, ec10_used = build_tu_matrices(conc, mdl_half, ec10)
    (units, unit_sites, sites_meta, table1, part, floor_tab,
     roles, lens, ref_tu) = load_aux()
    node_set = sorted(floor_tab.loc[floor_tab["in_node_set"] == True, "compound"])
    assert len(node_set) == 182, len(node_set)

    sanity_check(tus["original_zeros"], tus["corrected_zeros"], ref_tu)

    # risk axis = the 182 node-set compounds
    tu_full = tus["corrected_mdl2"]        # all compounds with EC10, MDL/2
    tu_zero_full = tus["corrected_zeros"]  # all compounds, zeros (== sites_sumTU)
    ns182 = [c for c in node_set if c in tu_full.index]
    note(f"[prep] primary axis covers {len(ns182)} of 182 node-set compounds "
         f"(all have usable EC10; the 2 absent ones are DEET and Methocarbamol, "
         f"dropped by the corrected axis)")
    tu_mdl = tu_full.loc[ns182]            # sensitivity axis (MDL/2)
    tu0 = tu_zero_full.loc[[c for c in node_set if c in tu_zero_full.index]]
    tu = tu0 if ND_PRIMARY == "zeros" else tu_mdl   # primary axis
    tu_sens = tu_mdl if ND_PRIMARY == "zeros" else tu0

    _, risk_tab = site_risk(tu, unit_sites, sites_meta)
    axis_comparison({
        "primary_182_zeros": tu0,
        "sensitivity_182_mdl2": tu_mdl,
        "thesis_full412_zeros": tus["corrected_zeros"],
        "original_full412_zeros_incl_DEET_Methocarbamol": tus["original_zeros"],
        "full412_mdl2_sensitivity": tu_full,
    }, unit_sites, sites_meta)
    note("\n[1] site-level risk (primary axis: 182 common compounds, corrected "
         f"compound set, non-detects = {'0' if ND_PRIMARY == 'zeros' else 'MDL/2'})")
    note(risk_tab.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    comp_tab, site_ctab, site_csumm = community_risk(
        tu, part, lens, unit_sites, node_set)
    note("\n[2] community composition of basin sumTU "
         "(top-3 communities' cumulative share):")
    for b in [BASIN_SHORT[x] for x in BASIN_ORDER]:
        d = comp_tab[comp_tab["basin"] == b]
        top3 = 100 * d[d["rank"] <= 3]["share_of_sumTU"].sum()
        c1 = d[d["community"] == "C1"]
        c1s = (f"C1: {100 * c1['share_of_sumTU'].values[0]:.0f}% of sumTU, "
               f"{int(c1['n_compounds'].values[0])} compounds, "
               f"{c1['dominant_route_by_compounds'].values[0]}"
               if len(c1) else "C1: -")
        note(f"  {b:7s} top-3 share = {top3:4.1f}%   | {c1s}")
    note("  per-site community breadth (median #communities to reach >50% of site sumTU):")
    note(site_csumm.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    rv_tab, sp_tab, role_tab, degrees = risk_vs_degree(
        tu, part, roles, node_set, unit_sites)
    note("\n[3] Spearman(degree, TU share):")
    note(sp_tab.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    cur_tab, summ_tab = removal_curves(tu, degrees, node_set, unit_sites)
    note("\n[4] removal scenarios (top-10 captured share of basin sumTU):")
    note(summ_tab.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    routes_tab = emission_routes(tu, lens, node_set, unit_sites)
    note("\n[5] emission-route shares of basin sumTU:")
    note(routes_tab.pivot_table(index="basin", columns="route",
                                values="share_of_sumTU")
         .reindex([BASIN_SHORT[b] for b in BASIN_ORDER])
         .to_string(float_format=lambda v: f"{v:.3f}"))

    # MDL/2 sensitivity: files are renamed, then the primary files are written again
    import shutil
    community_risk(tu_sens, part, lens, unit_sites, node_set)
    site_risk(tu_sens, unit_sites, sites_meta)
    for f in ["community_tu_share", "site_community_breadth", "site_community_summary",
              "site_level_risk", "site_level_risk_sites"]:
        shutil.move(RESULTS / f"{f}.csv", RESULTS / f"{f}_sensitivity_mdl2.csv")
    community_risk(tu, part, lens, unit_sites, node_set)
    site_risk(tu, unit_sites, sites_meta)

    note("\n== figures ==")
    fig_risk_by_basin(risk_tab, routes_tab)
    fig_community_tu(comp_tab)
    fig_risk_vs_degree(rv_tab, sp_tab)
    fig_removal(cur_tab, summ_tab)
    fig12_removal_thesis(cur_tab, summ_tab)
    site_df, _ = site_risk(tu, unit_sites, sites_meta)
    fig_site_mixture(site_df)
    note("figures written to figures/")

    with open(RESULTS / "run_log.txt", "w") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
