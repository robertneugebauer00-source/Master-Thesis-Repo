#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ecotox_extensions.py - supplementary mixture-risk analyses (Figures S12-S15).
Uses the risk axis of analysis.py (182 node-set compounds, corrected, non-detects = 0).

  0. quality fields of the TRIDENT file and the high-confidence filter
  1. applicability domain: risk on the high-confidence subset (Figure S15)
  2. parent compounds vs transformation products (Figure S13)
  3. risk by mode of action (Figure S12)
  4. risk by predicted most sensitive taxon (Figure S14)

Run after analysis.py:  python ecotox_extensions.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analysis as A

ROOT = A.ROOT
INP = A.INP
ROUT = A.ROUT
RESULTS = A.RESULTS
FIGURES = A.FIGURES
BASIN_ORDER = A.BASIN_ORDER
BASIN_SHORT = A.BASIN_SHORT
BASIN_COLORS = A.BASIN_COLORS
RQ_SOFT = A.RQ_SOFT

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
# 0. Quality fields and high-confidence filter
# -------------------------
# high-confidence = no structural alert and max cosine similarity >= 0.90
# (about the 25th percentile of the node set); endpoint match is not required
COSINE_THRESHOLD = 0.90


def compound_quality():
    # first mapping row per compound, as in load_ec10
    tr = pd.read_csv(INP / "TRIDENT_prediction_results_EC10_GRO.csv")
    mapping = pd.read_csv(INP / "Danube_TRIDENT_mapping.csv")
    first = mapping.drop_duplicates("cmpdname").set_index("cmpdname")
    rows = {}
    for c in first.index:
        smi = first.loc[c, "SMILES"]
        m = tr[tr["SMILES"] == smi]
        if not len(m):
            continue
        r = m.iloc[0]
        rows[c] = {
            "max_cosine": r["max cosine similarity"],
            "mean_cosine": r["mean cosine similarity"],
            "smiles_alert": bool(pd.notna(r["SMILES Alert"])),
            "chemical_alert": bool(pd.notna(r["Chemical Alert"])),
            "endpoint_match": int(r["endpoint match"]),
            "effect_match": int(r["effect match"]),
        }
    return pd.DataFrame(rows).T


def define_filter(q, node_set):
    note("== [0] TRIDENT quality fields ==")
    n_alert = int((q["smiles_alert"] | q["chemical_alert"]).sum())
    note(f"alerts: SMILES Alert set for {int(q['smiles_alert'].sum())} of "
         f"{len(q)} compounds, Chemical Alert for {int(q['chemical_alert'].sum())}; "
         f"any alert: {n_alert}")
    note(f"max cosine similarity: range {q['max_cosine'].min():.3f} - "
         f"{q['max_cosine'].max():.3f}, median {q['max_cosine'].median():.3f}")
    note(f"mean cosine similarity: range {q['mean_cosine'].min():.3f} - "
         f"{q['mean_cosine'].max():.3f}, median {q['mean_cosine'].median():.3f}")
    note(f"endpoint match = 1: {int(q['endpoint_match'].sum())} of {len(q)}; "
         f"effect match = 1: {int(q['effect_match'].sum())} of {len(q)}")

    qn = q.loc[[c for c in node_set if c in q.index]]
    thr_pct = 100 * (qn["max_cosine"] <= COSINE_THRESHOLD).mean()
    note(f"node set (n = {len(qn)}): max cosine {qn['max_cosine'].min():.3f} - "
         f"{qn['max_cosine'].max():.3f}, 25th percentile {qn['max_cosine'].quantile(0.25):.4f}")
    note(f"FILTER RULE: no SMILES/Chemical alert AND max cosine >= {COSINE_THRESHOLD:g} "
         f"(~25th percentile of the node set; drops the worst {thr_pct:.0f} %)")

    hi = qn[(~qn["smiles_alert"]) & (~qn["chemical_alert"])
            & (qn["max_cosine"] >= COSINE_THRESHOLD)].index.tolist()
    note(f"high-confidence subset: {len(hi)} of {len(qn)} node-set compounds "
         f"({100 * len(hi) / len(qn):.0f} %)")

    # how the filter treats DEET, methocarbamol and caffeine
    for c in ["DEET", "Methocarbamol", "Caffeine"]:
        if c in q.index:
            r = q.loc[c]
            verdict = ("PASSES" if c in hi else "fails")
            note(f"  {c}: {verdict} the filter (max cosine {r['max_cosine']:.3f}, "
                 f"endpoint match {r['endpoint_match']}, effect match {r['effect_match']})")

    tab = qn.copy()
    tab["compound"] = tab.index
    tab["high_confidence"] = tab.index.isin(hi)
    tab = tab.reset_index(drop=True)
    tab.to_csv(RESULTS / "extension_quality_fields.csv", index=False)
    return hi, tab


# -------------------------
# Shared helpers
# -------------------------
def basin_sites(unit_sites, tu):
    out = {}
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        out[BASIN_SHORT[b]] = [s for s in
                               unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
                               if s in tu.columns]
    return out


def topk_capture(tu_b, k=10):
    s = tu_b.sum(axis=1).sort_values(ascending=False)
    tot = s.sum()
    return float(s.iloc[:k].sum() / tot) if tot > 0 else np.nan


# -------------------------
# 1. Applicability domain
# -------------------------
def ad_sensitivity(tu, hi, unit_sites, sites_meta):
    note("\n== [1] applicability-domain sensitivity ==")
    tu_hi = tu.loc[[c for c in hi if c in tu.index]]
    rows = []
    for axis, t in (("full_182", tu), ("high_confidence", tu_hi)):
        _, tab = A.site_risk(t, unit_sites, sites_meta, write=False)
        cap = {}
        for b, sites_b in basin_sites(unit_sites, tu).items():
            cap[b] = topk_capture(t.loc[:, sites_b])
        for _, r in tab.iterrows():
            b = r["basin"]
            rows.append({
                "axis": axis, "basin": b, "n_compounds": int(t.shape[0]),
                "n_sites": r["n_sites"],
                "pct_sites_RQ_gt_1": r["pct_sites_RQ_gt_1"],
                "pct_sites_RQ_gt_0.1": r["pct_sites_RQ_gt_0.1"],
                "median_sumTU": r["median_sumTU"],
                "top10_TU_capture": 100 * cap[b],
            })
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "extension_quality_filter.csv", index=False)

    wide = res.pivot_table(index="basin", columns="axis",
                           values=["pct_sites_RQ_gt_1", "pct_sites_RQ_gt_0.1",
                                   "median_sumTU", "top10_TU_capture"])
    note(wide.to_string(float_format=lambda v: f"{v:.3g}"))
    return res, tu_hi


# -------------------------
# 2. Transformation products
# -------------------------
def tp_contribution(tu, lens, part, unit_sites, node_set):
    note("\n== [2] TP risk contribution ==")
    pt = lens.set_index("compound")["parent_or_TP"].to_dict()
    rows, top10_rows, c5_rows = [], [], []
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        sites_b = [s for s in unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
                   if s in tu.columns]
        tu_b = tu[sites_b]
        tot = tu_b.values.sum()
        comp_sum = tu_b.sum(axis=1)
        cls = pd.Series({c: pt.get(c, "unassigned") for c in tu_b.index})
        g = comp_sum.groupby(cls).sum()
        for k in ["parent", "TP", "unassigned"]:
            rows.append({"basin": BASIN_SHORT[b], "class": k,
                         "sum_TU": float(g.get(k, 0.0)),
                         "share_of_sumTU": float(g.get(k, 0.0) / tot)})
        top10 = comp_sum.sort_values(ascending=False).head(10)
        n_tp10 = int((cls.loc[top10.index] == "TP").sum())
        top10_rows.append({"basin": BASIN_SHORT[b], "n_top10": len(top10),
                           "n_top10_parent": int((cls.loc[top10.index] == "parent").sum()),
                           "n_top10_TP": n_tp10,
                           "share_top10_from_TP": float(
                               comp_sum[cls[cls == "TP"].index].sum() / top10.sum()),
                           "top10_names": "; ".join(top10.index)})
        note(f"  {BASIN_SHORT[b]:7s} parent {100 * g.get('parent', 0) / tot:5.1f} % | "
             f"TP {100 * g.get('TP', 0) / tot:5.1f} % | top-10 TU: {n_tp10} of 10 are TPs")

    # Elbe C5, the TP-rich community
    p = part[(part["unit"] == "Basin_Elbe")].set_index("compound")
    c5 = p[p["community_R"] == 5].index.tolist()
    sites_e = [s for s in unit_sites.loc[unit_sites["unit"] == "Basin_Elbe", "site_id"]
               if s in tu.columns]
    tu_e = tu[sites_e]
    tot_e = tu_e.values.sum()
    for c in c5:
        c5_rows.append({"compound": c, "parent_or_TP": pt.get(c, "unassigned"),
                        "sum_TU": float(tu_e.loc[c].sum()),
                        "share_of_Elbe_sumTU": float(tu_e.loc[c].sum() / tot_e)})
    c5_share = float(tu_e.loc[c5].sum().sum() / tot_e)
    c5_tp_share = float(tu_e.loc[c5].sum().sum() /
                        max(tu_e.loc[[c for c in tu_e.index
                                      if pt.get(c) == "TP"]].values.sum(), 1e-300))
    n_tp = sum(pt.get(c) == "TP" for c in c5)
    note(f"  Elbe C5: {len(c5)} compounds ({n_tp} TPs), {100 * c5_share:.2f} % of Elbe ΣTU, "
         f"holding {100 * c5_tp_share:.1f} % of the Elbe TP ΣTU")
    c5_df = pd.DataFrame(c5_rows)
    c5_df.to_csv(RESULTS / "extension_elbe_c5.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "extension_tp_risk.csv", index=False)
    t10 = pd.DataFrame(top10_rows)
    t10.to_csv(RESULTS / "extension_tp_top10.csv", index=False)
    return res, t10, c5_df


# -------------------------
# 3. Mode of action
# -------------------------
def moa_composition(tu, lens, unit_sites, sites_meta):
    note("\n== [3] MOA composition of mixture risk ==")
    moa = lens.set_index("compound")["mode_of_action"].fillna("unknown").to_dict()
    sumtu_site = tu.sum(axis=0)
    rows, summ_rows = [], []
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        sites_b = [s for s in unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
                   if s in tu.columns]
        for scope, sel in (("all_sites", sites_b),
                           ("RQ_gt_0.1_sites",
                            [s for s in sites_b if sumtu_site.get(s, 0) > RQ_SOFT])):
            tu_b = tu[sel]
            tot = tu_b.values.sum()
            cls = pd.Series({c: moa.get(c, "unknown") for c in tu_b.index})
            g = tu_b.sum(axis=1).groupby(cls).sum().sort_values(ascending=False)
            cum = 0.0
            n90, first = 0, True
            for k, v in g.items():
                cum += v / tot
                n90 += 1
                if cum >= 0.90:
                    break
            dom = g.index[0]
            dom_known = next((k for k in g.index if k != "unknown"), None)
            summ_rows.append({
                "basin": BASIN_SHORT[b], "scope": scope, "n_sites": len(sel),
                "dominant_MOA": dom,
                "dominant_MOA_share": float(g.iloc[0] / tot),
                "dominant_known_MOA": dom_known,
                "dominant_known_MOA_share": float(g[dom_known] / tot) if dom_known else np.nan,
                "n_MOA_classes_to_90pct": n90,
                "n_MOA_classes_present": int((g > 0).sum()),
            })
            if scope == "all_sites":
                for k, v in g.items():
                    rows.append({"basin": BASIN_SHORT[b], "moa": k,
                                 "sum_TU": float(v), "share_of_sumTU": float(v / tot)})
            note(f"  {BASIN_SHORT[b]:7s} {scope:16s} dominant {dom} "
                 f"({100 * g.iloc[0] / tot:4.1f} %), known-dominant {dom_known} "
                 f"({100 * (g[dom_known] / tot if dom_known else 0):4.1f} %), "
                 f"{n90} classes to 90 %")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "extension_moa.csv", index=False)
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(RESULTS / "extension_moa_summary.csv", index=False)
    return res, summ


# -------------------------
# 4. Most sensitive taxon
# -------------------------
def taxon_crosscheck(tu, lens, unit_sites, node_set):
    note("\n== [4] sensitive-taxon cross-check ==")
    tax = lens.set_index("compound")["sensitive_taxon"].fillna("unassigned").to_dict()
    all182 = pd.Series({c: tax.get(c, "unassigned") for c in node_set}).value_counts()
    note("all 182 compounds by predicted sensitive taxon:")
    note(all182.to_string())
    assert all182.sum() == 182

    rows = []
    for b in BASIN_ORDER:
        unit = "Basin_" + "".join(ch if ch.isalnum() else "_" for ch in b).strip("_")
        sites_b = [s for s in unit_sites.loc[unit_sites["unit"] == unit, "site_id"]
                   if s in tu.columns]
        tu_b = tu[sites_b]
        tot = tu_b.values.sum()
        comp_sum = tu_b.sum(axis=1)
        cls = pd.Series({c: tax.get(c, "unassigned") for c in tu_b.index})
        top50 = comp_sum.sort_values(ascending=False).head(50)
        for scope, sel, cl in (("all_182", comp_sum.index, cls),
                               ("top50_TU", top50.index, cls.loc[top50.index])):
            vc = cl.value_counts()
            for k, n in vc.items():
                share_tu = float(comp_sum[cl[cl == k].index].sum() / tot)
                rows.append({"basin": BASIN_SHORT[b], "scope": scope,
                             "taxon": k, "n_compounds": int(n),
                             "share_of_compounds": float(n / len(cl)),
                             "share_of_sumTU": share_tu})
        alg = cls[cls == "algae and plants"].index
        n50_alg = int((cls.loc[top50.index] == "algae and plants").sum())
        non_alg = [c for c in tu_b.index if tax.get(c) != "algae and plants"]
        note(f"  {BASIN_SHORT[b]:7s} top-50: {n50_alg} of 50 algal; ΣTU on non-algal "
             f"compounds {100 * comp_sum[non_alg].sum() / tot:.1f} % "
             f"(unassigned {100 * comp_sum[cls[cls == 'unassigned'].index].sum() / tot:.1f} %)")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "extension_taxon.csv", index=False)
    return res


# -------------------------
# Figures
# -------------------------
def fig_quality_filter(res):
    basins = [BASIN_SHORT[b] for b in BASIN_ORDER]
    full = res[res["axis"] == "full_182"].set_index("basin").reindex(basins)
    hi = res[res["axis"] == "high_confidence"].set_index("basin").reindex(basins)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8))
    metrics = [("pct_sites_RQ_gt_0.1", f"sites RQ$^{{mix}}$ > {RQ_SOFT:g} (%)"),
               ("pct_sites_RQ_gt_1", "sites RQ$^{mix}$ > 1 (%)"),
               ("top10_TU_capture", "top-10 TU capture (%)")]
    x = np.arange(len(basins))
    for ax, (m, ylab) in zip(axes, metrics):
        b1 = ax.bar(x - 0.2, full[m], 0.38, color=[BASIN_COLORS[b] for b in basins],
                    alpha=0.55, label="full 182")
        b2 = ax.bar(x + 0.2, hi[m], 0.38, color=[BASIN_COLORS[b] for b in basins],
                    label="high-confidence")
        for bars in (b1, b2):
            for r in bars:
                ax.annotate(f"{r.get_height():.0f}",
                            (r.get_x() + r.get_width() / 2, r.get_height()),
                            ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, basins, rotation=20)
        ax.set_ylabel(ylab)
        lo = min(full[m].min(), hi[m].min())
        hi_ = max(full[m].max(), hi[m].max())
        ax.set_ylim(0, hi_ * 1.25 + (2 if hi_ < 60 else 0))
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[0].text(-0.14, 1.04, "a", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(-0.14, 1.04, "b", transform=axes[1].transAxes, fontweight="bold")
    axes[2].text(-0.14, 1.04, "c", transform=axes[2].transAxes, fontweight="bold")
    fig.savefig(FIGURES / "extension_quality_filter.png")
    plt.close(fig)


def fig_tp_risk(res, t10):
    basins = [BASIN_SHORT[b] for b in BASIN_ORDER]
    piv = res.pivot_table(index="basin", columns="class", values="share_of_sumTU",
                          fill_value=0).reindex(basins)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    bottoms = np.zeros(len(piv))
    for k, col in (("parent", "#2166ac"), ("TP", "#d6604d"), ("unassigned", "#bdbdbd")):
        if k not in piv.columns:
            continue
        v = 100 * piv[k].values
        ax1.bar(piv.index, v, 0.62, bottom=bottoms, color=col, label=k,
                edgecolor="white", linewidth=0.4)
        for i, (vv, bot) in enumerate(zip(v, bottoms)):
            if vv > 5:
                ax1.text(i, bot + vv / 2, f"{vv:.0f}", ha="center", va="center",
                         fontsize=7.5, color="white" if k == "parent" else "black")
        bottoms += v
    ax1.set_ylabel("share of basin $\\Sigma$TU (%)")
    ax1.set_ylim(0, 100)
    ax1.legend(frameon=False, fontsize=8, loc="lower center",
               bbox_to_anchor=(0.5, -0.46), ncol=3)
    ax1.set_xlabel("basin")
    ax1.set_xticks(range(len(piv.index)), piv.index, rotation=20)
    ax1.text(-0.16, 1.02, "a", transform=ax1.transAxes, fontweight="bold")

    x = np.arange(len(basins))
    ax2.bar(x, t10.set_index("basin").reindex(basins)["n_top10_parent"], 0.55,
            color="#2166ac", label="parent")
    ax2.bar(x, t10.set_index("basin").reindex(basins)["n_top10_TP"], 0.55,
            bottom=t10.set_index("basin").reindex(basins)["n_top10_parent"],
            color="#d6604d", label="TP")
    for i, (bp, tp) in enumerate(zip(t10.set_index("basin").reindex(basins)["n_top10_parent"],
                                     t10.set_index("basin").reindex(basins)["n_top10_TP"])):
        ax2.text(i, bp + tp + 0.2, f"{int(tp)}/10 TP", ha="center", fontsize=7.5)
    ax2.set_xticks(x, basins, rotation=20)
    ax2.set_ylabel("compounds in top-10 TU")
    ax2.set_ylim(0, 11.5)
    ax2.legend(frameon=False, fontsize=8, loc="lower center",
               bbox_to_anchor=(0.5, -0.46), ncol=2)
    ax2.set_xlabel("basin")
    ax2.text(-0.16, 1.02, "b", transform=ax2.transAxes, fontweight="bold")
    fig.savefig(FIGURES / "extension_tp_risk.png")
    plt.close(fig)


def fig_moa(res):
    basins = [BASIN_SHORT[b] for b in BASIN_ORDER]
    keep_n = 5
    moa_rank = (res.groupby("moa")["share_of_sumTU"].sum().sort_values(ascending=False))
    keep = moa_rank.index[:keep_n].tolist()
    if "unknown" not in keep and "unknown" in moa_rank.index:
        keep = keep[:keep_n - 1] + ["unknown"]
    res = res.copy()
    res["moa_plot"] = np.where(res["moa"].isin(keep), res["moa"], "other (12 classes)")
    pivot = res.pivot_table(index="basin", columns="moa_plot", values="share_of_sumTU",
                            fill_value=0, aggfunc="sum").reindex(basins)
    cols = [c for c in moa_rank.index if c in pivot.columns and c != "unknown"]
    cols += ["unknown"] if "unknown" in pivot.columns else []
    cols += [c for c in pivot.columns if c not in cols]
    palette = plt.cm.tab10(np.linspace(0, 1, 10))
    colors = {c: palette[i] for i, c in enumerate(cols) if c != "unknown"}
    colors["unknown"] = "#d9d9d9"
    colors.setdefault("other (12 classes)", "#f0f0f0")
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    bottoms = np.zeros(len(pivot))
    for c in cols:
        v = 100 * pivot[c].values
        ax.bar(pivot.index, v, 0.62, bottom=bottoms, color=colors[c],
               label=c.replace(" ", "\u2009"), edgecolor="white", linewidth=0.4)
        for i, (vv, bot) in enumerate(zip(v, bottoms)):
            if vv > 5:
                ax.text(i, bot + vv / 2, f"{vv:.0f}", ha="center", va="center",
                        fontsize=7, color="white" if c == cols[0] else "black")
        bottoms += v
    ax.set_ylabel("share of basin $\\Sigma$TU (%)")
    ax.set_ylim(0, 100)
    ax.set_xlabel("basin")
    ax.set_xticks(range(len(pivot.index)), pivot.index, rotation=15)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(FIGURES / "extension_moa.png")
    plt.close(fig)


def fig_taxon(res):
    # Figure S14: share of basin ΣTU by predicted most sensitive taxon
    basins = [BASIN_SHORT[b] for b in BASIN_ORDER]
    d = res[res["scope"] == "all_182"]
    order = ["algae and plants", "crustacean", "fish", "other taxa", "unassigned"]
    colors = {"algae and plants": "#4dac26", "crustacean": "#2166ac", "fish": "#762a83",
              "other taxa": "#e08214", "unassigned": "#d9d9d9"}
    dark = {"algae and plants", "crustacean", "fish"}      # white value labels on these
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    y = np.arange(len(basins))[::-1]
    for yi, b in zip(y, basins):
        db = d[d["basin"] == b].set_index("taxon")
        left = 0.0
        for t in order:
            if t not in db.index:
                continue
            v = 100 * db.loc[t, "share_of_sumTU"]
            ax.barh(yi, v, 0.62, left=left, color=colors[t], edgecolor="white",
                    linewidth=0.4)
            if v >= 8:
                ax.text(left + v / 2, yi, f"{v:.0f}", ha="center", va="center",
                        fontsize=7.5, color="white" if t in dark else "black")
            left += v
    ax.set_yticks(y, basins)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of basin ΣTU by predicted most-sensitive taxon (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[t]) for t in order]
    ax.legend(handles, order, frameon=False, fontsize=7.5, ncol=5,
              loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.savefig(FIGURES / "extension_taxon.png")
    plt.close(fig)


# -------------------------
# Main
# -------------------------
def main():
    note("== ecotoxicology extensions of the mixture-risk analysis ==")
    conc = A.load_concentrations()
    mdl_half, _ = A.load_mdl_half(conc.index)
    ec10 = A.load_ec10()
    tus, _ = A.build_tu_matrices(conc, mdl_half, ec10)
    (units, unit_sites, sites_meta, table1, part, floor_tab,
     roles, lens, ref_tu) = A.load_aux()
    node_set = sorted(floor_tab.loc[floor_tab["in_node_set"] == True, "compound"])

    tu_full = tus["corrected_zeros" if A.ND_PRIMARY == "zeros" else "corrected_mdl2"]
    tu = tu_full.loc[[c for c in node_set if c in tu_full.index]]

    # check that kr_moa_broad and mode_of_action agree
    cp = pd.read_csv(INP / "compound_pathways.csv").set_index("compound")
    lt = lens.set_index("compound")
    same = (lt["mode_of_action"].fillna("unknown")
            == cp["kr_moa_broad"].reindex(lt.index).fillna("unknown")).mean()
    note(f"[prep] kr_moa_broad identical to mode_of_action for {100 * same:.0f} % "
         f"of the node set -> lens mode_of_action used")

    q = compound_quality()
    hi, q_tab = define_filter(q, node_set)

    res1, tu_hi = ad_sensitivity(tu, hi, unit_sites, sites_meta)
    res2, t10, c5 = tp_contribution(tu, lens, part, unit_sites, node_set)
    res3, summ3 = moa_composition(tu, lens, unit_sites, sites_meta)
    res4 = taxon_crosscheck(tu, lens, unit_sites, node_set)

    note("\n== figures ==")
    fig_quality_filter(res1)
    fig_tp_risk(res2, t10)
    fig_moa(res3)
    fig_taxon(res4)
    note("figures written to figures/")

    with open(RESULTS / "extension_run_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
