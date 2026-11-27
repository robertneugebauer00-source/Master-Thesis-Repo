#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""multiendpoint.py - additional check, not reported in the thesis: mixture risk with TRIDENT2
EC10s for algae (growth), Daphnia magna and Pimephales promelas (reproduction).

  1. most sensitive endpoint per compound (minimum EC10): site risk and per-taxon risk
  2. rank stability of the TU contributions against the algae-only axis
  3. most sensitive species from TRIDENT2 vs the sensitive_taxon lens

DEET and methocarbamol are excluded as on the main axis; the caffeine override is not
applied (the TRIDENT2 predictions for caffeine are plausible).

Run after analysis.py:  python multiendpoint.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import analysis as A       

ROOT = A.ROOT
INP = A.INP
RESULTS = A.RESULTS
FIGURES = A.FIGURES
BASIN_ORDER = A.BASIN_ORDER
BASIN_SHORT = A.BASIN_SHORT
BASIN_COLORS = A.BASIN_COLORS
RQ_SOFT = A.RQ_SOFT
TUC_DROP = A.TUC_DROP

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "figure.dpi": 110, "savefig.dpi": 400, "savefig.bbox": "tight",
})

TAXA = [("algae", "TRIDENT2_aquatic_1.csv", "R. subcapitata (GRO)"),
        ("daphnia", "TRIDENT2_aquatic_2.csv", "D. magna (REP)"),
        ("fish", "TRIDENT2_aquatic_3.csv", "P. promelas (REP)")]
TAXON_COLORS = {"algae": "#4dac26", "daphnia": "#2166ac", "fish": "#762a83"}
LENS_TO_SPECIES = {"algae and plants": "algae", "crustacean": "daphnia",
                   "fish": "fish"}

log = []


def note(msg):
    log.append(msg)
    print(msg)


# -------------------------
# Load TRIDENT2 predictions
# -------------------------
def load_trident2():
    # EC10 per species in ng/L; drops the repeated header row
    mapping = pd.read_csv(INP / "Danube_TRIDENT_mapping.csv")
    smi2name = {}
    for smi, nm in zip(mapping["SMILES"], mapping["cmpdname"]):
        smi2name.setdefault(smi, nm)

    ec10 = {}
    for key, fname, _ in TAXA:
        df = pd.read_csv(INP / fname)
        df = df[(df["SMILES"] != "smiles") & (df["SMILES valid"] == True)]
        d = {}
        for smi, val in zip(df["SMILES"], df["EC10 (mg/l)"]):
            nm = smi2name.get(smi)
            if nm is not None and np.isfinite(val):
                d[nm] = val * 1e6                       # mg/L -> ng/L
        ec10[key] = d
        note(f"[prep] {fname}: {len(d)} compounds with usable EC10 "
             f"(range {min(d.values()):.3g} - {max(d.values()):.3g} ng/L)")
    return ec10


def tu_axis(conc, mdl_half, ec10_axis, compounds):
    sub = conc.loc[compounds]
    if A.ND_PRIMARY == "zeros":                 # non-detects = 0
        c = sub
    else:
        c = sub.mask(sub.values == 0,
                     np.broadcast_to(mdl_half.loc[sub.index].values[:, None],
                                     sub.shape))
    return c.div(pd.Series(ec10_axis)[sub.index], axis=0).fillna(0.0)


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
# 1. Most sensitive endpoint and per-taxon risk
# -------------------------
def risk_by_taxon(tu_primary, tu_taxa, tu_min, unit_sites, sites_meta):
    note("\n== [1] risk by taxon and most-sensitive-endpoint axis ==")
    axes = {"primary_algae_TRIDENT1": tu_primary,
            "multiendpoint_min": tu_min}
    for k, _, label in TAXA:
        axes[f"TRIDENT2_{k}"] = tu_taxa[k]
    rows = []
    ref = None
    for axis, t in axes.items():
        _, tab = A.site_risk(t, unit_sites, sites_meta, write=False)
        if axis == "primary_algae_TRIDENT1":
            ref = tab.set_index("basin")
        for _, r in tab.iterrows():
            rows.append({"axis": axis, "basin": r["basin"], "n_sites": r["n_sites"],
                         "pct_sites_RQ_gt_1": r["pct_sites_RQ_gt_1"],
                         "pct_sites_RQ_gt_0.1": r["pct_sites_RQ_gt_0.1"],
                         "median_sumTU": r["median_sumTU"]})
    res = pd.DataFrame(rows)
    min_tab = res[res["axis"] == "multiendpoint_min"].set_index("basin")
    prim_tab = res[res["axis"] == "primary_algae_TRIDENT1"].set_index("basin")
    res["delta_pct_RQ_gt_1_vs_primary"] = res.set_index("basin").index.map(
        lambda b: np.nan)  # placeholder, filled below per axis
    res = res.drop(columns="delta_pct_RQ_gt_1_vs_primary")
    deltas = pd.DataFrame({
        "basin": prim_tab.index,
        "delta_RQ_gt_1_pp": (min_tab["pct_sites_RQ_gt_1"]
                             - prim_tab["pct_sites_RQ_gt_1"]).values,
        "delta_RQ_gt_0.1_pp": (min_tab["pct_sites_RQ_gt_0.1"]
                               - prim_tab["pct_sites_RQ_gt_0.1"]).values,
        "ratio_median_sumTU": (min_tab["median_sumTU"]
                               / prim_tab["median_sumTU"]).values})
    res.to_csv(RESULTS / "multiendpoint_risk_by_taxon.csv", index=False)
    deltas.to_csv(RESULTS / "multiendpoint_risk_by_taxon_deltas.csv", index=False)

    piv = res.pivot_table(index="basin", columns="axis",
                          values="pct_sites_RQ_gt_1").reindex(
        [BASIN_SHORT[b] for b in BASIN_ORDER])
    note(piv.to_string(float_format=lambda v: f"{v:.3g}"))
    note("multi-endpoint min vs primary (delta RQ>1 pp / median ratio):")
    note(deltas.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for k, _, label in TAXA:
        d = res[res["axis"] == f"TRIDENT2_{k}"].set_index("basin")
        top = piv[f"TRIDENT2_{k}"]
        note(f"  {label:22s} highest RQ>1 share: {top.idxmax()} "
             f"({top.max():.1f} %), lowest: {top.idxmin()} ({top.min():.1f} %)")
    return res, deltas


# -------------------------
# 2. Rank stability
# -------------------------
def rank_stability(tu_primary, tu_min, tu_taxa, unit_sites):
    note("\n== [2] rank stability (primary vs multi-endpoint min) ==")
    rows = []
    for b, sites_b in basin_sites(unit_sites, tu_primary).items():
        a = tu_primary[sites_b].sum(axis=1)
        m = tu_min[sites_b].sum(axis=1)
        a2 = tu_taxa["algae"][sites_b].sum(axis=1)
        rho, p = stats.spearmanr(a, m)
        rho2, _ = stats.spearmanr(a2, m)   # pure taxon-min effect (same model)
        t10_a = set(a.sort_values(ascending=False).head(10).index)
        t10_m = set(m.sort_values(ascending=False).head(10).index)
        t10_a2 = set(a2.sort_values(ascending=False).head(10).index)
        s_a = tu_primary[sites_b].sum(axis=0)
        s_m = tu_min[sites_b].sum(axis=0)
        changed = int(((s_a > 1) != (s_m > 1)).sum())
        rows.append({"basin": b, "spearman_rho": rho, "p_value": p,
                     "rho_T2algae_vs_min": rho2,
                     "n_top10_shared": len(t10_a & t10_m),
                     "n_top10_shared_T2algae_min": len(t10_a2 & t10_m),
                     "n_sites_RQ1_class_changed": changed,
                     "top10_capture_multiendpoint": 100 * topk_capture(tu_min[sites_b]),
                     "top10_capture_primary": 100 * topk_capture(tu_primary[sites_b])})
        note(f"  {b:7s} rho = {rho:.3f} (p {p:.1e}), top-10 shared "
             f"{len(t10_a & t10_m)}/10, RQ>1 class changed at {changed} sites, "
             f"top-10 capture {100 * topk_capture(tu_min[sites_b]):.0f} %; "
             f"within-TRIDENT2 (algae vs min) rho = {rho2:.3f}, "
             f"top-10 shared {len(t10_a2 & t10_m)}/10")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "multiendpoint_rank_stability.csv", index=False)
    return res


# -------------------------
# 3. Lens validation
# -------------------------
def lens_validation(ec10_t2, lens, compounds180):
    note("\n== [3] lens validation: predicted vs curated sensitive taxon ==")
    df = pd.DataFrame({k: pd.Series(v) for k, v in ec10_t2.items()})
    df = df.reindex(compounds180)
    argmin = df.idxmin(axis=1)
    tax = lens.set_index("compound")["sensitive_taxon"]
    tab = pd.DataFrame({"predicted_most_sensitive": argmin,
                        "lens_sensitive_taxon": tax.reindex(argmin.index)})
    tab["lens_mapped"] = tab["lens_sensitive_taxon"].map(LENS_TO_SPECIES)
    tab["agree"] = tab["predicted_most_sensitive"] == tab["lens_mapped"]

    ct = pd.crosstab(tab["predicted_most_sensitive"], tab["lens_sensitive_taxon"],
                     dropna=False)
    ct.to_csv(RESULTS / "multiendpoint_lens_crosstab.csv")
    ann = tab.dropna(subset=["lens_mapped"])
    # Cohen's kappa on the annotated subset (3 matching classes)
    both = ann[["predicted_most_sensitive", "lens_mapped"]]
    po = float((both["predicted_most_sensitive"] == both["lens_mapped"]).mean())
    pe = float(sum([(both["predicted_most_sensitive"] == k).mean()
                    * (both["lens_mapped"] == k).mean()
                    for k in ("algae", "daphnia", "fish")]))
    kappa = (po - pe) / (1 - pe)
    res = pd.DataFrame([{
        "n_compounds": len(tab),
        "n_lens_annotated": len(ann),
        "agreement_all": float(tab["agree"].mean()),
        "agreement_annotated": po,
        "chance_agreement_annotated": pe,
        "cohens_kappa": kappa,
        "n_algal_both": int((tab["predicted_most_sensitive"] == "algae").sum()),
    }])
    res.to_csv(RESULTS / "multiendpoint_lens_validation.csv", index=False)
    note(f"agreement (all 180): {100 * tab['agree'].mean():.1f} %; "
         f"among lens-annotated ({len(ann)}): {100 * po:.1f} % "
         f"(chance {100 * pe:.1f} %, Cohen's kappa {kappa:.2f})")
    note("predicted most-sensitive species counts: "
         + ", ".join(f"{k} {int((argmin == k).sum())}" for k, _, _ in TAXA))
    note("crosstab (predicted rows x lens columns):")
    note(ct.to_string())
    return tab


# -------------------------
# Figures
# -------------------------
def fig_risk_by_taxon(res):
    basins = [BASIN_SHORT[b] for b in BASIN_ORDER]
    series = [("TRIDENT2_algae", "R. subcapitata (GRO)", "#4dac26"),
              ("TRIDENT2_daphnia", "D. magna (REP)", "#2166ac"),
              ("TRIDENT2_fish", "P. promelas (REP)", "#762a83"),
              ("multiendpoint_min", "most-sensitive min", "#d6604d")]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    x = np.arange(len(basins))
    w = 0.2
    for i, (axis, label, col) in enumerate(series):
        v = res[res["axis"] == axis].set_index("basin").reindex(basins)[
            "pct_sites_RQ_gt_1"].values
        bars = ax.bar(x + (i - 1.5) * w, v, w, color=col, label=label)
        for r in bars:
            ax.annotate(f"{r.get_height():.0f}",
                        (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="#636363", lw=0.8)
    ax.set_xticks(x, basins)
    ax.set_ylabel("sites RQ$^{mix}$ > 1 (%)")
    ax.set_ylim(0, 11.5)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.14))
    fig.savefig(FIGURES / "multiendpoint_risk_by_taxon.png")
    plt.close(fig)


def fig_rank_shift(tu_primary, tu_min, argmin, unit_sites):
    fig, axes = plt.subplots(1, 5, figsize=(9.6, 2.7), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.12, bottom=0.32)
    for ax, (b, sites_b) in zip(axes, basin_sites(unit_sites, tu_primary).items()):
        a = tu_primary[sites_b].sum(axis=1)
        m = tu_min[sites_b].sum(axis=1)
        for sp, col in TAXON_COLORS.items():
            sel = argmin[a.index] == sp
            ax.scatter(a[sel] + 1e-9, m[sel] + 1e-9, s=10, color=col,
                       alpha=0.8, linewidths=0, label=sp)
        lo, hi = 1e-8, max(a.max(), m.max()) * 3
        ax.plot([lo, hi], [lo, hi], color="#636363", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(b, fontsize=9)
        ax.set_xlabel("algal TU (primary)")
    axes[0].set_ylabel("multi-endpoint TU (min)")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, [l.replace("algae", "alga sets min").replace(
        "daphnia", "daphnia sets min").replace("fish", "fish sets min")
        for l in labels_], frameon=False, fontsize=7.5, ncol=3,
        loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIGURES / "multiendpoint_rank_shift.png")
    plt.close(fig)


# -------------------------
# Main
# -------------------------
def main():
    note("== multi-endpoint mixture-risk analysis ==")
    conc = A.load_concentrations()
    mdl_half, _ = A.load_mdl_half(conc.index)
    ec10_t1 = A.load_ec10()
    (units, unit_sites, sites_meta, table1, part, floor_tab,
     roles, lens, ref_tu) = A.load_aux()
    node_set = sorted(floor_tab.loc[floor_tab["in_node_set"] == True, "compound"])

    # primary axis as in analysis.py
    tu_full = A.build_tu_matrices(conc, mdl_half, ec10_t1)[0]["corrected_zeros" if A.ND_PRIMARY == "zeros" else "corrected_mdl2"]
    tu_primary = tu_full.loc[[c for c in node_set if c in tu_full.index]]
    note(f"[prep] primary axis: {tu_primary.shape[0]} compounds "
         f"(DEET, methocarbamol dropped by the corrected axis)")

    # TRIDENT2 axes: DEET and methocarbamol out, no caffeine override
    ec10_t2 = load_trident2()
    compounds180 = list(tu_primary.index)
    missing = {k: [c for c in compounds180 if c not in v]
               for k, v in ec10_t2.items()}
    for k, miss in missing.items():
        assert not miss, f"{k}: no TRIDENT2 EC10 for {miss}"
    note("[prep] corrected-axis consistency: DEET/methocarbamol excluded from "
         "every axis (plausibility correction); Caffeine override not applied "
         "to TRIDENT2 (plausible values)")

    tu_taxa = {}
    for k, _, _ in TAXA:
        tu_taxa[k] = tu_axis(conc, mdl_half, ec10_t2[k], compounds180)
        tu_taxa[k] = tu_taxa[k].reindex(index=tu_primary.index,
                                        columns=tu_primary.columns, fill_value=0.0)
    ec10_min = {c: min(ec10_t2[k][c] for k, _, _ in TAXA) for c in compounds180}
    tu_min = tu_axis(conc, mdl_half, ec10_min, compounds180)
    tu_min = tu_min.reindex(index=tu_primary.index, columns=tu_primary.columns,
                            fill_value=0.0)

    # TRIDENT1 vs TRIDENT2 algal EC10
    e1 = pd.Series(ec10_t1).reindex(compounds180)
    e2a = pd.Series(ec10_t2["algae"]).reindex(compounds180)
    e1 = e1[e1.index != "Caffeine"]            # overridden on the primary axis
    rho_aa = stats.spearmanr(e1[e1.index], e2a[e1.index])[0]
    note(f"[prep] algal EC10 TRIDENT1 vs TRIDENT2 (n = {len(e1)}): "
         f"Spearman rho = {rho_aa:.3f}")

    res1, deltas = risk_by_taxon(tu_primary, tu_taxa, tu_min, unit_sites, sites_meta)
    res2 = rank_stability(tu_primary, tu_min, tu_taxa, unit_sites)
    argmin = pd.Series({c: min(TAXA, key=lambda t: ec10_t2[t[0]][c])[0]
                        for c in compounds180})
    tab3 = lens_validation(ec10_t2, lens, compounds180)

    note("\n== figures ==")
    fig_risk_by_taxon(res1)
    fig_rank_shift(tu_primary, tu_min, argmin, unit_sites)
    note("figures written to figures/")

    with open(RESULTS / "multiendpoint_run_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
