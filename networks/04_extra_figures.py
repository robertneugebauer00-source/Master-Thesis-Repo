"""04_extra_figures.py - figures not drawn by 03_figures.py (uses its helpers and style).

  lenses      Figures S9-S11   all lenses on the Elbe, Rhine and Danube networks
  ceiling     Figure S8        observed vs attainable ARI
  covariates  Figure S4        covariate-adjusted vs reference partitions
  workflow    -                workflow sketch (not used, Figure 2 is from Canva)

Usage:  python 04_extra_figures.py [--only lenses,ceiling,workflow,covariates]
"""
import argparse, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_argv = sys.argv
sys.argv = [str(ROOT / "03_figures.py"), "--only", ""]
H = runpy.run_path(str(ROOT / "03_figures.py"))          # helpers, style, data - draws nothing
sys.argv = _argv
globals().update({k: v for k, v in H.items() if not k.startswith("__")})

from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="lenses,ceiling,workflow,covariates")
ONLY_X = [s.strip() for s in ap.parse_args().only.split(",") if s.strip()]

CAT10 = ["#2B6FD6", "#EA6A3A", "#1AA67A", "#8E5CC9", "#E1A800", "#D6589B", "#1FA5C2", "#8C6D46", "#7A8F2A", "#C93A3A"]
LENS_ORDER = ["emission_route", "source", "source_with_crop", "source_x_parent_TP", "pathway", "use_group",
              "use_detail", "crop", "parent_family", "parent_family_pubchem", "parent_or_TP", "structure_cluster",
              "classyfire_class", "classyfire_superclass", "mode_of_action", "potency_PNEC", "sensitive_taxon",
              "hydrophobicity_logKow", "mobility_Koc", "persistence", "charge_at_pH7.5", "detection_frequency",
              "dominant_gradient", "wastewater_response", "source_x_wastewater", "hotspot_region"]
GROUP_SHORT = {"Source and use": "Source and use", "Parent–TP relation": "Parent–TP",
               "Chemical structure": "Structure", "Ecotoxicology": "Ecotoxicology",
               "Physicochemical fate": "Fate", "Site-derived (same data as network)": "Site-derived"}
LENS_GROUP = {l: GROUP_SHORT[g] for g, ls in LENS_GROUPS for l in ls}


# -------------------------
# All lenses per basin
# -------------------------
def fig_all_lenses(u):
    G = network(u); part = partition(u); G = G.subgraph(list(part)).copy()
    comms, rad, P, CG, xy = disc_layout(G, part)
    LT = pd.read_csv(PO / "lens_tests.csv"); LT = LT[(LT.unit == u) & (LT.partition == "reference")].set_index("lens")
    SL = pd.read_csv(PO / "site_lenses.csv"); SL = SL[SL.unit == u].set_index("compound")
    nodes = list(G)
    segs = [(xy[a], xy[b]) for a, b in G.edges if part[a] == part[b]]
    pts = np.array([P[c] + np.array(s) * rad[c] for c in P for s in ([1, 0], [-1, 0], [0, 1], [0, -1])])
    lo, hi = pts.min(0) - 0.3, pts.max(0) + 0.3; span = max(hi - lo); mid = (hi + lo) / 2

    ncol, nrow = 5, 6
    fig = plt.figure(figsize=(7.2, 9.6))
    W, Hh = 1.0 / ncol, 0.955 / nrow

    def base(ax):
        for c in comms:
            ax.add_patch(Circle(P[c], rad[c], facecolor=DISC_FACE, edgecolor=DISC_EDGE, lw=0.6, zorder=1))
        ax.add_collection(LineCollection(segs, colors="#B9B5AE", linewidths=0.2, alpha=0.5, zorder=2))
        ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2); ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
        ax.set_aspect("equal"); ax.axis("off")

    def paint(ax, labels):
        lab = pd.Series({v: labels.get(v) for v in nodes})
        have = lab.dropna(); have = have[have.astype(str).str.strip() != ""]
        order = have.value_counts().index.tolist()
        cmap = {k: CAT10[i] for i, k in enumerate(order[:10])}
        miss = [v for v in nodes if v not in have.index]
        if miss:
            ax.scatter([xy[v][0] for v in miss], [xy[v][1] for v in miss], s=4, c="#E4E2DE", lw=0, zorder=3)
        rest = [v for v in have.index if have[v] not in cmap]
        if rest:
            ax.scatter([xy[v][0] for v in rest], [xy[v][1] for v in rest], s=6, c="#A9A6A0", lw=0, zorder=4)
        for k, col in cmap.items():
            vs = [v for v in have.index if have[v] == k]
            ax.scatter([xy[v][0] for v in vs], [xy[v][1] for v in vs], s=7, c=col, edgecolors="white",
                       linewidths=0.2, zorder=5)
        return len(order)

    def header(ax, top, name, line2, col2):
        ax.text(0.0, 1.22, top, transform=ax.transAxes, fontsize=5.3, color="#7a7a7a", va="bottom")
        ax.text(0.0, 1.10, name, transform=ax.transAxes, fontsize=6.6, fontweight="bold", va="bottom")
        ax.text(0.0, 0.99, line2, transform=ax.transAxes, fontsize=6.0, color=col2, va="bottom",
                fontweight="bold" if col2 == BLUE else "normal")

    panels = ["__ref__"] + LENS_ORDER
    for i, key in enumerate(panels):
        r, c = divmod(i, ncol)
        ax = fig.add_axes([c * W + 0.012, 0.955 - (r + 1) * Hh + 0.008, W - 0.024, Hh * 0.74])
        base(ax)
        if key == "__ref__":
            k = paint(ax, part)
            header(ax, "Reference", "Leiden communities", f"{len(comms)} communities, {len(nodes)} cpds", "#4d4d4d")
            continue
        labels = (SL[key].to_dict() if key in SL.columns else LENS[key].to_dict())
        k = paint(ax, labels)
        top = f"{LENS_GROUP[key]} · " + (f"top 10 of {k} classes" if k > 10 else f"{k} classes")
        name = LENS_LAB[key].replace("Source × wastewater response", "Source × wastewater resp.")
        if key in LT.index and np.isfinite(LT.loc[key, "ARI"]):
            t = LT.loc[key]
            if bool(t.above):
                header(ax, top, name, f"ARI {round(t.ARI, 2) + 0:.2f} · above chance", BLUE)
            else:
                header(ax, top, name, f"ARI {round(t.ARI, 2) + 0:.2f} · n.s. (≤ {t.q95:.2f})", "#7a7a7a")
        else:
            header(ax, top, name, "not computable", "#7a7a7a")

    # legend + note in the remaining cells
    i = len(panels); r, c = divmod(i, ncol)
    lg = fig.add_axes([c * W + 0.012, 0.955 - (r + 1) * Hh + 0.008, W * 1.0, Hh * 0.8]); lg.axis("off")
    for j, (col, txt) in enumerate([(CAT10[0], "one class of the lens"), (CAT10[1], "(colours differ per panel)"),
                                    ("#A9A6A0", "further classes beyond 10"), ("#E4E2DE", "no label for this lens")]):
        lg.scatter(0.04, 0.85 - j * 0.14, s=14, c=col, lw=0, transform=lg.transAxes)
        lg.text(0.12, 0.85 - j * 0.14, txt, fontsize=6.0, va="center", transform=lg.transAxes)
    nt = fig.add_axes([(c + 1) * W + 0.012, 0.955 - (r + 1) * Hh + 0.008, W * 1.0, Hh * 0.8]); nt.axis("off")
    nt.text(0.0, 0.92, "Positions are identical in every panel;\ndiscs = Leiden reference communities.\n"
                       "The more a lens' colours sort into\nseparate discs, the higher the ARI.\n"
                       "Chance = 95th percentile of\n200 label shuffles.",
            fontsize=5.8, color="#4d4d4d", va="top", linespacing=1.35, transform=nt.transAxes)
    # no title, the basin is named in the caption
    save(fig, f"all_lenses_{RIVER[u]}.png")


# -------------------------
# ARI ceiling
# -------------------------
def fig_ceiling():
    Cg = pd.read_csv(PO / "fate_granularity_ceiling.csv")
    lenses = ["emission_route", "source", "use_group", "pathway",
              "hydrophobicity_logKow", "mobility_Koc", "persistence", "charge_at_pH7.5"]
    lab = {"emission_route": "Emission route", "source": "Emission source", "use_group": "Use group",
           "pathway": "Pathway class", "hydrophobicity_logKow": "log K$_{ow}$ class",
           "mobility_Koc": "log K$_{oc}$ class", "persistence": "Persistence", "charge_at_pH7.5": "Charge at pH 7.5"}
    basins = BASIN_ORDER
    fig = plt.figure(figsize=(7.2, 3.0))
    axa = fig.add_axes([0.17, 0.2, 0.36, 0.71]); axb = fig.add_axes([0.62, 0.2, 0.36, 0.71], sharey=axa)
    ypos = {l: -(i + (0.6 if i >= 4 else 0)) for i, l in enumerate(lenses)}
    off = {b: 0.30 - 0.15 * j for j, b in enumerate(basins)}
    for l in lenses:
        for b in basins:
            r = Cg[(Cg.unit == BASIN_UNIT[b]) & (Cg.lens == l)]
            if r.empty: continue
            r = r.iloc[0]; y = ypos[l] + off[b]
            axa.plot([0, r.ceiling], [y, y], color=GRID, lw=2.0, solid_capstyle="butt", zorder=1)
            axa.plot([r.ceiling] * 2, [y - 0.06, y + 0.06], color="#7a7a7a", lw=0.9, zorder=2)
            axa.scatter(r.ARI, y, s=16, color=BASIN_COL[b], edgecolor="white", lw=0.4, zorder=3)
            axb.scatter(r.ARI / r.ceiling, y, s=16, color=BASIN_COL[b], edgecolor="white", lw=0.4, zorder=3)
    for ax in (axa, axb):
        ax.axvline(0, color="#9a958d", lw=0.7, zorder=0); clean(ax, "x")
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    axa.set_yticks([ypos[l] for l in lenses]); axa.set_yticklabels([lab[l] for l in lenses])
    axb.tick_params(labelleft=False)
    axa.set_xlabel("ARI (dot) and highest attainable ARI (bar end)")
    axb.set_xlabel("Observed ARI as share of the attainable maximum")
    axa.set_xlim(-0.03, 0.85); axb.set_xlim(-0.12, 0.6)
    hb = [Line2D([], [], ls="", marker="o", ms=4.5, color=BASIN_COL[b], mec="white", label=b) for b in basins]
    axb.legend(handles=hb, fontsize=6.5, frameon=False, loc="lower right", handletextpad=0.2)
    panel(axa, "a", x=-0.42, y=1.03, ha="left"); panel(axb, "b", x=-0.04, y=1.03, ha="left")
    save(fig, "fig11_ari_ceiling.png")


# -------------------------
# Workflow
# -------------------------
def fig_workflow():
    fig = plt.figure(figsize=(7.2, 3.0)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 42)
    ax.axis("off")
    top = [("1  Data", "390 river sites, 5 basins\n182 compounds detected\nin ≥ 10 % of sites\nlog$_{10}$ conc., MDL/2 floor"),
           ("2  Spatial units", "5 basins (main text)\n10 non-overlapping units:\n8 sections + Tajo +\nBasque Country"),
           ("3  Network inference", "Graphical lasso + StARS\npartial correlations\n→ weighted network\nper unit (seed 42; 1–9)"),
           ("4  Communities", "Leiden modularity, best of\n200 runs (reference partition)\nFast-greedy and Louvain\nas cross-checks")]
    bot = [("Is there structure?", "Q and VI$_D$ vs 200\nstrength-preserving\nsurrogate networks", BLUE),
           ("What does it reflect?", "ARI with 26 compound\nand site lenses (label\nshuffles); enrichment;\nparent–TP pairs", "#1AA67A"),
           ("Is it robust?", "Surrogate lens null, site\ncovariates, MB, Kendall τ$_b$,\n≥ 30 % detection, seeds,\nsource vs fate", "#EA6A3A"),
           ("Does it change with stress?", "Topology and node roles;\nΔQ vs median ΣTU\n(TRIDENT EC10)", DARK)]
    bw, gap, x0 = 23.0, 2.0, 1.0
    for i, (t, b) in enumerate(top):
        x = x0 + i * (bw + gap)
        ax.add_patch(FancyBboxPatch((x, 29), bw, 12, boxstyle="round,pad=0,rounding_size=1.0",
                                    facecolor="#F3F2EF", edgecolor="#CFCBC4", lw=0.9))
        ax.text(x + 1.6, 39.2, t, fontsize=8.5, fontweight="bold", va="top")
        ax.text(x + 1.6, 36.0, b, fontsize=6.9, va="top", color="#333333", linespacing=1.3)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + bw + 0.3, 35), (x + bw + gap - 0.3, 35), arrowstyle="-|>",
                                         mutation_scale=7, color="#7a7a7a", lw=1.0))
    xs = [x0 + i * (bw + gap) + bw / 2 for i in range(4)]
    ax.plot([xs[-1], xs[-1]], [29, 21], color="#7a7a7a", lw=1.0)
    ax.plot([xs[0], xs[-1]], [21, 21], color="#7a7a7a", lw=1.0)
    for i, (t, b, col) in enumerate(bot):
        x = x0 + i * (bw + gap)
        ax.add_patch(FancyArrowPatch((xs[i], 21), (xs[i], 14.4), arrowstyle="-|>", mutation_scale=7,
                                     color="#7a7a7a", lw=1.0))
        ax.add_patch(FancyBboxPatch((x, 1), bw, 13, boxstyle="round,pad=0,rounding_size=1.0",
                                    facecolor="white", edgecolor=col, lw=1.1))
        ax.text(x + 1.6, 12.2, t, fontsize=8.3, fontweight="bold", va="top", color=col)
        ax.text(x + 1.6, 9.0, b, fontsize=6.9, va="top", color="#333333", linespacing=1.3)
    save(fig, "fig13_workflow.png")


# -------------------------
# Covariate adjustment
# -------------------------
def fig_covariates():
    A = pd.read_csv(RO / "adjusted_partition_change.csv").set_index("unit")
    units = [u for u in ORDER13 if u in A.index]
    ypos, y = {}, 0.0
    for u in units:
        if u.startswith("Basin_") and ypos: y -= 0.5
        ypos[u] = y; y -= 1
    fig = plt.figure(figsize=(7.2, 3.6))
    axa = fig.add_axes([0.20, 0.13, 0.33, 0.80]); axb = fig.add_axes([0.62, 0.13, 0.36, 0.80], sharey=axa)
    for u in units:
        col = BASIN_COL[RIVER[u]]; basin = u.startswith("Basin_"); yy = ypos[u]
        v = A.loc[u, "ARI_adjusted_vs_reference"]
        axa.barh(yy, v, height=0.62, color=col, alpha=1.0 if basin else 0.55, lw=0)
        axa.text(v + 0.015, yy, f"{v:.2f}", fontsize=6.6, va="center", color="#4d4d4d")
        e0, e1 = T1.loc[u, "edges"], A.loc[u, "edges"]
        axb.plot([e0, e1], [yy, yy], color="#D3D0CA", lw=2.0, zorder=1, solid_capstyle="round")
        axb.scatter(e0, yy, s=22, color="#A3A09A", zorder=2, lw=0)
        axb.scatter(e1, yy, s=24, marker="D", color=col, zorder=3, edgecolor="white", lw=0.3)
    axa.set_yticks([ypos[u] for u in units])
    axa.set_yticklabels([label(u) for u in units])
    for t, u in zip(axa.get_yticklabels(), units):
        if u.startswith("Basin_"): t.set_fontweight("bold"); t.set_color("#1a1a1a")
    for ax in (axa, axb):
        clean(ax, "x"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    axb.tick_params(labelleft=False)
    axa.set_xlim(0, 1.0); axa.set_xlabel("ARI, adjusted vs reference partition")
    axb.set_xlim(0, None); axb.set_xlabel("Edges")
    hb = [Line2D([], [], ls="", marker="o", ms=5, color="#A3A09A", label="Reference network"),
          Line2D([], [], ls="", marker="D", ms=5, color=DARK, mec="white", label="Covariate-adjusted network")]
    axb.legend(handles=hb, fontsize=6.6, frameon=False, loc="lower right")
    panel(axa, "a", x=-0.55, y=1.02, ha="left"); panel(axb, "b", x=-0.04, y=1.02, ha="left")
    save(fig, "figS4_covariate_adjustment.png")


if __name__ == "__main__":
    print(f"[extra figures] -> {FO}", flush=True)
    if "lenses" in ONLY_X:
        for b in ["Danube", "Elbe", "Rhine"]:
            fig_all_lenses(BASIN_UNIT[b])
    if "ceiling" in ONLY_X: fig_ceiling()
    if "workflow" in ONLY_X: fig_workflow()
    if "covariates" in ONLY_X: fig_covariates()
