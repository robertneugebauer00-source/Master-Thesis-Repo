"""03_figures.py - thesis figures from outputs/R/ and outputs/python/ (run 01, 01b and 02 first).

Usage:  python 03_figures.py                       all figures
        python 03_figures.py --only map,networks   selected figures

key           thesis figure
map           1   study area
networks      3   basin networks
nulls         4   null tests
agreement     5, S5  partition agreement
lenses        6   lens heatmap, basins
composition   7   community composition
sourcefate    -   first version of Figure 8 (05_fig_source_fate_v2.py builds the final one)
topology      9   topology and node roles
gradient      10  excess modularity vs median sum-TU
risk          11  mixture risk by route and community
gallery       S1  all 13 unit networks
lenses_all    S2  lens heatmap, all units
detection     S3  detection check
robustness    S6  robustness matrix
thesis        copies the final set to outputs/figures_thesis/ with thesis numbers
"""
import argparse, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle, Polygon as MplPolygon
from matplotlib.collections import PatchCollection, LineCollection

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
IN, RO, PO = ROOT / "inputs", ROOT / "outputs" / "R", ROOT / "outputs" / "python"
FO = ROOT / "outputs" / "figures"
FO.mkdir(parents=True, exist_ok=True)

ALL_FIGS = ["map", "networks", "nulls", "agreement", "lenses", "composition", "robustness",
            "topology", "gradient", "gallery", "lenses_all", "detection", "sourcefate", "risk", "thesis"]
ap = argparse.ArgumentParser()
ap.add_argument("--only", default=",".join(ALL_FIGS))
ARGS = ap.parse_args()
ONLY = [s.strip() for s in ARGS.only.split(",") if s.strip()]

# -------------------------
# Style
# -------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": "#9a958d", "axes.linewidth": 0.7, "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d",
    "axes.labelcolor": "#1a1a1a", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 400, "figure.dpi": 100, "mathtext.default": "regular",
})
BLUE, GREY, DARK, GRID = "#2B6FD6", "#A3A09A", "#4A4A4A", "#E3E1DC"
ROUTE_COL = {"wastewater": "#2B6FD6", "agriculture": "#1AA67A", "industrial/other": "#EA6A3A", "urban runoff": "#4A4A4A"}
ROUTE_LAB = {"wastewater": "Wastewater", "agriculture": "Agriculture", "industrial/other": "Industrial/other",
             "urban runoff": "Urban runoff"}
BASIN_COL = {"Danube": "#0072B2", "Elbe": "#009E73", "Rhine": "#E69F00", "Tajo": "#D55E00", "Basque Country": "#CC79A7"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#D6E6FB", "#7FB0EE", "#2B6FD6", "#0E3A7A"])
DISC_FACE, DISC_EDGE = "#F3F2EF", "#CFCBC4"

def panel(ax, letter, x=-0.02, y=1.02, ha="right", size=11, title=None):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=size, fontweight="bold", ha=ha, va="bottom")
    if title:
        ax.text(x + 0.05, y, title, transform=ax.transAxes, fontsize=size, fontweight="bold", ha="left", va="bottom")

def clean(ax, grid_axis=None):
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.7, zorder=0); ax.set_axisbelow(True)

def save(fig, name):
    fig.savefig(FO / name, dpi=400, facecolor="white"); plt.close(fig); print("  wrote", name, flush=True)

halo = lambda w=2: [pe.withStroke(linewidth=w, foreground="white")]

# -------------------------
# Data
# -------------------------
UNITS = pd.read_csv(RO / "units.csv")
MAIN = UNITS.unit[UNITS.in_main].tolist()
CROSS = UNITS.unit[UNITS.in_cross].tolist()
SHORT = {"Basque Country internal basins": "Basque Country"}
RIVER = {u: SHORT.get(b, b) for u, b in zip(UNITS.unit, UNITS.basin)}
NSITES = UNITS.set_index("unit").n_sites
BASIN_ORDER = ["Danube", "Elbe", "Rhine", "Tajo", "Basque Country"]
BASIN_UNIT = {RIVER[u]: u for u in MAIN}
SEC_ORDER = {"Upper": 0, "Middle": 1, "Lower": 2}
# 13 units, grouped by river: basin first, then its sections upstream -> downstream
ORDER13 = []
for b in BASIN_ORDER:
    ORDER13.append(BASIN_UNIT[b])
    secs = [u for u in UNITS.unit if u.startswith("Sec_") and RIVER[u] == b]
    ORDER13 += sorted(secs, key=lambda u: SEC_ORDER[u.split("_")[-1]])

def label(u, short=False):
    if u.startswith("Basin_"):
        return RIVER[u] if short else ("Basque Country basins" if RIVER[u] == "Basque Country" else f"{RIVER[u]} basin")
    pos = u.split("_")[-1]
    return f"{RIVER[u]} {pos[0]}" if short else f"{RIVER[u]} {pos.lower()} section"

T1 = pd.read_csv(RO / "table1_network_summary.csv").set_index("unit")
PART = pd.read_csv(RO / "partitions" / "seed_42.csv")
LENS = pd.read_csv(PO / "lens_table.csv").set_index("compound")

def network(u):
    A = pd.read_csv(RO / "networks" / "seed_42" / f"{u}.csv", index_col=0)
    W = A.to_numpy(float); nm = list(A.index); G = nx.Graph(); G.add_nodes_from(nm)
    for i, j in zip(*np.nonzero(np.triu(W, 1))): G.add_edge(nm[i], nm[j], weight=W[i, j])
    return G

def partition(u):
    p = PART[(PART.unit == u) & PART.connected]
    return dict(zip(p.compound, p.community_R.astype(int)))

LENS_LAB = {
    "emission_route": "Emission route", "source": "Emission source", "source_with_crop": "Source × crop",
    "source_x_parent_TP": "Source × parent/TP", "pathway": "Pathway class", "use_group": "Use group",
    "use_detail": "Use detail", "crop": "Crop (pesticides)",
    "parent_family": "Parent–TP family (curated)", "parent_family_pubchem": "Parent–TP family (PubChem)",
    "parent_or_TP": "Parent or TP",
    "structure_cluster": "Structure cluster (ToxPrint)", "classyfire_class": "ClassyFire class",
    "classyfire_superclass": "ClassyFire superclass",
    "mode_of_action": "Mode of action", "potency_PNEC": "Potency (PNEC class)", "sensitive_taxon": "Most sensitive taxon",
    "hydrophobicity_logKow": "Hydrophobicity (log K$_{ow}$)", "mobility_Koc": "Mobility (log K$_{oc}$)",
    "persistence": "Persistence", "charge_at_pH7.5": "Charge at pH 7.5",
    "detection_frequency": "Detection frequency", "dominant_gradient": "Dominant site gradient",
    "wastewater_response": "Wastewater response (UDF)", "source_x_wastewater": "Source × wastewater response",
    "hotspot_region": "Hotspot region",
}
LENS_GROUPS = [
    ("Source and use", ["emission_route", "source", "source_with_crop", "source_x_parent_TP", "pathway",
                        "use_group", "use_detail", "crop"]),
    ("Parent–TP relation", ["parent_family", "parent_family_pubchem", "parent_or_TP"]),
    ("Chemical structure", ["structure_cluster", "classyfire_class", "classyfire_superclass"]),
    ("Ecotoxicology", ["mode_of_action", "potency_PNEC", "sensitive_taxon"]),
    ("Physicochemical fate", ["hydrophobicity_logKow", "mobility_Koc", "persistence", "charge_at_pH7.5"]),
    ("Site-derived (same data as network)", ["detection_frequency", "dominant_gradient", "wastewater_response",
                                             "source_x_wastewater", "hotspot_region"]),
]

def route_marker(r): return "D" if r == "urban runoff" else "o"

def route_legend_handles(ms=5):
    return [Line2D([], [], marker=route_marker(r), ls="", color=c, mec="white", mew=0.4, ms=ms, label=ROUTE_LAB[r])
            for r, c in ROUTE_COL.items()]

# -------------------------
# Figure 1: map
# -------------------------
def fig_map():
    sites = pd.read_csv(RO / "sites.csv")
    us = pd.read_csv(RO / "unit_sites.csv").merge(sites[["site_id", "lat", "lon"]], on="site_id")
    gj = IN / "ne_110m_admin_0_countries.geojson"
    world = json.load(open(gj, encoding="utf-8")) if gj.exists() else None
    if world is None: print("  (map: geojson not in inputs/, drawing without country outlines)")

    def hull(xy):
        pts = sorted(map(tuple, np.asarray(xy, float)))
        cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lo, up = [], []
        for p in pts:
            while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
            lo.append(p)
        for p in reversed(pts):
            while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
            up.append(p)
        h = lo[:-1] + up[:-1]
        return np.asarray(h + [h[0]])

    def shade(col, f):
        c = np.array(to_rgb(col))
        return tuple(c + (1 - c) * (-f)) if f < 0 else tuple(c * (1 - f))
    POS_SHADE = {"Upper": -0.45, "Middle": 0.0, "Lower": 0.40}
    SEC_LABEL = {"Sec_Danube_Upper": ((10.2, 46.35), "center"), "Sec_Danube_Middle": ((20.6, 49.55), "left"),
                 "Sec_Danube_Lower": ((25.6, 42.75), "center"), "Sec_Elbe_Upper": ((16.6, 51.15), "left"),
                 "Sec_Elbe_Middle": ((16.0, 52.75), "left"), "Sec_Elbe_Lower": ((13.6, 54.75), "left"),
                 "Sec_Rhine_Upper": ((4.4, 47.15), "right"), "Sec_Rhine_Lower": ((3.3, 52.6), "right")}
    BASIN_LABEL = {"Danube": (21.5, 47.6, "center"), "Elbe": (9.8, 54.4, "right"), "Rhine": (2.6, 50.4, "right"),
                   "Tajo": (-8.4, 40.6, "center"), "Basque Country": (-2.7, 44.25, "center")}
    k = 1.0
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * 0.62))
    if world is not None:
        polys = []
        for f in world["features"]:
            g = f["geometry"]
            rings = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            for poly in rings:
                for ring in poly:
                    a = np.asarray(ring)
                    if a[:, 0].min() > 32 or a[:, 0].max() < -12: continue
                    polys.append(MplPolygon(a, closed=True))
        ax.add_collection(PatchCollection(polys, facecolor="#ECEAE6", edgecolor="#B9B4AC", linewidth=0.4, zorder=1))
    ax.set_facecolor("#F4F8FA"); ax.set_xlim(-10, 30.8); ax.set_ylim(36, 55.4)

    in_basin = set(us[us.unit.isin(MAIN)].site_id)
    other = sites[~sites.site_id.isin(in_basin) & sites.lat.notna()]
    ax.scatter(other.lon, other.lat, s=4, c="#A6A6A6", alpha=0.5, lw=0, zorder=4)
    for b in BASIN_ORDER:
        s = us[us.unit == BASIN_UNIT[b]].dropna(subset=["lat"])
        h = hull(s[["lon", "lat"]].to_numpy())
        ax.fill(h[:, 0], h[:, 1], color=BASIN_COL[b], alpha=0.07, lw=0, zorder=2)
        ax.plot(h[:, 0], h[:, 1], color=BASIN_COL[b], lw=1.5, alpha=0.9, zorder=3)
        x, y, ha = BASIN_LABEL[b]
        ax.text(x, y, b.upper(), color=BASIN_COL[b], fontsize=9, fontweight="bold", ha=ha, va="center",
                zorder=9, path_effects=halo(2.6))
        if b in ("Tajo", "Basque Country"):
            ax.scatter(s.lon, s.lat, s=9, color=BASIN_COL[b], edgecolor="white", lw=0.25, zorder=6)
    for u in [u for u in UNITS.unit if u.startswith("Sec_")]:
        s = us[us.unit == u].dropna(subset=["lat"]); b = RIVER[u]; pos = u.split("_")[-1]
        col = shade(BASIN_COL[b], POS_SHADE[pos]); h = hull(s[["lon", "lat"]].to_numpy())
        ax.plot(h[:, 0], h[:, 1], color=col, lw=0.9, ls=(0, (3, 2)), zorder=5)
        ax.scatter(s.lon, s.lat, s=9, color=col, edgecolor="white", lw=0.25, alpha=0.95, zorder=6)
        (lx, ly), ha = SEC_LABEL.get(u, ((s.lon.median(), s.lat.median() + 1), "center"))
        ax.annotate(f"{pos}\n(n = {len(s)})", xy=(s.lon.median(), s.lat.median()), xytext=(lx, ly), fontsize=6.3,
                    color=col, ha=ha, va="center", linespacing=1.05, zorder=8, path_effects=halo(1.8),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1, shrinkB=2))
    hand = [Line2D([], [], color="0.3", lw=1.5, label="River basin"),
            Line2D([], [], color="0.3", lw=0.9, ls=(0, (3, 2)), label="Section"),
            Line2D([], [], marker="o", ls="", color="#A6A6A6", ms=3.5, label="Other sampling sites")]
    ax.legend(handles=hand, loc="lower right", fontsize=6.8, frameon=True, framealpha=0.9, edgecolor="none", borderpad=0.6)
    ax.annotate("N", xy=(0.975, 0.955), xycoords="axes fraction", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.annotate("", xy=(0.975, 0.93), xytext=(0.975, 0.845), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3))
    bar = 500 / (111.32 * np.cos(np.deg2rad(45.5))); yb, xb = 36 + 0.045 * 19.4, -10 + 0.025 * 40.8
    ax.plot([xb, xb + bar], [yb, yb], color="black", lw=2.4, solid_capstyle="butt", zorder=9)
    ax.plot([xb + bar / 2, xb + bar], [yb, yb], color="white", lw=2.4, solid_capstyle="butt", zorder=10)
    ax.text(xb + bar / 2, yb + 0.25, "500 km", ha="center", va="bottom", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.6); sp.set_color("#888888")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "fig01_study_area.png")

# -------------------------
# Figure 3: basin networks
# -------------------------
def disc_layout(G, part, seed=7):
    # disc radius ~ sqrt(size), discs placed by a spring layout, then overlap removal
    comms = {}
    for v, c in part.items(): comms.setdefault(c, []).append(v)
    rad = {c: 0.42 * np.sqrt(len(vs)) + 0.32 for c, vs in comms.items()}
    local = {}
    for c, vs in comms.items():
        H = G.subgraph(vs)
        if len(vs) == 1: p = {vs[0]: np.zeros(2)}
        elif len(vs) == 2: p = {vs[0]: np.array([-.5, 0.]), vs[1]: np.array([.5, 0.])}
        else: p = nx.spring_layout(H, seed=seed, k=1.6 / np.sqrt(len(vs)), iterations=200)
        xy = np.array(list(p.values())); xy = xy - xy.mean(0)
        r = np.hypot(xy[:, 0], xy[:, 1])
        if len(vs) > 2:   # spread radii evenly over the disc
            rr = (np.argsort(np.argsort(r)) + 0.5) / len(r)
            xy = xy / np.where(r > 0, r, 1)[:, None] * np.sqrt(rr)[:, None]
        else:
            xy = xy / (r.max() or 1)
        for v, q in zip(p, xy * (rad[c] - 0.26)): local[v] = q
    CG = nx.Graph(); CG.add_nodes_from(comms)
    for a, b in G.edges:
        ca, cb = part.get(a), part.get(b)
        if ca is None or cb is None or ca == cb: continue
        w = CG[ca][cb]["weight"] + 1 if CG.has_edge(ca, cb) else 1
        CG.add_edge(ca, cb, weight=w)
    pos = nx.spring_layout(CG, seed=seed, weight="weight", k=2.2 / np.sqrt(len(comms)), iterations=300)
    scale = sum(rad.values()) * 0.55
    P = {c: np.array(p) * scale for c, p in pos.items()}
    cs = list(P); rng = np.random.default_rng(seed)
    for it in range(1500):
        moved = False
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = cs[i], cs[j]; d = P[b] - P[a]; dist = np.hypot(*d)
                need = rad[a] + rad[b] + 0.18
                if dist < need:
                    if dist < 1e-6: d = rng.normal(size=2); dist = np.hypot(*d)
                    push = (need - dist) / 2 * d / dist
                    wa, wb = rad[b] / (rad[a] + rad[b]), rad[a] / (rad[a] + rad[b])
                    P[a] = P[a] - push * wa * 2; P[b] = P[b] + push * wb * 2; moved = True
        cen = np.mean([P[c] for c in cs], 0)
        for c in cs: P[c] = P[c] + (cen - P[c]) * 0.01        # mild gravity keeps the packing compact
        if not moved and it > 50: break
    xy = {v: P[part[v]] + local[v] for v in part}
    return comms, rad, P, CG, xy

def draw_disc_network(ax, u, letter, title=None, fs=1.0, title_y=1.13):
    G = network(u); part = partition(u); G = G.subgraph(list(part)).copy()
    comms, rad, P, CG, xy = disc_layout(G, part)
    for a, b, d in CG.edges(data=True):
        ax.plot(*zip(P[a], P[b]), color="#CFCBC4", lw=0.4 + 0.35 * np.sqrt(d["weight"]), alpha=0.8, zorder=1,
                solid_capstyle="round")
    for c in comms:
        ax.add_patch(Circle(P[c], rad[c], facecolor=DISC_FACE, edgecolor=DISC_EDGE, lw=0.8, zorder=2))
    segs = [(xy[a], xy[b]) for a, b in G.edges if part[a] == part[b]]
    ax.add_collection(LineCollection(segs, colors="#8F8B85", linewidths=0.25, alpha=0.6, zorder=3))
    deg = dict(G.degree())
    for r, col in ROUTE_COL.items():
        vs = [v for v in G if LENS.emission_route.get(v) == r]
        if not vs: continue
        ax.scatter([xy[v][0] for v in vs], [xy[v][1] for v in vs], s=[(5 + 1.1 * deg[v]) * fs ** 2 for v in vs], c=col,
                   marker=route_marker(r), edgecolors="white", linewidths=0.25, zorder=4)
    vs = [v for v in G if LENS.emission_route.get(v) not in ROUTE_COL]
    if vs: ax.scatter([xy[v][0] for v in vs], [xy[v][1] for v in vs], s=6, c="#BDBDBD", zorder=4, lw=0)
    allc = np.array(list(P.values())); cen = allc.mean(0)
    for c, vs in comms.items():
        if len(vs) < 4: continue
        d = P[c] - cen; d = d / (np.hypot(*d) or 1) if np.hypot(*d) > 1e-6 else np.array([0, 1.])
        q = P[c] + d * (rad[c] + 0.32)
        ax.text(*q, f"C{c}", fontsize=6.3 * fs, color="#4d4d4d", ha="center", va="center", zorder=5, path_effects=halo(1.5))
    pts = np.array([P[c] + np.array(s) * rad[c] for c in P for s in ([1, 0], [-1, 0], [0, 1], [0, -1])])
    lo, hi = pts.min(0) - 0.6, pts.max(0) + 0.6
    span = max(hi - lo); mid = (hi + lo) / 2
    ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2); ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax.set_aspect("equal"); ax.axis("off")
    t = T1.loc[u]
    ax.text(0.0, title_y, f"{letter}  {title or RIVER[u]}", transform=ax.transAxes, fontsize=11 * fs,
            fontweight="bold", va="bottom")
    ax.text(0.0, 1.0, f"{int(t.n_sites)} sites · {int(t.connected)}/{int(t.compounds)} compounds connected\n"
                      f"{int(t.edges)} edges · {int(t.communities)} communities · Q = {t.Q_weighted:.2f}",
            transform=ax.transAxes, fontsize=7 * fs, color="#4d4d4d", va="bottom", linespacing=1.3)

def fig_networks():
    fig = plt.figure(figsize=(7.2, 6.0))
    boxes = [(0.00, 0.50), (0.335, 0.50), (0.67, 0.50), (0.00, 0.03), (0.335, 0.03)]
    for (x, y), b, L in zip(boxes, BASIN_ORDER, "abcde"):
        ax = fig.add_axes([x + 0.005, y, 0.32, 0.39]); draw_disc_network(ax, BASIN_UNIT[b], L)
    lg = fig.add_axes([0.69, 0.03, 0.30, 0.42]); lg.axis("off")
    l1 = lg.legend(handles=route_legend_handles(5.5), title="Emission route", loc="upper left", frameon=False,
                   fontsize=7.5, title_fontsize=8, alignment="left", bbox_to_anchor=(0, 1))
    lg.add_artist(l1)
    sz = [Line2D([], [], marker="o", ls="", color=GREY, ms=np.sqrt(5 + 1.1 * d), label=str(d)) for d in (2, 10, 40)]
    lg.legend(handles=sz, title="Node degree", loc="upper left", frameon=False, fontsize=7.5, title_fontsize=8,
              ncol=3, alignment="left", bbox_to_anchor=(0, 0.62), columnspacing=1.0, handletextpad=0.3)
    lg.text(0, 0.30, "Discs: Leiden communities (C1 = largest).\nLines inside discs: edges within a "
                     "community;\ngrey bands: edges between communities\n(wider = more edges).\n"
                     "Isolated compounds are not drawn.", fontsize=6.6, color="#4d4d4d", va="top", linespacing=1.35)
    save(fig, "fig02_basin_networks.png")

# -------------------------
# Figure 4: null tests
# -------------------------
def load_surr(u):
    f = PO / "surrogates" / f"{u}__seed42.npz"
    return np.load(f, allow_pickle=True) if f.exists() else None

def fig_nulls():
    MQ = pd.read_csv(PO / "modularity_null.csv").set_index("unit")
    VI = pd.read_csv(PO / "vi_null.csv").set_index("unit")
    fig = plt.figure(figsize=(7.2, 3.2))
    axa = fig.add_axes([0.13, 0.20, 0.25, 0.72]); axb = fig.add_axes([0.42, 0.20, 0.22, 0.72])
    axc = fig.add_axes([0.73, 0.20, 0.25, 0.72])
    rng = np.random.default_rng(1)
    for i, b in enumerate(BASIN_ORDER):
        u = BASIN_UNIT[b]; y = len(BASIN_ORDER) - 1 - i; S = load_surr(u)
        for ax, key, obs, null_mean, null_sd, txt in [
            (axa, "Q_null", MQ.loc[u, "Q_obs"], MQ.loc[u, "null_mean"], MQ.loc[u, "null_sd"],
             f"ΔQ = {MQ.loc[u, 'delta_Q']:.2f}\nz = {MQ.loc[u, 'z_Q']:.1f}".replace("-", "−")),
            (axb, "VI_null", VI.loc[u, "VI_obs"], VI.loc[u, "null_mean"], VI.loc[u, "null_sd"],
             f"z = {VI.loc[u, 'z_VI']:.1f}\np = {VI.loc[u, 'p_mc_left']:.3f}".replace("-", "−"))]:
            if S is not None:
                v = np.asarray(S[key], float); v = v[np.isfinite(v)]
                ax.scatter(v, y + rng.uniform(-0.17, 0.17, len(v)), s=2.5, color=GREY, alpha=0.55, lw=0, zorder=2)
            ax.plot([null_mean - null_sd, null_mean + null_sd], [y, y], color=DARK, lw=1.4, zorder=3)
            ax.plot([null_mean, null_mean], [y - 0.16, y + 0.16], color=DARK, lw=1.4, zorder=3)
            ax.scatter([obs], [y], marker="D", s=28, color=BLUE, edgecolors="white", lw=0.5, zorder=4)
            right = max(obs, null_mean + null_sd + (0.04 if ax is axb else 0))
            ax.text(right + (0.02 if ax is axa else 0.012), y, txt, fontsize=6.4, color="#4d4d4d", va="center",
                    linespacing=1.15)
    for ax in (axa, axb):
        ax.set_yticks(range(len(BASIN_ORDER))); ax.set_ylim(-0.6, len(BASIN_ORDER) - 0.4); clean(ax, "x")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axa.set_yticklabels(BASIN_ORDER[::-1], fontsize=8); axb.set_yticklabels([])
    axa.set_xlim(0.2, 1.0); axa.set_xlabel("Modularity Q")
    axb.set_xlim(-0.01, max(0.5, VI.null_mean.max() + 0.15)); axb.set_xlabel("Partition variability VI$_D$")
    # c: z of both tests, all 13 units
    d = MQ[["z_Q"]].join(VI[["z_VI", "p_mc_left"]])
    for u, r in d.iterrows():
        if u in MAIN:
            axc.scatter(r.z_Q, r.z_VI, marker="D", s=30, color=BLUE, edgecolors="white", lw=0.5, zorder=4)
            axc.text(r.z_Q, r.z_VI - 0.28, RIVER[u].replace(" Country", ""), fontsize=6.5, ha="center", va="top",
                     zorder=5, path_effects=halo(1.5))
        else:
            sig = r.p_mc_left <= 0.05
            axc.scatter(r.z_Q, r.z_VI, s=16, facecolor=GREY if sig else "white", edgecolor=GREY, lw=1, zorder=3)
    axc.axhline(0, color=GREY, lw=0.6); axc.set_xlim(left=0); clean(axc, "both")
    axc.set_xlabel("z, modularity test"); axc.set_ylabel("z, reproducibility test")
    hc = [Line2D([], [], marker="D", ls="", color=BLUE, mec="white", ms=5, label="Basin"),
          Line2D([], [], marker="o", ls="", color=GREY, ms=4, label="Section, p ≤ 0.05"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, ms=4, label="Section, n.s.")]
    axc.legend(handles=hc, fontsize=6.3, frameon=False, loc="lower left", handletextpad=0.2)
    for ax, L in zip((axa, axb, axc), "abc"): panel(ax, L, x=-0.03 if ax is not axa else -0.38, y=1.0, ha="left")
    h = [Line2D([], [], marker="D", ls="", color=BLUE, mec="white", ms=5, label="Observed network"),
         Line2D([], [], marker="o", ls="", color=GREY, ms=3, label="200 surrogate networks"),
         Line2D([], [], color=DARK, lw=1.4, label="Surrogate mean ± SD")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.4, -0.01))
    save(fig, "fig03_null_tests.png")

# -------------------------
# Figure 5 and S5: partition agreement
# -------------------------
def fig_agreement():
    OA = pd.read_csv(PO / "optimiser_agreement.csv").set_index("unit")
    sc = RO / "seed_comparison.csv"   # missing after a --quick run (no seeds 1-9)
    SC = pd.read_csv(sc).groupby("unit").ARI_vs_seed42.min() if sc.exists() else pd.Series(dtype=float)
    MB = pd.read_csv(PO / "mb_vs_glasso.csv").set_index("unit").partition_ARI
    PA = pd.read_csv(RO / "unit_pairs_ari.csv")
    # fast-greedy from the R partitions
    from sklearn.metrics import adjusted_rand_score
    FG_ARI = pd.Series(dtype=float)
    fgp, ldp = RO / "partitions_fastgreedy" / "seed_42.csv", RO / "partitions" / "seed_42.csv"
    if fgp.exists():
        PF, PL = (pd.read_csv(p).astype({"compound": str}) for p in (fgp, ldp))
        for u in ORDER13:
            a = PF[(PF.unit == u) & PF.connected].set_index("compound").community_R
            b = PL[(PL.unit == u) & PL.connected].set_index("compound").community_R
            cm = a.index.intersection(b.index)
            if len(cm): FG_ARI[u] = adjusted_rand_score(a[cm], b[cm])

    # Figure S5: optimiser, network seed and estimator
    fig = plt.figure(figsize=(6.3, 4.3))
    axa = fig.add_axes([0.28, 0.27, 0.69, 0.70])
    ys, y, lab, bold = [], 0, [], []
    for u in ORDER13:
        if u.startswith("Basin_") and ys: y += 0.5
        ys.append(y); lab.append(label(u)); bold.append(u.startswith("Basin_")); y += 1
    ys = np.array(ys); ys = ys.max() - ys
    for u, yy in zip(ORDER13, ys):
        if u in OA.index:
            axa.plot([OA.loc[u, "louvain_ARI_min"], OA.loc[u, "louvain_ARI_mean"]], [yy, yy], color=BLUE, lw=1.3, alpha=0.8)
            axa.scatter(OA.loc[u, "louvain_ARI_mean"], yy, s=22, color=BLUE, edgecolors="white", lw=0.5, zorder=4)
        if u in FG_ARI.index:
            axa.scatter(FG_ARI[u], yy, marker="D", s=14, color="#7a7a7a", lw=0, zorder=4)
        if u in SC.index: axa.scatter(SC[u], yy, marker="^", s=18, color="#1AA67A", lw=0, zorder=4)
        if u in MB.index: axa.scatter(MB[u], yy, marker="s", s=16, color="#EA6A3A", lw=0, zorder=4)
    axa.set_yticks(ys); axa.set_yticklabels(lab)
    for t, bb in zip(axa.get_yticklabels(), bold):
        if bb: t.set_fontweight("bold"); t.set_color("black")
        else: t.set_color("#4d4d4d")
    axa.tick_params(axis="y", length=0); axa.set_xlim(0, 1.03); axa.set_ylim(-0.6, ys.max() + 0.6)
    axa.set_xlabel("Adjusted Rand index (ARI)"); clean(axa, "x"); axa.spines["left"].set_visible(False)
    h = [Line2D([], [], color=BLUE, lw=1.3, marker="o", mec="white", ms=4.5,
                label="Louvain vs Leiden reference (mean; line to minimum of 200 runs)"),
         Line2D([], [], color="#7a7a7a", marker="D", ls="", ms=4, label="Fast-greedy vs Leiden reference"),
         Line2D([], [], color="#1AA67A", marker="^", ls="", ms=5, label="Glasso seeds 1-9 vs seed 42 (minimum)"),
         Line2D([], [], color="#EA6A3A", marker="s", ls="", ms=4.5, label="Neighbourhood selection (MB) vs glasso")]
    axa.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.40, -0.13), frameon=False, fontsize=6.6, ncol=2,
               columnspacing=1.2, handletextpad=0.4)
    save(fig, "figS5_optimiser_agreement.png")

    # Figure 5: ARI between the 10 non-overlapping units
    fig = plt.figure(figsize=(3.6, 3.4))
    axb = fig.add_axes([0.26, 0.22, 0.71, 0.74])
    P = PA[PA.in_cross & PA.relation.isin(["same_river", "different_river"])].copy()
    rng = np.random.default_rng(3)
    for i, rel in enumerate(["same_river", "different_river"]):
        d = P[P.relation == rel]
        cols = [BASIN_COL[RIVER[a]] if rel == "same_river" else GREY for a in d.unit_1]
        axb.scatter(i + rng.uniform(-0.2, 0.2, len(d)), d.ARI, s=16, c=cols, edgecolors="white", lw=0.4, zorder=3)
        m = d.ARI.median(); axb.plot([i - 0.3, i + 0.3], [m, m], color="black", lw=2, zorder=4)
        axb.text(i + 0.33, m, f"median\n{m:.2f}", fontsize=6.6, color="#4d4d4d", va="center", linespacing=1.1)
    axb.set_xticks([0, 1])
    axb.set_xticklabels([f"Same river\n(sections)\nn = {(P.relation == 'same_river').sum()}",
                         f"Different\nrivers\nn = {(P.relation == 'different_river').sum()}"], fontsize=7.5)
    axb.set_xlim(-0.5, 1.75); axb.set_ylabel("ARI between unit partitions\n(shared compounds)"); clean(axb, "y")
    hb = [Line2D([], [], marker="o", ls="", color=BASIN_COL[b], mec="white", ms=4.5, label=b)
          for b in ["Danube", "Elbe", "Rhine"]]
    axb.legend(handles=hb, fontsize=6.3, frameon=False, loc="upper right", handletextpad=0.2)
    save(fig, "fig04_partition_agreement.png")

# -------------------------
# Figure 6 and S2: lens heatmaps
# -------------------------
def lens_matrix(units):
    L = pd.read_csv(PO / "lens_tests.csv"); L = L[L.partition == "reference"]
    ari = L.pivot_table(index="lens", columns="unit", values="ARI", aggfunc="first")
    above = L.pivot_table(index="lens", columns="unit", values="above", aggfunc="first")
    return ari.reindex(columns=units), above.reindex(columns=units), L

def draw_heatmap(ax, ari, above, cols, col_labels, vmax=0.25, cell_w=1.0, x0=0.0, rot=0):
    rows, y, heads = [], 0, []
    for g, lens in LENS_GROUPS:
        lens = [l for l in lens if l in ari.index]
        if not lens: continue
        heads.append((y, g)); y += 1
        for l in lens: rows.append((y, l)); y += 1
    for yy, g in heads:
        ax.text(x0 - 4.9, yy, g, fontsize=8, fontweight="bold", ha="left", va="center")
    for yy, l in rows:
        ax.text(x0 - 0.12, yy, LENS_LAB.get(l, l), fontsize=7.5, ha="right", va="center", color="#4d4d4d")
        for j, u in enumerate(cols):
            v = ari.loc[l, u] if u in ari.columns else np.nan; ab = above.loc[l, u] if u in above.columns else np.nan
            x = x0 + j * cell_w
            if pd.isna(v):
                ax.add_patch(Rectangle((x + 0.04, yy - 0.42), cell_w - 0.08, 0.84, facecolor="#F3F2EF", edgecolor="none"))
                ax.text(x + cell_w / 2, yy, "–", ha="center", va="center", fontsize=7, color="#7a7a7a"); continue
            if bool(ab):
                c = SEQ(min(max(v, 0), vmax) / vmax)
                ax.add_patch(Rectangle((x + 0.04, yy - 0.42), cell_w - 0.08, 0.84, facecolor=c, edgecolor="none"))
                tc = "white" if v > 0.6 * vmax else "black"
            else:
                ax.add_patch(Rectangle((x + 0.06, yy - 0.40), cell_w - 0.12, 0.80, facecolor="white", edgecolor="#DCD9D3", lw=0.8))
                tc = "#8a8a8a"
            ax.text(x + cell_w / 2, yy, f"{0.0 if abs(v) < 0.005 else v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.8, color=tc)
    for j, cl in enumerate(col_labels):
        ax.text(x0 + j * cell_w + cell_w / 2, -1.0 if not rot else -0.8, cl, ha="center" if not rot else "left",
                va="bottom", fontsize=7.5 if not rot else 7, fontweight="bold", linespacing=1.0, rotation=rot,
                rotation_mode="anchor")
    return rows, y

def fig_lenses():
    cols = [BASIN_UNIT[b] for b in BASIN_ORDER]
    ari, above, L = lens_matrix(ORDER13)
    fig = plt.figure(figsize=(7.2, 6.4)); ax = fig.add_axes([0.0, 0.0, 0.79, 0.93])
    rows, ymax = draw_heatmap(ax, ari, above, cols, ["Danube", "Elbe", "Rhine", "Tajo", "Basque\nCountry"])
    bx = 5.35; bw = 1.6
    ax.text(bx + bw / 2, -1.0, "Units above\nchance (of 13)", ha="center", va="bottom", fontsize=7.5, linespacing=1.0)
    for yy, l in rows:
        n = ari.loc[l].notna().sum(); k = int(above.loc[l][ari.loc[l].notna()].astype(bool).sum())
        ax.add_patch(Rectangle((bx, yy - 0.18), bw, 0.36, facecolor="#ECEAE6", edgecolor="none"))
        if n: ax.add_patch(Rectangle((bx, yy - 0.18), bw * k / n, 0.36, facecolor=DARK, edgecolor="none"))
        ax.text(bx + bw + 0.1, yy, f"{k}/{n}", fontsize=7, va="center", color="#4d4d4d")
    ax.set_xlim(-5.0, 7.9); ax.set_ylim(ymax, -2.3); ax.axis("off")
    cax = fig.add_axes([0.81, 0.80, 0.16, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 0.25)), cax=cax, orientation="horizontal",
                      ticks=[0, 0.1, 0.2])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
    cax.set_title("ARI (above chance)", fontsize=7.5, loc="left")
    fig.text(0.81, 0.755, "White cells: ARI not above\nthe 95th percentile of 200\nlabel shuffles; – not tested",
             fontsize=6.5, color="#4d4d4d", va="top", linespacing=1.3)
    save(fig, "fig05_lens_heatmap_basins.png")

def fig_lenses_all():
    ari, above, _ = lens_matrix(ORDER13)
    labs = [label(u).replace("Basque Country basins", "Basque Country") for u in ORDER13]
    fig = plt.figure(figsize=(7.2, 7.4)); ax = fig.add_axes([0.0, 0.0, 1.0, 0.99])
    rows, ymax = draw_heatmap(ax, ari, above, ORDER13, labs, cell_w=0.62, rot=55)
    ax.set_xlim(-5.0, 13 * 0.62 + 0.9); ax.set_ylim(ymax, -6.2); ax.axis("off")
    cax = fig.add_axes([0.03, 0.92, 0.16, 0.014])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 0.25)), cax=cax, orientation="horizontal",
                      ticks=[0, 0.1, 0.2])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
    cax.set_title("ARI (above chance)", fontsize=7, loc="left")
    save(fig, "figS2_lens_heatmap_all_units.png")

# -------------------------
# Figure 7: community composition
# -------------------------
def prettify_source(s):
    s = s.replace("TPs + legacy (groundwater)", "TPs and legacy").replace("tire/road", "tyre/road")
    return s[0].upper() + s[1:]

def fig_composition():
    E = pd.read_csv(PO / "enrichment_tests.csv"); E = E[(E.lens == "source") & (E.q < 0.05) & (E.fold > 1)]
    srcs = [s for s in ["wastewater: pharmaceuticals", "wastewater: household/personal care",
                        "agriculture: current-use pesticides", "agriculture: TPs + legacy (groundwater)",
                        "industrial/other", "urban runoff: facade/roof biocides", "urban runoff: tire/road"]
            if s in set(LENS.source.dropna())]
    srcs += [s for s in LENS.source.dropna().unique() if s not in srcs]
    fig = plt.figure(figsize=(7.2, 4.4))
    boxes = {"Danube": [0.25, 0.60, 0.225, 0.30], "Elbe": [0.505, 0.60, 0.19, 0.30], "Rhine": [0.735, 0.60, 0.245, 0.30],
             "Tajo": [0.25, 0.10, 0.225, 0.30], "Basque Country": [0.505, 0.10, 0.225, 0.30]}
    for b, L in zip(BASIN_ORDER, "abcde"):
        u = BASIN_UNIT[b]; part = partition(u); ax = fig.add_axes(boxes[b])
        s = pd.Series(part); sizes = s.value_counts().sort_index()
        big = [c for c in sizes.index if sizes[c] >= 3]; small = [c for c in sizes.index if sizes[c] < 3]
        cols = [(f"C{c}", [c]) for c in big] + ([(f"{len(small)}×\n≤2", small)] if small else [])
        maxcols = 10
        if len(cols) > maxcols:
            rest = [c for _, cs in cols[maxcols - 1:] for c in cs]
            cols = cols[:maxcols - 1] + [(f"{len(rest)}×\n≤{max(sizes[c] for c in rest)}", rest)]
        enr = E[E.unit == u]
        for j, (cl, cs) in enumerate(cols):
            members = s[s.isin(cs)].index; n = len(members)
            cnt = LENS.source.reindex(members).value_counts()
            ax.text(j, -0.85, str(n), ha="center", va="center", fontsize=7, color="#4d4d4d")
            for i, src in enumerate(srcs):
                k = int(cnt.get(src, 0))
                face = SEQ(k / n) if k else "#F3F2EF"
                ax.add_patch(Rectangle((j - 0.46, i - 0.44), 0.92, 0.88, facecolor=face, edgecolor="none"))
                if k:
                    ax.text(j, i, str(k), ha="center", va="center", fontsize=6.6, color="white" if k / n > 0.45 else "black")
                if len(cs) == 1 and ((enr.community == cs[0]) & (enr.label == src)).any():
                    ax.add_patch(Rectangle((j - 0.44, i - 0.42), 0.88, 0.84, facecolor="none", edgecolor="black", lw=1.3))
        ax.set_xlim(-0.55, len(cols) - 0.45); ax.set_ylim(len(srcs) - 0.5, -1.3)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([c for c, _ in cols], fontsize=6.3, color="#4d4d4d")
        ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        if b in ("Danube", "Tajo"):
            ax.set_yticks(range(len(srcs))); ax.set_yticklabels([prettify_source(x) for x in srcs], fontsize=6.8, color="#4d4d4d")
            ax.text(-0.7, -0.85, "n per community", ha="right", va="center", fontsize=6.5, color="#7a7a7a", style="italic")
        else: ax.set_yticks([])
        ax.text(0, 1.03, L, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        ax.text(0.07 if len(cols) > 6 else 0.1, 1.03, b, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    cax = fig.add_axes([0.775, 0.465, 0.19, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal",
                      ticks=[0, 0.5, 1])
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
    cax.set_title("Share of community members", fontsize=7.2, loc="left")
    fig.text(0.775, 0.425, "Numbers: compounds per cell. Outlined:\nsource enriched in the community\n(BH q < 0.05).",
             fontsize=6.2, color="#4d4d4d", va="top", linespacing=1.25)
    # f: parent-TP pairs
    T = pd.read_csv(PO / "parent_tp_pooled_basins.csv")
    T = T[T.compound_class.isin(["pharmaceutical", "pesticide"]) & T.pair_type.isin(["parent-TP", "TP-TP"])]
    T = T.sort_values(["compound_class", "pair_type"], ascending=[False, True])
    axf = fig.add_axes([0.80, 0.10, 0.17, 0.20])
    for i, r in enumerate(T.itertuples()):
        y = len(T) - 1 - i; col = BLUE if r.compound_class == "pharmaceutical" else "#1AA67A"
        axf.barh(y, r.share_same, height=0.42, color=col)
        axf.plot([r.expected, r.expected], [y - 0.3, y + 0.3], color="black", lw=1.4)
        axf.text(r.share_same + 0.02, y, f"{r.same}/{r.pairs}", fontsize=6.2, va="center", color="#4d4d4d")
        axf.text(0, y + 0.3, f"{r.compound_class.capitalize()} {r.pair_type.replace('-', '–')}", fontsize=6.2,
                 va="bottom", color="#4d4d4d")
    axf.set_yticks([]); axf.set_xlim(0, 0.8); axf.set_ylim(-0.5, len(T) - 0.1); clean(axf, "x")
    axf.spines["left"].set_visible(False); axf.set_xlabel("Share of pairs in the same community", fontsize=7)
    axf.tick_params(labelsize=6.5)
    axf.text(0, 1.08, "f", transform=axf.transAxes, fontsize=10, fontweight="bold", va="bottom")
    axf.text(0.1, 1.08, "Parent–TP families", transform=axf.transAxes, fontsize=9, fontweight="bold", va="bottom")
    save(fig, "fig06_community_composition.png")

# -------------------------
# Figure S6: robustness matrix
# -------------------------
def fig_robustness():
    L = pd.read_csv(PO / "lens_tests.csv"); L = L[L.unit.isin(MAIN)]
    S = pd.read_csv(PO / "surrogate_lens_null.csv"); S = S[S.unit.isin(MAIN)]
    D = pd.read_csv(PO / "detection_variants.csv"); D = D[D.unit.isin(MAIN)]
    lenses = [("Source and use", ["emission_route", "source", "source_x_parent_TP", "pathway", "use_group", "crop"]),
              ("Parent–TP relation", ["parent_family", "parent_family_pubchem"]),
              ("Chemical structure", ["structure_cluster", "classyfire_class"]),
              ("Ecotoxicology", ["mode_of_action", "potency_PNEC"]),
              ("Physicochemical fate", ["hydrophobicity_logKow", "mobility_Koc", "persistence"]),
              ("Site-derived", ["detection_frequency"])]
    def from_lens(part, l):
        d = L[(L.partition == part) & (L.lens == l)].dropna(subset=["ARI"])
        return (int(d.above.astype(bool).sum()), len(d)) if len(d) else None
    def from_surr(l):
        d = S[S.lens == l].dropna(subset=["ARI_obs"])
        return (int((d.q_BH_within_unit <= 0.05).sum()), len(d)) if len(d) else None
    def from_var(net, l):
        if f"ARI {l}" not in D.columns: return None
        d = D[D.network == net].dropna(subset=[f"ARI {l}"])
        return (int(d[f"above {l}"].astype(bool).sum()), len(d)) if len(d) else None
    checks = [("Label\nshuffle\n(reference)", lambda l: from_lens("reference", l)),
              ("Surrogate-\nnetwork\nnull", from_surr),
              ("Site-\ncovariate-\nadjusted", lambda l: from_lens("adjusted", l)),
              ("Kendall\nτ$_b$\nvariant", lambda l: from_var("kendall", l)),
              ("Detection\n≥ 30 %\nfilter", lambda l: from_var("strict", l))]
    fig = plt.figure(figsize=(6.2, 4.9)); ax = fig.add_axes([0, 0, 0.80, 0.97])
    y = 0
    for g, ls in lenses:
        ax.text(-4.6, y, g, fontsize=8, fontweight="bold", va="center"); y += 1
        for l in ls:
            ax.text(-0.15, y, LENS_LAB[l], fontsize=7.5, ha="right", va="center", color="#4d4d4d")
            for j, (_, fn) in enumerate(checks):
                r = fn(l)
                if r is None:
                    ax.add_patch(Rectangle((j + 0.05, y - 0.4), 0.9, 0.8, facecolor="white", edgecolor="#DCD9D3", lw=0.8))
                    ax.text(j + 0.5, y, "–", ha="center", va="center", fontsize=7.5, color="#7a7a7a"); continue
                k, n = r
                face = SEQ(k / 5) if k else "#F3F2EF"
                ax.add_patch(Rectangle((j + 0.04, y - 0.42), 0.92, 0.84, facecolor=face, edgecolor="none"))
                ax.text(j + 0.5, y, str(k) if n == 5 else f"{k}/{n}", ha="center", va="center", fontsize=7.5,
                        color="white" if k >= 3 else "black", fontweight="bold" if k == n == 5 else "normal")
            y += 1
    for j, (t, _) in enumerate(checks):
        ax.text(j + 0.5, -0.9, t, ha="center", va="bottom", fontsize=6.8, linespacing=1.0)
    ax.set_xlim(-4.7, 5.15); ax.set_ylim(y, -3.3); ax.axis("off")
    cax = fig.add_axes([0.81, 0.73, 0.16, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 5)), cax=cax, orientation="horizontal",
                      ticks=range(6))
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
    cax.set_title("Basins with\nagreement (of 5)", fontsize=7.3, loc="left")
    fig.text(0.81, 0.68, "– not tested\nk/n: lens defined\nin n basins", fontsize=6.5, color="#4d4d4d", va="top",
             linespacing=1.3)
    save(fig, "figS6_robustness_matrix.png")

# -------------------------
# Figure 9: topology
# -------------------------
def fig_topology():
    TB = pd.read_csv(PO / "topology_basins.csv").set_index("basin")
    TN = pd.read_csv(PO / "topology_nulls.csv")
    NR = pd.read_csv(PO / "node_roles_basins.csv")
    fig = plt.figure(figsize=(7.2, 3.1))
    axa = fig.add_axes([0.14, 0.22, 0.22, 0.70]); axb = fig.add_axes([0.43, 0.22, 0.20, 0.70])
    axc = fig.add_axes([0.73, 0.22, 0.26, 0.70])
    rng = np.random.default_rng(5)
    for i, b in enumerate(BASIN_ORDER):
        y = len(BASIN_ORDER) - 1 - i
        if b not in TB.index: continue
        v = TN[TN.basin == b].C.to_numpy()
        axa.scatter(v, y + rng.uniform(-0.17, 0.17, len(v)), s=2.5, color=GREY, alpha=0.55, lw=0)
        axa.plot([v.mean() - v.std(), v.mean() + v.std()], [y, y], color=DARK, lw=1.4)
        axa.plot([v.mean()] * 2, [y - 0.16, y + 0.16], color=DARK, lw=1.4)
        axa.scatter(TB.loc[b, "C"], y, marker="D", s=28, color=BLUE, edgecolors="white", lw=0.5, zorder=4)
        axa.text(TB.loc[b, "C"] + 0.03, y, f"z = {TB.loc[b, 'z_C']:.1f}", fontsize=6.5, va="center", color="#4d4d4d")
        # b: route assortativity (p from 02_analyses.py)
        G = network(BASIN_UNIT[b]); G = G.subgraph([n for n in G if G.degree(n) > 0]).copy()
        lab = [n for n in G if isinstance(LENS.emission_route.get(n), str)]
        Gl = G.subgraph(lab).copy(); vals = [LENS.emission_route[n] for n in lab]
        perm = []
        for _ in range(200):
            nx.set_node_attributes(Gl, dict(zip(lab, rng.permutation(vals))), "route")
            perm.append(nx.attribute_assortativity_coefficient(Gl, "route"))
        perm = np.array(perm)
        axb.scatter(perm, y + rng.uniform(-0.17, 0.17, len(perm)), s=2.5, color=GREY, alpha=0.55, lw=0)
        axb.plot([perm.mean() - perm.std(), perm.mean() + perm.std()], [y, y], color=DARK, lw=1.4)
        axb.plot([perm.mean()] * 2, [y - 0.16, y + 0.16], color=DARK, lw=1.4)
        axb.scatter(TB.loc[b, "r_route"], y, marker="D", s=28, color=BLUE, edgecolors="white", lw=0.5, zorder=4)
        axb.text(TB.loc[b, "r_route"] + 0.03, y, f"p = {TB.loc[b, 'r_route_p']:.3f}", fontsize=6.5, va="center", color="#4d4d4d")
    for ax in (axa, axb):
        ax.set_yticks(range(5)); ax.set_ylim(-0.6, 4.6); clean(ax, "x"); ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axa.set_yticklabels(BASIN_ORDER[::-1], fontsize=8); axb.set_yticklabels([])
    axa.set_xlim(0, 0.95); axa.set_xlabel("Global clustering coefficient")
    axb.axvline(0, color=GREY, lw=0.8, zorder=0); axb.set_xlim(-0.15, 0.6); axb.set_xlabel("Emission-route assortativity")
    for r, col in ROUTE_COL.items():
        d = NR[NR.emission_route == r]
        axc.scatter(d.Pi, d.Zi, s=7 if r != "urban runoff" else 9, color=col, marker=route_marker(r), alpha=0.8,
                    lw=0, zorder=3)
    axc.axhline(2.5, color="#7a7a7a", ls="--", lw=0.8); axc.axvline(0.62, color="#7a7a7a", ls="--", lw=0.8)
    ylo, yhi = min(-2.3, NR.Zi.min() - 0.3), max(4.6, NR.Zi.max() + 0.5)
    axc.set_ylim(ylo, yhi); axc.set_xlim(-0.03, 0.85)
    for x, y, t in [(0.31, yhi - 0.3, "Module hubs"), (0.735, yhi - 0.3, "Network\nhubs"),
                    (0.31, ylo + 0.15, "Peripherals"), (0.735, ylo + 0.15, "Connectors")]:
        axc.text(x, y, t, fontsize=6.5, color="#7a7a7a", ha="center", va="top" if y > 0 else "bottom")
    clean(axc); axc.set_xlabel("Participation coefficient $P_i$"); axc.set_ylabel("Within-module degree $Z_i$")
    for ax, L, x in [(axa, "a", -0.45), (axb, "b", -0.05), (axc, "c", -0.2)]: panel(ax, L, x=x, y=1.0, ha="left")
    h = [Line2D([], [], marker="D", ls="", color=BLUE, mec="white", ms=5, label="Observed network"),
         Line2D([], [], marker="o", ls="", color=GREY, ms=3, label="200 null networks / permutations"),
         Line2D([], [], color=DARK, lw=1.4, label="Null mean ± SD")] + route_legend_handles(4.5)
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=6.3, columnspacing=0.9,
               handletextpad=0.25, bbox_to_anchor=(0.5, -0.01))
    save(fig, "fig08_topology.png")

# -------------------------
# Figure 10: gradient
# -------------------------
def fig_gradient():
    Q = pd.read_csv(PO / "modularity_null.csv"); S = pd.read_csv(RO / "stress_units.csv")
    G = pd.read_csv(PO / "gradient_tests.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.3), sharey=True)
    for ax, tv, lab in [(axs[0], "original", "a"), (axs[1], "corrected", "b")]:
        d = Q.merge(S[S.tu_version == tv][["unit", "median"]], on="unit"); d = d[d.unit.isin(CROSS)]
        for bn, col in BASIN_COL.items():
            s = d[d.unit.map(RIVER) == bn]
            ax.scatter(s["median"], s.delta_Q, s=12 + 1.6 * s.unit.map(NSITES), c=col, label=bn, alpha=0.85,
                       edgecolors="white", lw=0.6, zorder=3)
        g = G[(G.unit_set == "CROSS") & (G.tu_version == tv)]
        if len(g):
            ax.text(*((0.97, 0.97) if tv == "original" else (0.04, 0.5)),
                    f"Spearman ρ = {g.rho_dQ.iloc[0]:.2f}, p = {g.p_dQ.iloc[0]:.2f}\n"
                    f"n = {int(g.n_units.iloc[0])} non-overlapping units", transform=ax.transAxes, va="top",
                    ha="right" if tv == "original" else "left", fontsize=7, color="#404040",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_xscale("log"); clean(ax, "both")
        ax.set_xlabel(("Median ΣTU, TRIDENT EC10" if tv == "original" else "Median ΣTU, corrected") + " (log)")
        panel(ax, lab, x=-0.02, y=1.02)
    axs[0].set_ylabel("Excess modularity ΔQ")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=7, loc="lower center", ncol=5, markerscale=0.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, "fig09_gradient.png")

# -------------------------
# Figure S1: unit gallery
# -------------------------
def fig_gallery():
    fig = plt.figure(figsize=(7.2, 9.2))
    W, H = 0.235, 0.165
    for k, (u, L) in enumerate(zip(ORDER13, "abcdefghijklm")):
        r, c = divmod(k, 4)
        ax = fig.add_axes([0.01 + c * 0.25, 0.80 - r * 0.245, W, H])
        draw_disc_network(ax, u, L, title=label(u).replace("Basque Country basins", "Basque Country"), fs=0.62,
                          title_y=1.15)
    lg = fig.add_axes([0.27, 0.06, 0.70, 0.12]); lg.axis("off")
    lg.legend(handles=route_legend_handles(5), title="Emission route", loc="upper left", frameon=False, fontsize=7,
              title_fontsize=7.5, alignment="left", ncol=2)
    lg.text(0.45, 0.95, "Discs: Leiden communities (C1 = largest); grey bands: edges\nbetween communities "
                        "(wider = more edges); node size: degree.\nIsolated compounds are not drawn.",
            transform=lg.transAxes, fontsize=6.5, color="#4d4d4d", va="top", linespacing=1.35)
    save(fig, "figS1_unit_gallery.png")

# -------------------------
# Figure S3: detection check
# -------------------------
def fig_detection():
    D = pd.read_csv(PO / "detection_variants.csv"); D = D[D.unit.isin(ORDER13)]
    VAR = [("standard", "Standard (log$_{10}$, MDL/2 floor)", BLUE, "o"),
           ("kendall", "Kendall τ$_b$ (non-detect ties ignored)", "#EA6A3A", "s"),
           ("strict", "Only compounds detected in ≥ 30 % of sites", "#1AA67A", "D")]
    fig = plt.figure(figsize=(7.2, 3.7))
    axa = fig.add_axes([0.09, 0.24, 0.31, 0.70]); axb = fig.add_axes([0.58, 0.24, 0.27, 0.70])
    lim = 0
    for net, lab, col, mk in VAR[:2]:
        d = D[D.network == net]
        axa.scatter(d.rare_rare_pair_share, d.rare_rare_edge_share, s=16, marker=mk,
                    facecolor=col if net == "standard" else "white", edgecolor=col, lw=1, label=lab, zorder=3)
        lim = max(lim, d.rare_rare_pair_share.max(), d.rare_rare_edge_share.max())
    lim = min(1, lim * 1.08)
    axa.plot([0, lim], [0, lim], color=GREY, lw=0.8, zorder=1)
    s = D[D.network == "standard"].copy(); s["ex"] = s.rare_rare_edge_share - s.rare_rare_pair_share
    for r in s.nlargest(3, "ex").itertuples():
        axa.text(r.rare_rare_pair_share + 0.012, r.rare_rare_edge_share, label(r.unit, True), fontsize=6, va="center")
    axa.set_xlim(0, lim); axa.set_ylim(0, lim); clean(axa, "both")
    axa.set_xlabel("Share of compound pairs where both are rare\n(detected in < 30 % of sites)")
    axa.set_ylabel("Share of network edges between two rare compounds")
    axa.legend(fontsize=6.3, frameon=False, loc="lower right", handletextpad=0.2)
    lenses = [c.replace("ARI ", "") for c in D.columns if c.startswith("ARI ") and c != "ARI_vs_standard"]
    med = {l: D[D.network == "standard"][f"ARI {l}"].median() for l in lenses}
    lenses = sorted(lenses, key=lambda l: med[l])
    for i, l in enumerate(lenses):
        for k, (net, lab, col, mk) in enumerate(VAR):
            d = D[D.network == net].dropna(subset=[f"ARI {l}"])
            if not len(d): continue
            axb.scatter(d[f"ARI {l}"].median(), i + (k - 1) * 0.18, marker=mk, s=18, color=col, lw=0, zorder=3,
                        label=lab if i == 0 else None)
            axb.text(1.04 + 0.2 * k, i, f"{int(d[f'above {l}'].astype(bool).sum())}/{len(d)}", transform=axb.get_yaxis_transform(),
                     fontsize=6.2, color=col, va="center", ha="left")
    axb.text(1.04, len(lenses) - 0.2, "units above chance", transform=axb.get_yaxis_transform(), fontsize=6.3,
             style="italic", color="#4d4d4d", va="bottom")
    axb.set_yticks(range(len(lenses))); axb.set_yticklabels([LENS_LAB.get(l, l) for l in lenses], fontsize=7)
    axb.axvline(0, color="black", lw=0.7); clean(axb, "x"); axb.tick_params(axis="y", length=0)
    axb.set_ylim(-0.6, len(lenses) - 0.1)
    axb.set_xlabel(f"Median ARI between communities and lens\n(over {D.unit.nunique()} networks)")
    fig.legend(*axb.get_legend_handles_labels(), fontsize=6.5, frameon=False, loc="lower center", ncol=3,
               handletextpad=0.2, bbox_to_anchor=(0.5, -0.01))
    panel(axa, "a", x=-0.26, y=1.0, ha="left"); panel(axb, "b", x=-0.55, y=1.0, ha="left")
    save(fig, "figS3_detection_check.png")

# -------------------------
# Figure 8: source vs fate (first version)
# -------------------------
def fig_source_fate():
    # a: lens ARIs, b: source shuffled within fate, c: fate shuffled within routes
    ORANGE = "#EA6A3A"
    SRC = ["emission_route", "source", "use_group", "pathway"]
    FATE = ["hydrophobicity_logKow", "mobility_Koc", "persistence", "charge_at_pH7.5"]
    LAB = {"emission_route": "Emission route", "source": "Emission source", "use_group": "Use group",
           "pathway": "Pathway class", "hydrophobicity_logKow": "log K$_{ow}$ class",
           "mobility_Koc": "log K$_{oc}$ class", "persistence": "Persistence",
           "charge_at_pH7.5": "Charge at pH 7.5"}
    STRAT5 = [("hydrophobicity_logKow", "log K$_{ow}$"), ("mobility_Koc", "log K$_{oc}$"),
              ("persistence", "Persist-\nence"), ("charge_at_pH7.5", "Charge"),
              ("fate_combined", "All\nthree")]
    L = pd.read_csv(PO / "lens_tests.csv"); L = L[(L.partition == "reference") & L.unit.isin(ORDER13)]
    S = pd.read_csv(PO / "fate_stratified_tests.csv")
    S["lens"] = S["lens"].str.strip(); S["stratum"] = S["stratum"].str.strip()
    n = len(ORDER13)
    lenses = SRC + FATE
    ypos = {l: -(i + (1 if l in FATE else 0)) for i, l in enumerate(lenses)}
    rng = np.random.default_rng(3)

    fig = plt.figure(figsize=(10.0, 10.0 / 1.993))
    axa = fig.add_axes([0.155, 0.135, 0.345, 0.74])
    axb = fig.add_axes([0.63, 0.44, 0.345, 0.42]); axb.axis("off")
    axc = fig.add_axes([0.63, 0.065, 0.345, 0.24]); axc.axis("off")

    # a: lens ARIs over the 13 units
    for l in lenses:
        d = L[L.lens == l]; col = BLUE if l in SRC else ORANGE; y = ypos[l]
        jit = rng.uniform(-0.18, 0.18, len(d))
        ab = d.above.astype(bool).values
        axa.scatter(d.ARI[ab], y + jit[ab], s=16, color=col, lw=0.4, edgecolor="white", zorder=3)
        axa.scatter(d.ARI[~ab], y + jit[~ab], s=14, facecolor="white", edgecolor=col, lw=0.9, zorder=3)
        axa.plot([d.ARI.median()] * 2, [y - 0.32, y + 0.32], color="black", lw=1.8, zorder=4)
        axa.text(1.045, y, f"{int(ab.sum())}/{n}", transform=axa.get_yaxis_transform(),
                 fontsize=7, va="center", ha="left", color="#1a1a1a")
    axa.text(1.045, 1.0, "above\nchance", transform=axa.get_yaxis_transform(), fontsize=6.5,
             style="italic", color="#4d4d4d", va="bottom", ha="left")
    axa.axvline(0, color="#9a958d", lw=0.7, zorder=1)
    clean(axa, "x"); axa.tick_params(axis="y", length=0)
    axa.set_yticks([ypos[l] for l in lenses]); axa.set_yticklabels([LAB[l] for l in lenses])
    axa.set_xlabel(f"ARI, communities vs lens ({n} units)")
    axa.set_xlim(-0.03, 0.27); axa.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    for txt, y in [("Source and use", ypos[SRC[0]] + 0.7), ("Physicochemical fate", ypos[FATE[0]] + 0.7)]:
        axa.text(-0.38, y, txt, transform=axa.get_yaxis_transform(), fontweight="bold",
                 fontsize=8, ha="left", va="center")
    axa.set_ylim(ypos[FATE[-1]] - 0.6, 1.6); axa.spines["left"].set_visible(False)
    ha = [Line2D([], [], ls="", marker="o", ms=5, mfc="#A3A09A", mec="white", label="Above chance"),
          Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#A3A09A", mew=1.0, label="Not above chance"),
          Line2D([], [], color="black", lw=1.8, label="Median")]
    axa.legend(handles=ha, fontsize=6.5, frameon=False, ncol=3, loc="upper left",
               bbox_to_anchor=(-0.02, -0.10), handletextpad=0.3, columnspacing=1.0, borderaxespad=0)
    panel(axa, "a", x=-0.38, y=1.03, ha="left")

    # b, c: stratified shuffles as heat cells
    def cell_table(ax, rows, cols, counts, vmax, title, note=None, title_fs=8.5):
        ax.set_xlim(0, len(cols)); ax.set_ylim(0, len(rows) + 1.15)
        ax.text(0, len(rows) + 0.95, title, fontsize=title_fs, fontweight="bold", ha="left", va="top")
        for j, clab in enumerate(cols):
            ax.text(j + 0.5, len(rows) + 0.28, clab, fontsize=7, ha="center", va="center")
        for i, (rlab, _) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.text(-0.08, y + 0.5, rlab, fontsize=7.5, ha="right", va="center")
            for j in range(len(cols)):
                c = counts[i][j]
                frac = c / vmax
                face = SEQ(0.15 + 0.85 * frac) if c > 0 else "#F3F2EF"
                ax.add_patch(Rectangle((j + 0.03, y + 0.06), 0.94, 0.88, facecolor=face, edgecolor="white"))
                ax.text(j + 0.5, y + 0.5, f"{c}/{n}", fontsize=7, ha="center", va="center",
                        color="white" if frac > 0.55 else "#1a1a1a")
        if note:
            ax.text(0, -0.45, note, fontsize=6.5, style="italic", color="#4d4d4d", ha="left", va="top")

    rows_b = [(LAB[l], l) for l in SRC]
    cols_b = [clab for _, clab in STRAT5]
    counts_b = []
    for _, l in rows_b:
        row = []
        for strat, _ in STRAT5:
            s_ = S[(S.test == "source | fate") & (S.lens == l) & (S.stratum == strat)]
            row.append(int((s_.p_strat <= 0.05).sum()))
        counts_b.append(row)
    cell_table(axb, rows_b, cols_b, counts_b, vmax=13,
               title="Source lens, labels shuffled within fate classes",
               note=f"Cells: units with p ≤ 0.05 (of {n})")
    panel(axb, "b", x=-0.24, y=1.02, ha="left")

    rows_c = [("Fate lens", None)]
    cols_c = ["log K$_{ow}$", "log K$_{oc}$", "Persist-\nence", "Charge"]
    fate4 = ["hydrophobicity_logKow", "mobility_Koc", "persistence", "charge_at_pH7.5"]
    counts_c = [[]]
    tot = 0
    for l in fate4:
        s_ = S[(S.test == "fate | emission route") & (S.lens == l)]
        c = int((s_.p_strat <= 0.05).sum()); counts_c[0].append(c); tot += c
    cell_table(axc, rows_c, cols_c, counts_c, vmax=13, title_fs=8,
               title=f"Fate lens, labels shuffled within emission routes\n({tot} of {len(fate4) * n} tests with p ≤ 0.05)")
    panel(axc, "c", x=-0.24, y=1.06, ha="left")

    save(fig, "fig10_source_vs_fate.png")


# -------------------------
# Figure 11: mixture risk
# -------------------------
RISK = ROOT.parent / "mixture_risk" / "results"
RISK_FIG = ROOT.parent / "mixture_risk" / "figures"
BASIN_FILE = {"Danube": "Danube", "Elbe": "Elbe", "Rhine": "Rhine", "Tajo": "Tajo", "Basque Country": "Basque"}

def fig_risk():
    # share of basin sum-TU by route (a) and community (b), from mixture_risk/results/
    ER = pd.read_csv(RISK / "emission_route_share.csv")
    CT = pd.read_csv(RISK / "community_tu_share.csv")
    routes = ["wastewater", "urban runoff", "industrial/other", "agriculture"]
    fig = plt.figure(figsize=(7.2, 3.0))
    axa = fig.add_axes([0.135, 0.32, 0.345, 0.60])
    axb = fig.add_axes([0.625, 0.32, 0.345, 0.60])
    ys = np.arange(len(BASIN_ORDER))[::-1]

    for i, b in enumerate(BASIN_ORDER):                      # (a) by emission route
        d = ER[ER.basin == BASIN_FILE[b]].set_index("route").share_of_sumTU
        left = 0.0
        for r in routes:
            v = float(d.get(r, 0.0)) * 100
            axa.barh(ys[i], v, left=left, color=ROUTE_COL[r], height=0.62, edgecolor="white", lw=0.7)
            if v >= 9:
                axa.text(left + v / 2, ys[i], f"{v:.0f}", ha="center", va="center", fontsize=6.8,
                         color="white", fontweight="bold")
            left += v

    for i, b in enumerate(BASIN_ORDER):                      # (b) by community
        d = CT[CT.basin == BASIN_FILE[b]]
        com = d[d.community.str.match(r"^C\d+$")].sort_values("share_of_sumTU", ascending=False)
        left = 0.0
        for _, row in com.head(3).iterrows():
            v = row.share_of_sumTU * 100
            axb.barh(ys[i], v, left=left, color=ROUTE_COL.get(row.dominant_route_by_compounds, GREY),
                     height=0.62, edgecolor="white", lw=0.7)
            if v >= 9:
                axb.text(left + v / 2, ys[i], row.community, ha="center", va="center", fontsize=6.6,
                         color="white", fontweight="bold")
            left += v
        iso = d[d.community.str.startswith("isolated")].share_of_sumTU.sum() * 100
        axb.barh(ys[i], iso, left=left, color="#BFBAB2", height=0.62, edgecolor="white", lw=0.7)
        if iso >= 9:
            axb.text(left + iso / 2, ys[i], "iso", ha="center", va="center", fontsize=6.4, color="white")
        left += iso
        axb.barh(ys[i], max(0.0, 100 - left), left=left, color="#EDEBE7", height=0.62, edgecolor="white", lw=0.7)

    for ax, xlab in ((axa, "Share of basin \u2211TU (%)"), (axb, "Share of basin \u2211TU (%)")):
        ax.set_yticks(ys); ax.set_yticklabels(BASIN_ORDER); ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 100); ax.set_xlabel(xlab); clean(ax, "x"); ax.spines["left"].set_visible(False)
    panel(axa, "a", x=-0.38, y=1.04, ha="left"); panel(axb, "b", x=-0.38, y=1.04, ha="left")
    ha = [Line2D([], [], marker="s", ls="", color=ROUTE_COL[r], ms=6, label=ROUTE_LAB[r]) for r in routes]
    axa.legend(handles=ha, loc="upper left", bbox_to_anchor=(-0.38, -0.30), frameon=False, fontsize=6.6,
               ncol=4, handletextpad=0.3, columnspacing=1.1)
    hb = [Line2D([], [], marker="s", ls="", color="#BFBAB2", ms=6, label="Isolated compounds"),
          Line2D([], [], marker="s", ls="", color="#EDEBE7", ms=6, label="Remaining communities")]
    axb.legend(handles=hb, loc="upper left", bbox_to_anchor=(-0.38, -0.30), frameon=False, fontsize=6.6,
               ncol=2, handletextpad=0.3, columnspacing=1.1)
    save(fig, "fig14_risk_sources.png")

# -------------------------
# Thesis figure set
# -------------------------
THESIS_MAIN = [
    ("Figure_01_study_area.png",            FO / "fig01_study_area.png"),
    ("Figure_02_workflow.png",              IN / "fig02_workflow_canva.png"),   # made in Canva
    ("Figure_03_basin_networks.png",        FO / "fig02_basin_networks.png"),
    ("Figure_04_null_tests.png",            FO / "fig03_null_tests.png"),
    ("Figure_05_partition_agreement.png",   FO / "fig04_partition_agreement.png"),
    ("Figure_06_lens_heatmap.png",          FO / "fig05_lens_heatmap_basins.png"),
    ("Figure_07_community_composition.png", FO / "fig06_community_composition.png"),
    ("Figure_08_source_vs_fate.png",        FO / "fig10_source_vs_fate_v2.png"),  # from 05_fig_source_fate_v2.py
    ("Figure_09_topology.png",              FO / "fig08_topology.png"),
    ("Figure_10_gradient.png",              FO / "fig09_gradient.png"),
    ("Figure_11_risk_sources.png",          FO / "fig14_risk_sources.png"),
    ("Figure_12_removal_curves.png",        RISK_FIG / "fig12_removal_curves.png"),
]
THESIS_SI = [
    ("Figure_S01_unit_gallery.png",         FO / "figS1_unit_gallery.png"),
    ("Figure_S02_lens_heatmap_all_units.png", FO / "figS2_lens_heatmap_all_units.png"),
    ("Figure_S03_detection_check.png",      FO / "figS3_detection_check.png"),
    ("Figure_S04_covariate_adjustment.png", FO / "figS4_covariate_adjustment.png"),
    ("Figure_S05_optimiser_agreement.png",  FO / "figS5_optimiser_agreement.png"),
    ("Figure_S06_robustness_matrix.png",    FO / "figS6_robustness_matrix.png"),
    ("Figure_S07_degree_by_route.png",      FO / "figS7_degree_by_route.png"),
    ("Figure_S08_ari_ceiling.png",          FO / "fig11_ari_ceiling.png"),
    ("Figure_S09_lenses_Elbe.png",          FO / "all_lenses_Elbe.png"),
    ("Figure_S10_lenses_Rhine.png",         FO / "all_lenses_Rhine.png"),
    ("Figure_S11_lenses_Danube.png",        FO / "all_lenses_Danube.png"),
    ("Figure_S12_risk_by_moa.png",          RISK_FIG / "extension_moa.png"),
    ("Figure_S13_risk_parents_tps.png",     RISK_FIG / "extension_tp_risk.png"),
    ("Figure_S14_risk_by_taxon.png",        RISK_FIG / "extension_taxon.png"),
    ("Figure_S15_quality_filter.png",       RISK_FIG / "extension_quality_filter.png"),
]

def fig_thesis():
    import shutil
    out = ROOT / "outputs" / "figures_thesis"; out.mkdir(parents=True, exist_ok=True)
    lines = ["# Thesis figure set", "",
             "Built by `python 03_figures.py --only thesis`. Figure 2 is the Canva workflow image from inputs/.", "",
             "| File | Source |", "| --- | --- |"]
    missing = []
    for group in (THESIS_MAIN, THESIS_SI):
        for name, src in group:
            if src.exists():
                shutil.copyfile(src, out / name)
                lines.append(f"| {name} | {src.relative_to(ROOT.parent)} |")
            else:
                missing.append(name); lines.append(f"| {name} | MISSING: {src.relative_to(ROOT.parent)} |")
        lines.append("")
    (out / "README.md").write_text("\n".join(lines), encoding="utf8")
    print(f"  thesis set -> {out}  ({len(THESIS_MAIN) + len(THESIS_SI) - len(missing)} files"
          + (f", missing {missing}" if missing else "") + ")", flush=True)


# -------------------------
# Run
# -------------------------
FIGS = dict(sourcefate=fig_source_fate,map=fig_map, networks=fig_networks, nulls=fig_nulls, agreement=fig_agreement, lenses=fig_lenses,
            composition=fig_composition, robustness=fig_robustness, topology=fig_topology, gradient=fig_gradient,
            gallery=fig_gallery, lenses_all=fig_lenses_all, detection=fig_detection,
            risk=fig_risk, thesis=fig_thesis)
if __name__ == "__main__":
    print(f"[figures] -> {FO}", flush=True)
    for name in ONLY:
        try:
            FIGS[name]()
        except FileNotFoundError as e:
            print(f"  skipped {name}: missing {Path(e.filename).name}", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"  FAILED {name}: {e}", flush=True)
