"""06_fig_degree_by_route.py - Figure S7, node degree by emission route in the five basins.
Reads outputs/python/node_roles_basins.csv (02_analyses.py, step topology)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parent
PO = ROOT / "outputs" / "python"
FO = ROOT / "outputs" / "figures"
FO.mkdir(parents=True, exist_ok=True)

# same style and colours as 03_figures.py
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.linewidth": 0.8,
                     "savefig.dpi": 400, "figure.dpi": 100})
GRID, DARK = "#E3E1DC", "#4A4A4A"
ROUTES = ["wastewater", "agriculture", "industrial/other", "urban runoff"]
ROUTE_COL = {"wastewater": "#2B6FD6", "agriculture": "#1AA67A", "industrial/other": "#EA6A3A", "urban runoff": "#4A4A4A"}
ROUTE_LAB = {"wastewater": "Wastewater", "agriculture": "Agriculture", "industrial/other": "Industrial/other",
             "urban runoff": "Urban runoff"}
BASINS = ["Danube", "Elbe", "Rhine", "Tajo", "Basque Country"]


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


def main():
    d = pd.read_csv(PO / "node_roles_basins.csv")
    d = d[d.emission_route.isin(ROUTES)]
    rng = np.random.default_rng(42)                      # horizontal jitter only
    fig, ax = plt.subplots(figsize=(8.64, 3.48))
    width, step = 0.16, 0.22                             # point spread, offset between routes
    ymax = d.degree.max()
    for i, b in enumerate(BASINS):
        g = d[d.basin == b]
        groups = [g.degree[g.emission_route == r].values for r in ROUTES]
        H, p = kruskal(*[x for x in groups if len(x)])
        for j, (r, y) in enumerate(zip(ROUTES, groups)):
            if not len(y):
                continue
            x0 = i + (j - 1.5) * step
            x = x0 + rng.uniform(-width / 4, width / 4, len(y))
            ax.scatter(x, y, s=9, color=ROUTE_COL[r], alpha=0.8, lw=0,
                       marker="D" if r == "urban runoff" else "o", zorder=3)
            ax.plot([x0 - width / 2, x0 + width / 2], [np.median(y)] * 2, color="black", lw=2, zorder=4)
        ax.text(i, ymax * 1.18, f"H = {H:.1f}\n{fmt_p(p)}", ha="center", va="center", fontsize=8.5, color=DARK)
        if i:
            ax.axvline(i - 0.5, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks(range(len(BASINS)), BASINS)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(BASINS) - 0.5)
    ax.set_ylim(0, ymax * 1.3)
    ax.set_ylabel("Node degree")
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], marker="D" if r == "urban runoff" else "o", ls="", color=ROUTE_COL[r], ms=5,
                      label=ROUTE_LAB[r]) for r in ROUTES]
    handles.append(Line2D([], [], color="black", lw=2, label="Median"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5, frameon=False)
    fig.tight_layout()
    fig.savefig(FO / "figS7_degree_by_route.png", dpi=400, facecolor="white")
    plt.close(fig)
    print("  wrote figS7_degree_by_route.png", flush=True)


if __name__ == "__main__":
    main()
