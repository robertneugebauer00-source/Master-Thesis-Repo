"""05_fig_source_fate_v2.py - Figure 8. Same as fig_source_fate in 03_figures.py, but panel c is the
full 4 x 4 grid from fate_by_source.py (emission-route column from fate_stratified_tests.csv)."""
import sys; sys.argv = ["x"]
import importlib.util, re
spec = importlib.util.spec_from_file_location("F", "03_figures.py"); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
src = open("03_figures.py", encoding="utf8").read()
fn = src[src.index("def fig_source_fate():"):src.index('    save(fig, "fig10_source_vs_fate.png")')]
# layout: taller figure, panel b and c same size
fn = fn.replace("fig = plt.figure(figsize=(10.0, 10.0 / 1.993))", "fig = plt.figure(figsize=(10.0, 6.4))")
fn = fn.replace("axa = fig.add_axes([0.155, 0.135, 0.345, 0.74])", "axa = fig.add_axes([0.155, 0.12, 0.345, 0.79])")
fn = fn.replace("axb = fig.add_axes([0.63, 0.44, 0.345, 0.42])", "axb = fig.add_axes([0.63, 0.55, 0.345, 0.37])")
fn = fn.replace("axc = fig.add_axes([0.63, 0.065, 0.345, 0.24])", "axc = fig.add_axes([0.63, 0.08, 0.345, 0.37])")
old_c = fn[fn.index("    rows_c = "):]
new_c = '''    import pandas as _pd
    N2 = _pd.read_csv(PO / "fate_by_source_strata.csv")
    STRC = [("emission_route", "Emission\\nroute"), ("source", "Emission\\nsource"), ("use_group", "Use\\ngroup"), ("pathway", "Pathway\\nclass")]
    rows_c = [(LAB[f], f) for f in FATE]
    counts_c = []; tot = 0
    for _, f in rows_c:
        row = []
        for st, _ in STRC:
            if st == "emission_route":
                s_ = S[(S.test == "fate | emission route") & (S.lens == f)]; c = int((s_.p_strat <= 0.05).sum())
            else:
                s_ = N2[(N2.fate_lens == f) & (N2.stratum == st)]; c = int((s_.p <= 0.05).sum())
            row.append(c); tot += c
        counts_c.append(row)
    cell_table(axc, rows_c, [c for _, c in STRC], counts_c, vmax=13,
               title="Fate lens, labels shuffled within source/use classes",
               note=f"Cells: units with p ≤ 0.05 (of {n}); {tot} of {len(FATE) * len(STRC) * n} tests, ~{0.05 * len(FATE) * len(STRC) * n:.0f} expected by chance")
    panel(axc, "c", x=-0.24, y=1.02, ha="left")
'''
fn = fn.replace(old_c, new_c) + '    save(fig, "fig10_source_vs_fate_v2.png")\n'
fn = fn.replace("def fig_source_fate():", "def fig_source_fate_v2():")
g = vars(F); exec(fn, g); g["fig_source_fate_v2"]()
