"""compare_lens_tables.py - compare a rebuilt lens table (02_analyses.py --steps lenses) with the
frozen inputs/lens_table.csv, lens by lens. Differences can only come from newer CompTox or
PubChem exports."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
frozen = pd.read_csv(ROOT / "inputs" / "lens_table.csv", index_col="compound")
rebuilt = pd.read_csv(ROOT / "outputs" / "python" / "lens_table.csv", index_col="compound")
frozen.index = frozen.index.astype(str); rebuilt.index = rebuilt.index.astype(str)

missing = sorted(set(frozen.columns) - set(rebuilt.columns))
if missing:
    print("lenses missing from the rebuilt table:", ", ".join(missing))
common = [c for c in frozen.columns if c in rebuilt.columns]
idx = frozen.index.intersection(rebuilt.index)
print(f"{len(idx)} compounds, {len(common)} lenses compared\n")

total = 0
for c in common:
    a = frozen.loc[idx, c].astype(object).where(frozen.loc[idx, c].notna(), "NA").astype(str)
    b = rebuilt.loc[idx, c].astype(object).where(rebuilt.loc[idx, c].notna(), "NA").astype(str)
    diff = a != b
    if c == "structure_cluster":
        # cluster numbers are arbitrary labels: compare the grouping, not the names
        from sklearn.metrics import adjusted_rand_score
        ok = (a != "NA") & (b != "NA")
        ari = adjusted_rand_score(a[ok], b[ok]) if ok.any() else float("nan")
        print(f"{c:28s} grouping ARI frozen vs rebuilt = {ari:.3f}")
        continue
    total += int(diff.sum())
    print(f"{c:28s} {int(diff.sum()):3d} compounds differ")
    for cpd in idx[diff.to_numpy()][:10]:
        print(f"    {cpd}: {a[cpd]}  ->  {b[cpd]}")
print("\nidentical" if total == 0 else f"\n{total} label differences in total")
