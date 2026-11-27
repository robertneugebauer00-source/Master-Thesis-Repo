"""fate_by_source.py - fate lenses and continuous properties shuffled within each of the four
source/use lenses (Figure 8c). 1000 permutations, all 13 units. Run after 02_analyses.py."""
import sys; sys.argv = ["x"]
import importlib.util, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("A", "02_analyses.py"); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
def codes(x): return pd.factorize(np.asarray(x, dtype=object))[0]
def ari(a, b):
    a = codes(a); b = codes(b); n = len(a)
    ct = np.zeros((a.max()+1, b.max()+1)); np.add.at(ct, (a, b), 1)
    c2 = lambda x: (x*(x-1)/2).sum()
    s = c2(ct); sa = c2(ct.sum(1)); sb = c2(ct.sum(0)); e = sa*sb/(n*(n-1)/2); m = (sa+sb)/2
    return 0.0 if m == e else (s-e)/(m-e)
L = A.lens_table().copy(); D = A.physchem(); B = 1000; rows = []; crows = []
for u in A.ALL:
    rng = np.random.default_rng(20261107 + A.ALL.index(u)); p = A.partition(u)
    def within(lab, st):
        out = np.array(lab, dtype=object).copy()
        for s in pd.unique(st):
            i = np.where(st == s)[0]; out[i] = rng.permutation(out[i])
        return out
    for f in A.FATE4:
        for s in A.SOURCE4:
            lab = L[f].reindex(p.index); st = L[s].reindex(p.index); m = lab.notna() & st.notna()
            if m.sum() < 10 or lab[m].nunique() < 2: continue
            pp, ll, ss = p[m].to_numpy(), lab[m].to_numpy(object), st[m].to_numpy(object)
            obs = ari(pp, ll); ns = np.array([ari(pp, within(ll, ss)) for _ in range(B)])
            rows.append(dict(unit=u, fate_lens=f, stratum=s, n=int(m.sum()), ARI=obs, null_mean=ns.mean(), q95=np.quantile(ns, .95), p=A.mc_p_upper(ns, obs)))
    for prop in ["logKow_crippen", "TPSA", "MW"]:
        for s in A.SOURCE4:
            x = D[prop].reindex(p.index); st = L[s].reindex(p.index); m = x.notna() & st.notna()
            pp, xx, ss = p[m].to_numpy(), x[m].to_numpy(float), st[m].to_numpy(object)
            def eta2(v): g = pd.Series(v).groupby(pp).transform("mean").to_numpy(); return 1 - ((v-g)**2).sum()/((v-v.mean())**2).sum()
            obs = eta2(xx); ns = np.array([eta2(within(xx, ss).astype(float)) for _ in range(B)])
            crows.append(dict(unit=u, property=prop, stratum=s, n=int(m.sum()), eta2=obs, null_mean=ns.mean(), p=A.mc_p_upper(ns, obs)))
    print(u, flush=True)
pd.DataFrame(rows).to_csv("outputs/python/fate_by_source_strata.csv", index=False)
pd.DataFrame(crows).to_csv("outputs/python/fate_continuous_by_source_strata.csv", index=False)
