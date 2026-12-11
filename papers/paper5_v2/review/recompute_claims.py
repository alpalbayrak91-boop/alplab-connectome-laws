#!/usr/bin/env python3
"""Referee re-derivation, step 2: recompute the central claims of Paper 5 from the tables
built from raw CATMAID data by build_tables_from_raw.py, and run the null models the
original analysis lacked.

Written from scratch for the review (no code imported or copied from the pipeline).
Output: review/recompute_results.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

CACHE = Path("/var/tmp/paper5_review_cache")
OUT = Path(__file__).resolve().parent / "recompute_results.json"
RNG = np.random.default_rng(777)
EQ = math.log2(10 / 9)


def pairwise(k):
    return np.triu_indices(k, 1)


def connection_table(ct, nr):
    ct = ct.sort_values(["pre", "post", "cid"]).reset_index(drop=True)
    pre = ct.pre.to_numpy(); post = ct.post.to_numpy()
    brk = np.flatnonzero((pre[1:] != pre[:-1]) | (post[1:] != post[:-1])) + 1
    st = np.r_[0, brk]; en = np.r_[brk, len(ct)]
    xyz = ct[["cx", "cy", "cz"]].to_numpy()
    Lp = ct.L_pre.to_numpy(); Lq = ct.L_post.to_numpy()
    Ep = ct.E_pre.to_numpy(); Eq = ct.E_post.to_numpy()
    Lsp = ct.L_pre_split.to_numpy(); beyond = ct.pre_beyond_split.to_numpy()
    soma = nr.set_index("skid")[["soma_x", "soma_y", "soma_z"]]
    soma_xyz = {int(k): v for k, v in zip(soma.index, soma.to_numpy())}
    rows = []
    for a, b in zip(st, en):
        k = b - a
        if k < 2:
            continue
        i, j = pairwise(k)
        X = xyz[a:b]
        de = np.linalg.norm(X[i] - X[j], axis=1)
        lp, lq = Lp[a:b], Lq[a:b]
        r = {"pre": int(pre[a]), "post": int(post[a]), "k": k,
             "DE": float(np.median(de)), "DLpre": float(np.median(np.abs(lp[i] - lp[j]))),
             "DLpost": float(np.median(np.abs(lq[i] - lq[j]))), "meanLpre": float(lp.mean())}
        if np.all(np.isfinite(Lsp[a:b])):
            r["DLpre_split"] = float(np.median(np.abs(Lsp[a:b][i] - Lsp[a:b][j])))
            r["all_beyond_split"] = bool(np.all(beyond[a:b]))
        else:
            r["DLpre_split"] = np.nan
            r["all_beyond_split"] = False
        if k >= 4:
            vp, vq = lp.var(ddof=1), lq.var(ddof=1)
            c = np.cov(lp, lq, ddof=1)[0, 1]
            r.update(varLpre=vp, varLpost=vq, covL=c, varSum=np.var(lp + lq, ddof=1))
            r["rL"] = c / math.sqrt(vp * vq) if vp > 0 and vq > 0 else np.nan
            ep, eq = Ep[a:b], Eq[a:b]
            r["rE"] = float(np.corrcoef(ep, eq)[0, 1]) if ep.std() > 0 and eq.std() > 0 else np.nan
            # permutation null: shuffle L_post within the connection (n-matched independence null)
            if vp > 0 and vq > 0:
                perm_abs = []
                for _ in range(50):
                    perm_abs.append(abs(np.corrcoef(lp, RNG.permutation(lq))[0, 1]))
                r["null_frac_absr_gt08"] = float(np.mean(np.array(perm_abs) > 0.8))
            # geometry: linearity of the contact cloud, and soma directions
            Xc = X - X.mean(0)
            ev = np.linalg.eigvalsh(Xc.T @ Xc)
            r["linearity"] = float(ev[-1] / ev.sum()) if ev.sum() > 0 else np.nan
            sp, sq = soma_xyz.get(int(pre[a])), soma_xyz.get(int(post[a]))
            u = sp - X.mean(0); v = sq - X.mean(0)
            # project soma directions on the principal axis of the contact cloud
            w, V = np.linalg.eigh(Xc.T @ Xc)
            ax = V[:, -1]
            r["cos_soma"] = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
            r["axis_sign"] = float(np.sign(u @ ax) * np.sign(v @ ax))
        rows.append(r)
    return pd.DataFrame(rows)


def ols_cluster(y, X, groups):
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return m


def within_arbor(ct, soma_set, mode, rng):
    bins = np.geomspace(1, 100, 21)
    res_w = []; res_w_norm = []; de_gap = []
    if mode == "pre":
        g = ct.groupby("pre")
    else:
        g = ct.groupby("post")
    for nid, d in g:
        if nid not in soma_set:
            continue
        if mode == "pre":
            tb = d.groupby("cid").agg(x=("cx", "first"), y=("cy", "first"), z=("cz", "first"), L=("L_pre", "first"))
            M = len(tb)
            if M < 4 or d.post.nunique() < 2:
                continue
            cidx = {c: n for n, c in enumerate(tb.index)}
            pidx = {p: n for n, p in enumerate(d.post.unique())}
            inc = np.zeros((M, len(pidx)), dtype=np.float32)
            inc[[cidx[c] for c in d.cid], [pidx[p] for p in d.post]] = 1
            share = (inc @ inc.T) > 0
            X = tb[["x", "y", "z"]].to_numpy(); L = tb.L.to_numpy()
            i, j = pairwise(M)
            sib = share[i, j]
        else:
            M = len(d)
            if M < 4 or d.pre.nunique() < 2:
                continue
            X = d[["cx", "cy", "cz"]].to_numpy(); L = d.L_post.to_numpy(); src = d.pre.to_numpy()
            i, j = pairwise(M)
            sib = src[i] == src[j]
        de = np.linalg.norm(X[i] - X[j], axis=1)
        dl = np.abs(L[i] - L[j])
        b = np.digitize(de, bins) - 1
        ok = (b >= 0) & (b < 20)
        b, de, dl, sib = b[ok], de[ok], dl[ok], sib[ok]
        lr, wt, lrn = [], [], []
        gaps = []
        for q in np.unique(b):
            m = b == q
            s, n = dl[m & sib], dl[m & ~sib]
            if len(s) and len(n):
                ms, mn = np.median(s), np.median(n)
                if ms > 1e-9 and mn > 1e-9:
                    lr.append(math.log2(ms / mn)); wt.append(len(s))
                    # same comparison after dividing each |dL| by its own 3D separation
                    lrn.append(math.log2(np.median(s / de[m & sib]) / np.median(n / de[m & ~sib])))
                    gaps.append(math.log2(np.median(de[m & sib]) / np.median(de[m & ~sib])))
        if sum(wt) >= 10:
            w = np.array(wt, float)
            res_w.append(float(np.dot(w, lr) / w.sum()))
            res_w_norm.append(float(np.dot(w, lrn) / w.sum()))
            de_gap.append(float(np.dot(w, gaps) / w.sum()))
    a = np.array(res_w); an = np.array(res_w_norm); ag = np.array(de_gap)
    N = len(a)

    def summ(x):
        mu, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
        t_lo, t_hi = (mu + EQ) / se, (EQ - mu) / se
        p_tost = max(stats.t.sf(t_lo, len(x) - 1), stats.t.sf(t_hi, len(x) - 1))
        boot = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)])
        return {"n_neurons": int(len(x)), "geomean_ratio": 2 ** mu,
                "ci95": [2 ** np.percentile(boot, 2.5), 2 ** np.percentile(boot, 97.5)],
                "median_ratio": 2 ** float(np.median(x)), "t_tost_lower": t_lo, "t_tost_upper": t_hi,
                "p_tost": p_tost, "t_vs_1": mu / se, "frac_neurons_outside_10pct": float(np.mean(np.abs(x) > EQ))}
    return {"raw": summ(a), "normalised_by_DE": summ(an),
            "median_DE_gap_sib_vs_nonsib_ratio": 2 ** float(ag.mean())}


def main():
    nr = pd.read_parquet(CACHE / "neurons.parquet")
    ct = pd.read_parquet(CACHE / "contacts.parquet")
    bs = json.loads((CACHE / "build_stats.json").read_text())
    out = {"build": bs}
    soma_set = set(nr.skid[nr.has_soma])
    cls = dict(zip(nr.skid, nr.cls)); side = dict(zip(nr.skid, nr.side))
    out["n_no_soma_by_class"] = nr[~nr.has_soma].cls.value_counts().to_dict()
    out["n_accessory"] = int(nr.accessory.sum())

    conn_path = CACHE / "connections.parquet"
    if conn_path.exists():
        cn = pd.read_parquet(conn_path)
    else:
        cn = connection_table(ct, nr)
        cn.to_parquet(conn_path, index=False)
    cn["pre_soma"] = cn.pre.isin(soma_set); cn["post_soma"] = cn.post.isin(soma_set)
    cn["cls"] = cn.pre.map(cls)
    out["counts"] = {"n_multi": int(len(cn)), "n_k_ge_4": int((cn.k >= 4).sum()),
                     "n_zero_DE_after_dedup": int((cn.DE == 0).sum()), "n_DLpre_below_1e-6": int(((cn.DLpre > 0) & (cn.DLpre <= 1e-6)).sum()),
                     "median_DLpre_pre_soma": float(cn[cn.pre_soma].DLpre.median()),
                     "median_DLpost_post_soma": float(cn[cn.post_soma].DLpost.median()),
                     "median_DE_pre_soma": float(cn[cn.pre_soma].DE.median())}
    # zero 3D spread before deduplication
    lr = pd.read_parquet(CACHE / "links_raw.parquet")
    zero = 0
    for (p, q), d in lr.groupby(["pre", "post"]):
        if len(d) >= 2:
            X = d[["cx", "cy", "cz"]].to_numpy()
            i, j = pairwise(len(X))
            if np.median(np.linalg.norm(X[i] - X[j], axis=1)) == 0:
                zero += 1
    out["counts"]["n_zero_DE_before_dedup"] = zero

    # trunk identity: D_L from soma vs from axon split, all contacts beyond the split
    pure = cn[cn.all_beyond_split & np.isfinite(cn.DLpre_split)]
    out["trunk_identity"] = {"n": int(len(pure)), "max_abs_diff_um": float(np.max(np.abs(pure.DLpre - pure.DLpre_split)))}

    # ---------------- H1 ----------------
    EPS = 1e-6  # treat |dL| or distances below 1e-6 um (floating-point noise) as zero
    h = cn[cn.pre_soma & ~cn.cls.isin(["none", "multi"]) & (cn.DLpre > EPS) & (cn.DE > EPS) & (cn.meanLpre > EPS)].copy()
    nper = h.groupby("cls").pre.nunique()
    keep = sorted(nper[nper >= 10].index)
    h = h[h.cls.isin(keep)].reset_index(drop=True)
    y = np.log2(h.DLpre.to_numpy())
    D = pd.get_dummies(h.cls, drop_first=True, dtype=float)
    cov = pd.DataFrame({"lDE": np.log2(h.DE), "lk": np.log2(h.k), "lL": np.log2(h.meanLpre)})
    grp = h.pre.to_numpy()
    m0 = ols_cluster(y, sm.add_constant(D), grp)
    m1 = ols_cluster(y, sm.add_constant(pd.concat([D, cov[["lk", "lL"]]], axis=1)), grp)
    mn = ols_cluster(y, sm.add_constant(cov), grp)
    m2 = ols_cluster(y, sm.add_constant(pd.concat([D, cov], axis=1)), grp)
    mde = ols_cluster(y, sm.add_constant(cov[["lDE"]]), grp)
    tort = np.log2(h.DLpre / h.DE)
    mt = ols_cluster(tort.to_numpy(), sm.add_constant(D), grp)
    per_cell = h.groupby(["cls", "pre"]).agg(dl=("DLpre", "median"), de=("DE", "median")).reset_index()
    tab = per_cell.groupby("cls").agg(neurons=("pre", "size"), med_dl=("dl", "median"), med_de=("de", "median")).reset_index()
    tab["med_tort"] = per_cell.assign(t=per_cell.dl / per_cell.de).groupby("cls").t.median().values
    tab["connections"] = h.groupby("cls").size().reindex(tab.cls).values
    out["H1"] = {"n_conn": int(len(h)), "n_neurons": int(h.pre.nunique()), "n_classes": len(keep),
                 "r2_class": m0.rsquared, "r2_class_k_L": m1.rsquared, "r2_DE_k_L": mn.rsquared,
                 "r2_full": m2.rsquared, "r2_DE_only": mde.rsquared,
                 "delta_r2_class_given_DE": m2.rsquared - mn.rsquared,
                 "collapse_pct": 100 * (1 - (m2.rsquared - mn.rsquared) / m0.rsquared),
                 "beta_lDE_full": float(m2.params["lDE"]), "ci_lDE_full": list(map(float, m2.conf_int().loc["lDE"])),
                 "beta_lDE_no_class": float(mn.params["lDE"]), "ci_lDE_no_class": list(map(float, mn.conf_int().loc["lDE"])),
                 "beta_lDE_only": float(mde.params["lDE"]),
                 "r2_class_on_log2_tortuosity": mt.rsquared,
                 "median_log2_tortuosity_all": float(np.median(tort)),
                 "frac_DL_gt_DE": float(np.mean(h.DLpre > h.DE)),
                 "class_table": tab.round(3).to_dict(orient="records")}
    # residual class effects (octaves) in the full model
    ce = [0.0] + [float(m2.params[c]) for c in D.columns]
    ce0 = [0.0] + [float(m0.params[c]) for c in D.columns]
    out["H1"]["class_effect_range_oct_unadj"] = max(ce0) - min(ce0)
    out["H1"]["class_effect_range_oct_adj"] = max(ce) - min(ce)
    # k=2 subset: DL is a single |dL|, DE a single distance
    h2 = h[h.k == 2]
    out["H1"]["k2_subset"] = {"n": int(len(h2)), "frac_DL_le_DE": float(np.mean(h2.DLpre <= h2.DE))}
    # sensitivity: exclude the 50 accessory neurons not in 'mw brain and inputs'
    acc = set(nr.skid[nr.accessory])
    hs = h[~h.pre.isin(acc) & ~h.post.isin(acc)]
    ys = np.log2(hs.DLpre.to_numpy())
    Ds = pd.get_dummies(hs.cls, drop_first=True, dtype=float)
    cvs = pd.DataFrame({"lDE": np.log2(hs.DE), "lk": np.log2(hs.k), "lL": np.log2(hs.meanLpre)})
    m0s = sm.OLS(ys, sm.add_constant(Ds)).fit(); mns = sm.OLS(ys, sm.add_constant(cvs)).fit()
    m2s = sm.OLS(ys, sm.add_constant(pd.concat([Ds, cvs], axis=1))).fit()
    out["H1"]["sens_excluding_accessory"] = {"n": int(len(hs)), "beta": float(m2s.params["lDE"]), "r2_class": m0s.rsquared,
                                             "r2_DE_k_L": mns.rsquared, "r2_full": m2s.rsquared}
    print("H1 done", flush=True)

    # ---------------- H2/H3 ----------------
    rng = np.random.default_rng(11)
    out["H2_pre"] = within_arbor(ct, soma_set, "pre", rng)
    print("H2 done", flush=True)
    out["H3_post"] = within_arbor(ct, soma_set, "post", rng)
    print("H3 done", flush=True)

    # ---------------- H4 ----------------
    q = cn[(cn.k >= 4) & cn.pre_soma & cn.post_soma & ((cn.varLpre + cn.varLpost) > 1e-9) & (cn.varSum > 1e-9)].copy()
    q["rho_cov"] = 2 * q.covL / (q.varLpre + q.varLpost)
    q["side_pre"] = q.pre.map(side); q["side_post"] = q.post.map(side)
    lat = np.where(q.side_pre.isin(["L", "R"]) & q.side_post.isin(["L", "R"]),
                   np.where(q.side_pre == q.side_post, "ipsi", "contra"), "unknown")
    q["lat"] = lat
    v = q.dropna(subset=["rL"])
    obs = float(np.mean(np.abs(v.rL) > 0.8))
    null = float(v.null_frac_absr_gt08.mean())
    kd = v.k.value_counts().sort_index()
    # analytic null for independent normal data: P(|r|>0.8 | n)
    def p_abs_r(n, r0=0.8):
        tval = r0 * math.sqrt((n - 2) / (1 - r0 ** 2))
        return 2 * stats.t.sf(tval, n - 2)
    analytic = float(np.mean([p_abs_r(k) for k in v.k]))
    vE = v.dropna(subset=["rE"])
    out["H4"] = {
        "n_conn": int(len(q)), "n_pre_neurons": int(q.pre.nunique()),
        "mean_rho_cov": float(q.rho_cov.mean()),
        "frac_k4": float(np.mean(v.k == 4)), "frac_k_le_6": float(np.mean(v.k <= 6)), "median_k": float(v.k.median()),
        "frac_absr_gt08_observed": obs, "frac_absr_gt08_perm_null": null, "frac_absr_gt08_analytic_null": analytic,
        "frac_r_gt08": float(np.mean(v.rL > 0.8)), "frac_r_lt_m08": float(np.mean(v.rL < -0.8)),
        "frac_absrE_gt08": float(np.mean(np.abs(vE.rE) > 0.8)),
        "sign_agreement_rL_rE": float(np.mean(np.sign(vE.rL) == np.sign(vE.rE))),
        "corr_rL_rE": float(np.corrcoef(vE.rL, vE.rE)[0, 1]),
        "median_linearity": float(v.linearity.median()),
        "frac_absr_gt08_by_linearity_tercile": {},
        "hist_rL": np.histogram(v.rL, bins=[-1, -0.8, -0.5, 0, 0.5, 0.8, 1])[0].tolist(),
        "hist_perm_null_expected_absgt08_by_k": {int(kk): float(v[v.k == kk].null_frac_absr_gt08.mean()) for kk in kd.index[:6]},
        "obs_absgt08_by_k": {int(kk): float(np.mean(np.abs(v[v.k == kk].rL) > 0.8)) for kk in kd.index[:6]},
    }
    terc = pd.qcut(v.linearity, 3, labels=["low", "mid", "high"])
    for lab in ["low", "mid", "high"]:
        s = v[terc == lab]
        out["H4"]["frac_absr_gt08_by_linearity_tercile"][lab] = {"obs": float(np.mean(np.abs(s.rL) > 0.8)), "null": float(s.null_frac_absr_gt08.mean())}
    for L_ in ["ipsi", "contra"]:
        s = q[q.lat == L_]; sv = s.dropna(subset=["rL"]); sE = s.dropna(subset=["rE"])
        out["H4"][L_] = {"n": int(len(s)), "mean_rho_cov": float(s.rho_cov.mean()), "mean_rL": float(sv.rL.mean()),
                         "mean_rE": float(sE.rE.mean()), "frac_soma_same_side_of_axis": float(np.mean(s.axis_sign > 0)),
                         "mean_cos_soma": float(s.cos_soma.mean())}
    # does laterality matter once the soma geometry is known?
    vv = v.dropna(subset=["rE"]).copy()
    vv["contra"] = (vv.lat == "contra").astype(float)
    vv = vv[vv.lat != "unknown"]
    ma = ols_cluster(vv.rho_cov.to_numpy(), sm.add_constant(vv[["contra"]]), vv.pre.to_numpy())
    mb = ols_cluster(vv.rho_cov.to_numpy(), sm.add_constant(vv[["contra", "rE"]]), vv.pre.to_numpy())
    mc = ols_cluster(vv.rho_cov.to_numpy(), sm.add_constant(vv[["contra", "axis_sign"]]), vv.pre.to_numpy())
    out["H4"]["contra_effect_on_rho_cov"] = {"unadjusted": float(ma.params["contra"]), "t_unadj": float(ma.tvalues["contra"]),
                                             "adjusted_for_rE": float(mb.params["contra"]), "t_adj_rE": float(mb.tvalues["contra"]),
                                             "coef_rE": float(mb.params["rE"]), "r2_rE_model": mb.rsquared, "r2_contra_only": ma.rsquared,
                                             "adjusted_for_axis_sign": float(mc.params["contra"]), "t_adj_axis": float(mc.tvalues["contra"]),
                                             "coef_axis_sign": float(mc.params["axis_sign"])}
    print("H4 done", flush=True)

    # ---------------- H5 ----------------
    base = cn[(cn.DLpre > EPS) & (cn.DE > EPS)]
    per = base.groupby("pre").agg(dl=("DLpre", "median"), de=("DE", "median"))
    per["ldl"] = np.log2(per.dl); per["lde"] = np.log2(per.de); per["ltort"] = np.log2(per.dl / per.de)
    # residual of log D_L after neuron-level log D_E (across all neurons)
    bfit = np.polyfit(per.lde, per.ldl, 1)
    per["resid"] = per.ldl - np.polyval(bfit, per.lde)
    pairs = []
    seen = set()
    for sk, p, s_, c_ in zip(nr.skid, nr.partner, nr.side, nr.cls):
        if p <= 0 or sk in seen or p in seen:
            continue
        if sk in per.index and p in per.index:
            l, r_ = (sk, p) if s_ == "L" else (p, sk)
            pairs.append((l, r_, c_))
            seen.update([sk, p])
    P = pd.DataFrame(pairs, columns=["l", "r", "cls"])
    res5 = {"n_pairs": int(len(P)), "n_pairs_same_class": int(np.mean([cls[a] == cls[b] for a, b in zip(P.l, P.r)]) * len(P))}
    for col in ["ldl", "lde", "ltort", "resid"]:
        xl = per.loc[P.l, col].to_numpy(); xr = per.loc[P.r, col].to_numpy()
        rho = stats.spearmanr(xl, xr).statistic
        groups = [np.flatnonzero(P.cls.to_numpy() == c) for c in P.cls.unique()]
        nulls = np.empty(5000)
        for b in range(5000):
            perm = np.arange(len(P))
            for gi in groups:
                perm[gi] = RNG.permutation(gi)
            nulls[b] = stats.spearmanr(xl, xr[perm]).statistic
        res5[col] = {"rho": float(rho), "within_class_null_mean": float(nulls.mean()),
                     "within_class_null_95": [float(np.percentile(nulls, 2.5)), float(np.percentile(nulls, 97.5))],
                     "p_one_sided": float((np.sum(nulls >= rho) + 1) / (len(nulls) + 1))}
    out["H5"] = res5
    print("H5 done", flush=True)

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(x) for x in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    OUT.write_text(json.dumps(conv(out), indent=1))
    print(json.dumps(conv(out), indent=1))


if __name__ == "__main__":
    main()
