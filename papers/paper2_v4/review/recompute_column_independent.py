#!/usr/bin/env python3
"""Independent re-derivation of the column-data claims added in version 4.

Written from scratch for the referee check (no code imported or copied from
pipelines/paper9_column_calibre_lca_v1). Algorithms deliberately differ where
possible: LCA by Euler tour + sparse-table range-minimum query (the pipeline
uses binary lifting); cluster-robust regressions via statsmodels (the pipeline
uses its own sandwich estimator); bootstrap with a different seed.

Input: the public column archive of Schneider-Mizell et al. (Zenodo
10.5281/zenodo.16905603): cell_types.csv, inhibitory_synapses_onto_column.csv,
skeletons_swc.zip. Output: review/recompute_column_independent.json
"""
import io
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.spatial import cKDTree

ZEN = Path(sys.argv[1] if len(sys.argv) > 1 else "/var/tmp/paper2_v3_ext/zen")
OUT = Path(__file__).with_suffix(".json")
SNAP = 5.0
V0, R0 = 0.5, 0.2          # um/us at r = 0.2 um (assumed, as in the manuscript)
rng = np.random.default_rng(777)


# ---------------------------------------------------------------- SWC trees
class Tree:
    def __init__(self, text):
        a = np.loadtxt(io.StringIO(text), ndmin=2)
        ids = a[:, 0].astype(int)
        order = np.argsort(ids)
        a = a[order]
        ids = a[:, 0].astype(int)
        assert np.all(ids == np.arange(len(ids))), "non-contiguous ids"
        self.typ = a[:, 1].astype(int)
        self.xyz = a[:, 2:5]
        self.rad = a[:, 5]
        par = a[:, 6].astype(int)
        self.par = par
        n = len(ids)
        roots = np.flatnonzero(par < 0)
        assert len(roots) == 1
        self.root = int(roots[0])
        # children lists and BFS order
        kids = [[] for _ in range(n)]
        for i, p in enumerate(par):
            if p >= 0:
                kids[p].append(i)
        self.kids = kids
        self.nkids = np.array([len(k) for k in kids])
        # path sums to the root by pointer jumping (vectorised; root is a self-loop with zero edge)
        p0 = np.where(par < 0, np.arange(n), par)

        def to_root(edge):
            acc = edge.astype(float).copy()
            p = p0.copy()
            while True:
                acc = acc + acc[p]
                p_new = p[p]
                if np.array_equal(p_new, p):
                    break
                p = p_new
            return acc

        # edge quantities (edge = node i to its parent); root edge is zero
        nonroot = par >= 0
        ds = np.where(nonroot, np.sqrt(((self.xyz - self.xyz[p0]) ** 2).sum(1)), 0.0)
        re = np.clip(0.5 * (self.rad + self.rad[p0]), 0.05, 2.0)
        rc = np.clip(self.rad, 0.05, 2.0)
        vel = V0 * np.sqrt(re / R0)
        L = to_root(ds)
        tau = to_root(ds / vel)
        tau_child_r = to_root(ds / (V0 * np.sqrt(rc / R0)))
        rl = to_root(re * ds)                     # cumulative integral of radius * ds
        depth = to_root(nonroot.astype(float)).round().astype(int)
        bp = (nonroot & (self.nkids[p0] >= 2) & (p0 != self.root)).astype(float)
        nbp = to_root(bp).round().astype(int)
        # hybrid sensitivity model as implemented in the v4 draft code:
        # axonal edge 4x faster if re >= 0.25 or (L <= 150 and re >= 0.20); +30 us per axonal branch point
        isax = self.typ == 2
        fast = isax & ((re >= 0.25) | ((L <= 150.0) & (re >= 0.20)))
        hyb_edge = np.where(fast, 0.25, 1.0) * ds / vel + np.where(isax & (bp > 0), 30.0, 0.0)
        tau_hyb = to_root(np.where(nonroot, hyb_edge, 0.0))
        self.L, self.tau, self.tau_cr, self.tau_hyb, self.rl, self.depth, self.nbp = L, tau, tau_child_r, tau_hyb, rl, depth, nbp
        self._euler = None

    def _build_euler(self):
        n = len(self.par)
        euler = []
        first = np.full(n, -1, dtype=int)
        stack = [(self.root, 0)]
        while stack:
            u, ci = stack.pop()
            if first[u] < 0:
                first[u] = len(euler)
            euler.append(u)
            if ci < len(self.kids[u]):
                stack.append((u, ci + 1))
                stack.append((self.kids[u][ci], 0))
        euler = np.array(euler)
        d = self.depth[euler]
        m = len(euler)
        K = max(1, int(np.floor(np.log2(m))) + 1)
        sp = np.empty((K, m), dtype=int)   # index into euler of min depth
        sp[0] = np.arange(m)
        for k in range(1, K):
            w = 1 << (k - 1)
            a = sp[k - 1, : m - w]
            b = sp[k - 1, w: m]
            better = d[b] < d[a]
            row = sp[k - 1].copy()
            row[: m - w] = np.where(better, b, a)
            sp[k] = row
        self._euler = (euler, first, d, sp)

    def lca(self, u, v):
        if self._euler is None:
            self._build_euler()
        euler, first, d, sp = self._euler
        a = np.minimum(first[u], first[v])
        b = np.maximum(first[u], first[v])
        length = b - a + 1
        k = np.floor(np.log2(length)).astype(int)
        i1 = sp[k, a]
        i2 = sp[k, b - (1 << k) + 1]
        best = np.where(d[i2] < d[i1], i2, i1)
        return euler[best]


def load_trees(zpath, needed):
    trees = {}
    with zipfile.ZipFile(zpath) as zf:
        names = {int(Path(n).stem): n for n in zf.namelist() if n.endswith(".swc") and "__MACOSX" not in n}
        for rid in needed:
            if rid in names:
                trees[rid] = Tree(zf.read(names[rid]).decode())
    return trees


# ---------------------------------------------------------------- statistics
def cluster_ols(y, X, groups):
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    return m


def fold_row(m, name):
    b = m.params[name]
    lo, hi = m.conf_int().loc[name]
    return {"fold": float(2 ** b), "ci": [float(2 ** lo), float(2 ** hi)], "p": float(m.pvalues[name]), "n": int(m.nobs),
            "n_cells": int(m.df_resid_inference + 1) if getattr(m, "df_resid_inference", None) else None}


def main():
    ct = pd.read_csv(ZEN / "cell_types.csv", index_col=0)
    sy = pd.read_csv(ZEN / "inhibitory_synapses_onto_column.csv", index_col=0).reset_index(drop=True)
    res = {"n_raw_synapses": int(len(sy))}
    manual = dict(zip(ct.pt_root_id, ct.cell_type_manual))
    res["crosstab_mtype_manual"] = pd.crosstab(ct.m_type[ct.m_type.isin(["PTC", "DTC", "ITC", "STC"])],
                                               ct.cell_type_manual).to_dict()

    # voxel -> aligned-micron frame: least-squares affine fitted on the cleft points, applied to pre/post points
    vox = np.array([0.004, 0.004, 0.040])
    C = sy[["ctr_pt_position_x", "ctr_pt_position_y", "ctr_pt_position_z"]].to_numpy(float) * vox
    Cum = sy[["ctr_pt_position_um_x", "ctr_pt_position_um_y", "ctr_pt_position_um_z"]].to_numpy(float)
    A = np.c_[C, np.ones(len(C))]
    M, *_ = np.linalg.lstsq(A, Cum, rcond=None)
    res["affine_max_residual_um"] = float(np.abs(A @ M - Cum).max())
    P = np.c_[sy[["pre_pt_position_x", "pre_pt_position_y", "pre_pt_position_z"]].to_numpy(float) * vox, np.ones(len(sy))] @ M
    Q = np.c_[sy[["post_pt_position_x", "post_pt_position_y", "post_pt_position_z"]].to_numpy(float) * vox, np.ones(len(sy))] @ M

    needed = set(sy.pre_pt_root_id) | set(sy.post_pt_root_id)
    trees = load_trees(ZEN / "skeletons_swc.zip", needed)
    res["n_trees_loaded"] = len(trees)

    n = len(sy)
    pv = np.full(n, -1); pd_ = np.full(n, np.inf)
    qv = np.full(n, -1); qd = np.full(n, np.inf)
    for rid, idx in sy.groupby("pre_pt_root_id").indices.items():
        t = trees.get(rid)
        if t is None:
            continue
        ax = np.flatnonzero(t.typ == 2)
        if len(ax) == 0:
            continue
        d, j = cKDTree(t.xyz[ax]).query(P[idx])
        pv[idx] = ax[j]; pd_[idx] = d
    for rid, idx in sy.groupby("post_pt_root_id").indices.items():
        t = trees.get(rid)
        if t is None:
            continue
        de = np.flatnonzero(t.typ != 2)
        d, j = cKDTree(t.xyz[de]).query(Q[idx])
        qv[idx] = de[j]; qd[idx] = d
    ok = (pd_ <= SNAP) & (qd <= SNAP)
    res["median_pre_snap_um"] = float(np.median(pd_[np.isfinite(pd_)]))
    res["median_post_snap_um"] = float(np.median(qd[np.isfinite(qd)]))
    res["n_dual_snapped"] = int(ok.sum())
    sy["pv"], sy["qv"] = pv, qv
    v = sy[ok].copy()
    # per-synapse quantities
    for col, attr in [("L", "L"), ("tau", "tau"), ("tau_cr", "tau_cr"), ("tau_hyb", "tau_hyb"), ("r", "rad")]:
        vals = np.empty(len(v))
        for rid, idx in v.groupby("pre_pt_root_id").indices.items():
            vals[idx] = getattr(trees[rid], attr)[v.pv.to_numpy()[idx]]
        v[col] = vals
    Lq = np.empty(len(v))
    for rid, idx in v.groupby("post_pt_root_id").indices.items():
        Lq[idx] = trees[rid].L[v.qv.to_numpy()[idx]]
    v["Lpost"] = Lq
    v = v.reset_index(drop=True)

    # ---------------- connections
    rows, asym = [], []
    for (u, w), g in v.groupby(["pre_pt_root_id", "post_pt_root_id"], sort=False):
        k = len(g)
        if k < 2:
            continue
        tu, tw = trees[u], trees[w]
        i, j = np.triu_indices(k, 1)
        X = g[["ctr_pt_position_um_x", "ctr_pt_position_um_y", "ctr_pt_position_um_z"]].to_numpy()
        de = np.sqrt(((X[i] - X[j]) ** 2).sum(1))
        L = g.L.to_numpy(); T = g.tau.to_numpy(); Tc = g.tau_cr.to_numpy(); Th = g.tau_hyb.to_numpy()
        a = g.pv.to_numpy(); b = g.qv.to_numpy()
        lca = tu.lca(a[i], a[j])
        trunk = tu.L[lca]
        la, lb = L[i] - trunk, L[j] - trunk
        assert np.all(la > -1e-6) and np.all(lb > -1e-6)
        # branch calibre on the two post-LCA branches (length-weighted mean radius)
        sel = (la >= 5) & (lb >= 5) & (np.abs(la - lb) >= 10)
        if sel.any():
            ra = (tu.rl[a[i][sel]] - tu.rl[lca[sel]]) / la[sel]
            rb = (tu.rl[a[j][sel]] - tu.rl[lca[sel]]) / lb[sel]
            longer_a = la[sel] > lb[sel]
            dr = np.where(longer_a, ra - rb, rb - ra)
            for x in dr:
                asym.append((u, g.m_type_pre.iloc[0], x))
        lcq = tw.lca(b[i], b[j])
        geo = np.maximum(tw.L[b[i]] + tw.L[b[j]] - 2 * tw.L[lcq], 0.0)
        Lp = g.Lpost.to_numpy()
        rho = np.nan
        if k >= 4:
            vp, vq = L.var(ddof=1), Lp.var(ddof=1)
            if vp + vq > 1e-9:
                rho = 2 * np.cov(L, Lp, ddof=1)[0, 1] / (vp + vq)
        rows.append(dict(pre=u, post=w, k=k, mt=g.m_type_pre.iloc[0], man=manual.get(u, "NA"),
                         DE=np.median(de), DL=np.median(np.abs(L[i] - L[j])), DT=np.median(np.abs(T[i] - T[j])),
                         DTc=np.median(np.abs(Tc[i] - Tc[j])), DH=np.median(np.abs(Th[i] - Th[j])),
                         DEmean=de.mean(), DLmean=np.abs(L[i] - L[j]).mean(),
                         DLpost=np.median(geo), Lmean=L.mean(), r=g.r.mean(),
                         trunk_share=np.median(trunk) / L.mean(), trunk_med=np.median(trunk),
                         trunk_share_pair=np.median(trunk / (0.5 * (L[i] + L[j]))),
                         dnbp=np.median(np.abs(tu.nbp[a[i]] - tu.nbp[a[j]])), rho=rho))
    c = pd.DataFrame(rows)
    c.to_csv(OUT.with_name("column_connections.csv.gz"), index=False, float_format="%.6g")
    res["n_conn_k2"] = int(len(c)); res["n_conn_k4"] = int((c.k >= 4).sum())

    # ---------------- class comparisons (raw and D_E-adjusted), path length and model delay
    pos = c[(c.DE > 1e-6) & (c.DL > 1e-6) & (c.DT > 1e-6)].copy()
    res["n_conn_positive"] = int(len(pos)); res["n_cells_positive"] = int(pos.pre.nunique())

    def contrast(df, ycol, flag, adjust):
        y = np.log2(df[ycol].to_numpy())
        cols = {"const": np.ones(len(df)), "cls": flag.astype(float)}
        if adjust:
            cols.update(lDE=np.log2(df.DE.to_numpy()), lk=np.log2(df.k.to_numpy()), lL=np.log2(df.Lmean.to_numpy()))
        X = pd.DataFrame(cols)
        return fold_row(cluster_ols(y, X, df.pre.to_numpy()), "cls")

    out = {}
    pdx = pos[pos.mt.isin(["PTC", "DTC"])]
    bmx = pos[pos.man.isin(["BC", "MC"])]
    for ycol in ["DL", "DT", "DTc", "DH"]:
        out[ycol] = {"DTC_PTC_raw": contrast(pdx, ycol, (pdx.mt == "DTC").to_numpy(), False),
                     "DTC_PTC_adj": contrast(pdx, ycol, (pdx.mt == "DTC").to_numpy(), True),
                     "MC_BC_raw": contrast(bmx, ycol, (bmx.man == "MC").to_numpy(), False),
                     "MC_BC_adj": contrast(bmx, ycol, (bmx.man == "MC").to_numpy(), True)}
    # radius as an outcome: is the terminal radius different, at equal spread?
    out["r_DTC_PTC_raw"] = contrast(pdx, "r", (pdx.mt == "DTC").to_numpy(), False)
    # path-length contrast adjusted for the postsynaptic dendritic distance instead of D_E
    pdp = pdx[pdx.DLpost > 1e-6]
    Xp = pd.DataFrame({"const": 1.0, "cls": (pdp.mt == "DTC").to_numpy(float), "lDP": np.log2(pdp.DLpost.to_numpy()),
                       "lk": np.log2(pdp.k.to_numpy()), "lL": np.log2(pdp.Lmean.to_numpy())})
    out["DL_DTC_PTC_adj_DLpost"] = fold_row(cluster_ols(np.log2(pdp.DL.to_numpy()), Xp, pdp.pre.to_numpy()), "cls")
    res["class_contrasts"] = out

    # four-class unique R^2 (the pipeline's "collapse" quantity)
    y = np.log2(pos.DT.to_numpy())
    D = pd.get_dummies(pos.mt, drop_first=True, dtype=float)
    base = np.c_[np.log2(pos.DE), np.log2(pos.k), np.log2(pos.Lmean)]
    r2_cls = sm.OLS(y, sm.add_constant(D.to_numpy())).fit().rsquared
    r2_nocls = sm.OLS(y, sm.add_constant(base)).fit().rsquared
    r2_full = sm.OLS(y, sm.add_constant(np.c_[base, D.to_numpy()])).fit().rsquared
    res["r2"] = {"class_only": r2_cls, "no_class": r2_nocls, "full": r2_full,
                 "unique_class_after_DE": r2_full - r2_nocls,
                 "collapse_pct": 100 * (1 - (r2_full - r2_nocls) / r2_cls)}
    # same for path length
    yL = np.log2(pos.DL.to_numpy())
    r2c = sm.OLS(yL, sm.add_constant(D.to_numpy())).fit().rsquared
    r2n = sm.OLS(yL, sm.add_constant(base)).fit().rsquared
    r2f = sm.OLS(yL, sm.add_constant(np.c_[base, D.to_numpy()])).fit().rsquared
    res["r2_pathlength"] = {"class_only": r2c, "unique_class_after_DE": r2f - r2n, "collapse_pct": 100 * (1 - (r2f - r2n) / r2c)}

    # cell-median table (cells with >= 3 connections)
    tab = {}
    NPZ = {}
    for mt in ["PTC", "DTC", "ITC", "STC"]:
        s = pos[pos.mt == mt].groupby("pre").agg(n=("k", "size"), DE=("DE", "median"), DL=("DL", "median"),
                                                  DT=("DT", "median"), DH=("DH", "median"), r=("r", "median"),
                                                  ts=("trunk_share", "median"))
        s = s[s.n >= 3]
        for q in ["r", "DL", "DT", "DE"]:
            NPZ[f"cell_{mt}_{q}"] = s[q].to_numpy()
        tab[mt] = {"cells": int(len(s)), "conns": int((pos.mt == mt).sum()), **{q: float(s[q].median()) for q in ["DE", "DL", "DT", "DH", "r", "ts"]}}
        # bootstrap CI of cell-median radius
        bs = [np.median(rng.choice(s.r.to_numpy(), len(s))) for _ in range(2000)]
        tab[mt]["r_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res["cell_median_table"] = tab

    # ---------------- trunk share
    res["trunk"] = {"median_trunk_share": float(c.trunk_share.median()), "median_trunk_um": float(c.trunk_med.median()),
                    "median_trunk_share_pairwise_def": float(c.trunk_share_pair.median()),
                    "median_delta_branchpoints": float(c.dnbp.median())}

    # ---------------- asymmetric branch radius, at the level of cells
    A_ = pd.DataFrame(asym, columns=["pre", "mt", "dr"])
    cell_dr = A_.groupby("pre").agg(mt=("mt", "first"), dr=("dr", "mean"), n=("dr", "size"))
    cell_dr = cell_dr[cell_dr.n >= 10]
    NPZ["branch_cell_dr_um"] = cell_dr.dr.to_numpy(); NPZ["branch_cell_mtype"] = cell_dr.mt.to_numpy().astype(str)
    bs = [rng.choice(cell_dr.dr.to_numpy(), len(cell_dr)).mean() for _ in range(5000)]
    res["branch_radius"] = {"n_pairs": int(len(A_)), "mean_pair_dr_nm": 1000 * float(A_.dr.mean()),
                            "median_pair_dr_nm": 1000 * float(A_.dr.median()),
                            "PTC_mean_pair_dr_nm": 1000 * float(A_[A_.mt == "PTC"].dr.mean()),
                            "DTC_mean_pair_dr_nm": 1000 * float(A_[A_.mt == "DTC"].dr.mean()),
                            "n_cells_ge10_pairs": int(len(cell_dr)),
                            "cell_mean_dr_nm": 1000 * float(cell_dr.dr.mean()),
                            "cell_mean_dr_ci_nm": [1000 * float(np.percentile(bs, 2.5)), 1000 * float(np.percentile(bs, 97.5))],
                            "sd_pair_dr_nm": 1000 * float(A_.dr.std()),
                            "frac_pairs_abs_dr_lt_1nm": float((A_.dr.abs() < 0.001).mean())}

    # ---------------- within-axon: siblings vs 3D-distance-matched non-siblings (model delay and path length)
    bins = np.geomspace(1, 200, 21)

    def within_axon(col, cap):
        out_r, out_m = [], []
        for rid, g in v.groupby("pre_pt_root_id", sort=False):
            if len(g) < 15:
                continue
            if cap is not None and len(g) > cap:
                g = g.iloc[np.sort(rng.choice(len(g), cap, replace=False))]
            X = g[["ctr_pt_position_um_x", "ctr_pt_position_um_y", "ctr_pt_position_um_z"]].to_numpy()
            T = g[col].to_numpy(); post = g.post_pt_root_id.to_numpy()
            i, j = np.triu_indices(len(g), 1)
            d = np.sqrt(((X[i] - X[j]) ** 2).sum(1)); dt = np.abs(T[i] - T[j]); sib = post[i] == post[j]
            bi = np.digitize(d, bins) - 1
            num, wts = [], []
            for b_ in range(20):
                m = bi == b_
                s, ns = dt[m & sib], dt[m & ~sib]
                if len(s) >= 3 and len(ns) >= 10:
                    ms, mn = np.median(s), np.median(ns)
                    if ms > 1e-6 and mn > 1e-6:
                        num.append(np.log2(ms / mn)); wts.append(len(s))
            if sum(wts) >= 10:
                out_r.append(np.average(num, weights=wts)); out_m.append(g.m_type_pre.iloc[0])
        r = np.array(out_r); mts = np.array(out_m)
        NPZ[f"within_{col}_{cap}_log2ratio"] = r; NPZ[f"within_{col}_{cap}_mtype"] = mts.astype(str)
        se = r.std(ddof=1) / math.sqrt(len(r))
        delta = math.log2(10 / 9)
        bs = [rng.choice(r, len(r)).mean() for _ in range(5000)]
        tq = stats.t.ppf(0.975, len(r) - 1) * se
        return {"n_cells": int(len(r)), "geomean": float(2 ** r.mean()),
                "ci_t": [float(2 ** (r.mean() - tq)), float(2 ** (r.mean() + tq))],
                "ci": [float(2 ** np.percentile(bs, 2.5)), float(2 ** np.percentile(bs, 97.5))],
                "cell_median": float(2 ** np.median(r)),
                "PTC": [float(2 ** r[mts == "PTC"].mean()), int((mts == "PTC").sum())],
                "DTC": [float(2 ** r[mts == "DTC"].mean()), int((mts == "DTC").sum())],
                "t_low": float((r.mean() + delta) / se), "t_high": float((delta - r.mean()) / se),
                "p_tost": float(max(stats.t.sf((r.mean() + delta) / se, len(r) - 1), stats.t.sf((delta - r.mean()) / se, len(r) - 1)))}

    res["within_axon"] = {"tau_all": within_axon("tau", None), "L_all": within_axon("L", None),
                          "tau_cap900": within_axon("tau", 900), "L_cap900": within_axon("L", 900)}

    # ---------------- presynaptic dispersion vs 3D spread and postsynaptic dendritic geodesic
    h = c[(c.DL > 1e-6) & (c.DE > 1e-6) & (c.DLpost > 1e-6)].copy()
    D4 = pd.get_dummies(h.mt, drop_first=True, dtype=float)
    X4 = pd.DataFrame({"const": 1.0, "lDE": np.log2(h.DE.to_numpy()), "lDP": np.log2(h.DLpost.to_numpy()),
                       "lk": np.log2(h.k.to_numpy())})
    X4 = pd.concat([X4, D4.reset_index(drop=True)], axis=1)
    m4 = cluster_ols(np.log2(h.DL.to_numpy()), X4, h.pre.to_numpy())
    cdiff = m4.t_test("lDE - lDP")
    # each predictor alone
    m4a = cluster_ols(np.log2(h.DL.to_numpy()), X4[["const", "lDE", "lk"]], h.pre.to_numpy())
    m4b = cluster_ols(np.log2(h.DL.to_numpy()), X4[["const", "lDP", "lk"]], h.pre.to_numpy())
    res["pre_vs_post_geometry"] = {
        "n_conn": int(len(h)), "n_dropped_DLpost_zero": int(((c.DL > 1e-6) & (c.DE > 1e-6) & (c.DLpost <= 1e-6)).sum()),
        "beta_DE": float(m4.params["lDE"]), "beta_DE_ci": m4.conf_int().loc["lDE"].tolist(),
        "beta_DLpost": float(m4.params["lDP"]), "beta_DLpost_ci": m4.conf_int().loc["lDP"].tolist(),
        "diff": float(np.asarray(cdiff.effect).ravel()[0]), "diff_t": float(np.asarray(cdiff.tvalue).ravel()[0]),
        "r2_both": float(m4.rsquared), "r2_DE_only": float(m4a.rsquared), "r2_DLpost_only": float(m4b.rsquared),
        "beta_DLpost_alone": float(m4b.params["lDP"]),
        "spearman_DE_DLpost": float(stats.spearmanr(h.DE, h.DLpost).statistic),
        "class_p": {k_: float(m4.pvalues[k_]) for k_ in D4.columns},
        "median_ratio_DLpost_over_DE": float((h.DLpost / h.DE).median()),
    }

    # ---------------- k>=4 "loop covariance" (only to establish what was computed)
    k4 = c[(c.k >= 4) & c.rho.notna()]
    m5 = cluster_ols(k4.rho.to_numpy(), np.ones((len(k4), 1)), k4.pre.to_numpy())
    res["rho_cov_k4"] = {"n_conn": int(len(k4)), "n_cells": int(k4.pre.nunique()), "mean": float(k4.rho.mean()),
                         "ci": m5.conf_int()[0].tolist() if hasattr(m5.conf_int(), "tolist") else None,
                         "median": float(k4.rho.median()),
                         "PTC_mean": float(k4[k4.mt == "PTC"].rho.mean()), "DTC_mean": float(k4[k4.mt == "DTC"].rho.mean())}

    np.savez_compressed(OUT.with_suffix(".npz"), **NPZ)
    OUT.write_text(json.dumps(res, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
