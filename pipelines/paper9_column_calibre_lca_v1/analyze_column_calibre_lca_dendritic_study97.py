#!/usr/bin/env python3
"""KONU-16 Study 97: Axonal Calibre Conduction-Time Dispersion, LCA Trunk/Myelin Cancellation,
Postsynaptic Dendritic Tree Geodesic Spread, and Pre+Post Loop Covariance across the 1,351-Neuron
MICrONS Cortical Column (Schneider-Mizell et al. 2025, Zenodo 10.5281/zenodo.16905603).

Resolves Limitations #2, #6, #7, and #9 (plus the concluding decisive timing test) of Zenodo
Paper #2 (DOI: 10.5281/zenodo.25047234) under pre-registered Holm-Bonferroni m = 5.
"""
import argparse
import hashlib
import io
import json
import math
import os
import time
import zipfile
from collections import deque
from pathlib import Path

import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

SEED = 20261211
SNAP_MAX_UM = 5.0
V_REF_UM_PER_US = 0.50
R_REF_UM = 0.20
BP_DELAY_US = 30.0
DELTA_EQ_10PCT_LOG2 = math.log2(10.0 / 9.0)
DELTA_EQ_15PCT_LOG2 = 0.20


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj.tolist()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ols_cr1(y_arr: np.ndarray, X_mat: np.ndarray, clusters: np.ndarray, names: list[str]) -> dict:
    y = np.asarray(y_arr, dtype=np.float64)
    X = np.asarray(X_mat, dtype=np.float64)
    N, K = X.shape
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    G = int(inv.max()) + 1
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / max(ss_tot, 1e-30)
    scores = np.zeros((G, K), dtype=np.float64)
    np.add.at(scores, inv, X * resid[:, None])
    meat = scores.T @ scores
    scale = (G / max(G - 1.0, 1.0)) * ((N - 1.0) / max(N - K, 1.0))
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(vcov)))
    df_t = max(1, G - 1)
    t_stat = beta / np.maximum(se, 1e-15)
    p_two = [float(2.0 * stats.t.sf(abs(tv), df=df_t)) for tv in t_stat]
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    terms = {}
    for i, nm in enumerate(names):
        terms[nm] = {
            "beta": float(beta[i]),
            "se_cr1": float(se[i]),
            "ci95": [float(beta[i] - t_crit * se[i]), float(beta[i] + t_crit * se[i])],
            "t_cr1": float(t_stat[i]),
            "p_two_sided": float(p_two[i]),
        }
    return {"n_obs": int(N), "n_clusters": int(G), "df_t": int(df_t), "r2": float(r2), "terms": terms, "_vcov": vcov, "_beta": beta}


def parse_swc_with_lca(text: str) -> dict:
    arr = np.loadtxt(io.StringIO(text), comments="#", ndmin=2)
    ids = arr[:, 0].astype(np.int64)
    typ = arr[:, 1].astype(np.int32)
    pos = arr[:, 2:5].astype(np.float64)
    rad = np.clip(arr[:, 5].astype(np.float64), 0.05, 2.50)
    par_raw = arr[:, 6].astype(np.int64)

    V = len(ids)
    id2idx = {int(v_id): i for i, v_id in enumerate(ids)}
    pidx = np.array([id2idx.get(int(p), -1) for p in par_raw], dtype=np.int32)

    children: list[list[int]] = [[] for _ in range(V)]
    roots: list[int] = []
    for i, p in enumerate(pidx):
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)

    out_deg = np.array([len(ch) for ch in children], dtype=np.int32)
    is_bp = (out_deg >= 2).astype(np.int32)

    depth = np.full(V, -1, dtype=np.int32)
    plen = np.full(V, np.nan, dtype=np.float64)
    rlen = np.zeros(V, dtype=np.float64)
    tau_sqrt = np.zeros(V, dtype=np.float64)
    tau_lin = np.zeros(V, dtype=np.float64)
    tau_hyb = np.zeros(V, dtype=np.float64)
    nbp_cum = np.zeros(V, dtype=np.int32)

    q: deque[int] = deque()
    for r in roots:
        depth[r] = 0
        plen[r] = 0.0
        q.append(r)

    while q:
        u = q.popleft()
        pu = plen[u]
        for v in children[u]:
            ds = float(np.linalg.norm(pos[v] - pos[u]))
            re_um = float(np.clip(0.5 * (rad[u] + rad[v]), 0.05, 2.00))
            depth[v] = depth[u] + 1
            plen[v] = pu + ds
            rlen[v] = rlen[u] + re_um * ds
            v_sqrt = V_REF_UM_PER_US * math.sqrt(re_um / R_REF_UM)
            v_lin = V_REF_UM_PER_US * (re_um / R_REF_UM)
            dt_s = ds / max(v_sqrt, 1e-9)
            dt_l = ds / max(v_lin, 1e-9)
            tau_sqrt[v] = tau_sqrt[u] + dt_s
            tau_lin[v] = tau_lin[u] + dt_l
            # Proximal trunk myelination rule: thick/proximal axonal trunk (r >= 0.25 um or L <= 150 um & r >= 0.20 um) conducts 4x faster, plus 30 us per bifurcation
            is_myel_trunk = (typ[v] == 2) and ((re_um >= 0.25) or (plen[v] <= 150.0 and re_um >= 0.20))
            dt_h = (0.25 * dt_s if is_myel_trunk else dt_s) + (BP_DELAY_US if (typ[v] == 2 and is_bp[u] == 1 and depth[u] > 0) else 0.0)
            tau_hyb[v] = tau_hyb[u] + dt_h
            nbp_cum[v] = nbp_cum[u] + (1 if (is_bp[u] == 1 and depth[u] > 0) else 0)
            q.append(v)

    max_d = int(max(depth.max(), 1))
    LOGK = max(1, int(math.ceil(math.log2(max_d + 1))) + 1)
    up = np.empty((LOGK, V), dtype=np.int32)
    up[0] = np.where(pidx >= 0, pidx, np.arange(V, dtype=np.int32))
    for k in range(1, LOGK):
        up[k] = up[k - 1, up[k - 1]]

    return {
        "pos": pos,
        "typ": typ,
        "rad": rad,
        "depth": depth,
        "plen": plen,
        "rlen": rlen,
        "tau_sqrt": tau_sqrt,
        "tau_lin": tau_lin,
        "tau_hyb": tau_hyb,
        "nbp_cum": nbp_cum,
        "up": up,
        "n_roots": len(roots),
    }


def lca_vec(u_arr: np.ndarray, v_arr: np.ndarray, up: np.ndarray, depth: np.ndarray) -> np.ndarray:
    u = u_arr.astype(np.int32, copy=True)
    v = v_arr.astype(np.int32, copy=True)
    du = depth[u]
    dv = depth[v]
    swap = du < dv
    if np.any(swap):
        u_tmp = u[swap].copy()
        u[swap] = v[swap]
        v[swap] = u_tmp
        du = depth[u]
        dv = depth[v]
    diff = du - dv
    LOGK = up.shape[0]
    for k in range(LOGK):
        m = ((diff >> k) & 1) == 1
        if np.any(m):
            u[m] = up[k, u[m]]
    same = u == v
    if np.all(same):
        return u
    for k in range(LOGK - 1, -1, -1):
        neq = up[k, u] != up[k, v]
        if np.any(neq):
            u[neq] = up[k, u[neq]]
            v[neq] = up[k, v[neq]]
    diff_final = u != v
    if np.any(diff_final):
        u[diff_final] = up[0, u[diff_final]]
    return u


def run_study97(zen_dir: Path, microns_dir: Path, out_json: Path, n_boot: int = 10000) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    ct_path = zen_dir / "cell_types.csv"
    sy_path = zen_dir / "inhibitory_synapses_onto_column.csv"
    swc_zip_path = zen_dir / "skeletons_swc.zip"

    ct = pd.read_csv(ct_path, index_col=0)
    sy = pd.read_csv(sy_path, index_col=0).reset_index(drop=True)

    manual_map = dict(zip(ct["pt_root_id"].astype(np.int64), ct["cell_type_manual"].fillna("Unsure").astype(str)))
    cellid_map = dict(zip(ct["pt_root_id"].astype(np.int64), ct["cell_id"].astype(np.int64)))

    # Fit affine voxel -> pia-aligned um transformation on all 80,114 cleft coordinates
    vox_scale = np.array([0.004, 0.004, 0.040], dtype=np.float64)
    c_vox = sy[["ctr_pt_position_x", "ctr_pt_position_y", "ctr_pt_position_z"]].to_numpy(dtype=np.float64) * vox_scale
    c_um = sy[["ctr_pt_position_um_x", "ctr_pt_position_um_y", "ctr_pt_position_um_z"]].to_numpy(dtype=np.float64)
    A_aff, _, _, _ = np.linalg.lstsq(np.column_stack([c_vox, np.ones(len(c_vox))]), c_um, rcond=None)
    max_aff_err = float(np.max(np.abs(np.column_stack([c_vox, np.ones(len(c_vox))]) @ A_aff - c_um)))

    pre_vox = sy[["pre_pt_position_x", "pre_pt_position_y", "pre_pt_position_z"]].to_numpy(dtype=np.float64) * vox_scale
    post_vox = sy[["post_pt_position_x", "post_pt_position_y", "post_pt_position_z"]].to_numpy(dtype=np.float64) * vox_scale
    pre_um = np.column_stack([pre_vox, np.ones(len(pre_vox))]) @ A_aff
    post_um = np.column_stack([post_vox, np.ones(len(post_vox))]) @ A_aff

    # Load all needed SWC trees once
    trees: dict[int, dict] = {}
    with zipfile.ZipFile(swc_zip_path, "r") as zf:
        swc_entries = {
            int(os.path.basename(n)[:-4]): n
            for n in zf.namelist()
            if n.endswith(".swc") and not n.startswith("__MACOSX")
        }
        needed_ids = sorted(set(sy["pre_pt_root_id"].astype(np.int64)).union(set(sy["post_pt_root_id"].astype(np.int64))))
        for rid in needed_ids:
            if rid in swc_entries:
                trees[rid] = parse_swc_with_lca(zf.read(swc_entries[rid]).decode("utf-8"))

    N_syn = len(sy)
    pre_vtx = np.full(N_syn, -1, dtype=np.int32)
    pre_snap = np.full(N_syn, np.nan, dtype=np.float64)
    L_pre = np.full(N_syn, np.nan, dtype=np.float64)
    tau_pre_sqrt = np.full(N_syn, np.nan, dtype=np.float64)
    tau_pre_lin = np.full(N_syn, np.nan, dtype=np.float64)
    tau_pre_hyb = np.full(N_syn, np.nan, dtype=np.float64)
    rad_pre_local = np.full(N_syn, np.nan, dtype=np.float64)

    for rid, idx_arr in sy.groupby("pre_pt_root_id").indices.items():
        rid_i = int(rid)
        tr = trees.get(rid_i)
        if tr is None:
            continue
        ax_nodes = np.flatnonzero((tr["typ"] == 2) & np.isfinite(tr["plen"]) & (tr["depth"] >= 0))
        if ax_nodes.size == 0:
            continue
        dists, nn = cKDTree(tr["pos"][ax_nodes]).query(pre_um[idx_arr])
        v_ids = ax_nodes[nn]
        pre_vtx[idx_arr] = v_ids
        pre_snap[idx_arr] = dists
        L_pre[idx_arr] = tr["plen"][v_ids]
        tau_pre_sqrt[idx_arr] = tr["tau_sqrt"][v_ids]
        tau_pre_lin[idx_arr] = tr["tau_lin"][v_ids]
        tau_pre_hyb[idx_arr] = tr["tau_hyb"][v_ids]
        rad_pre_local[idx_arr] = tr["rad"][v_ids]

    post_vtx = np.full(N_syn, -1, dtype=np.int32)
    post_snap = np.full(N_syn, np.nan, dtype=np.float64)
    L_post_swc = np.full(N_syn, np.nan, dtype=np.float64)
    for rid, idx_arr in sy.groupby("post_pt_root_id").indices.items():
        rid_i = int(rid)
        tr = trees.get(rid_i)
        if tr is None:
            continue
        dend_nodes = np.flatnonzero((tr["typ"] != 2) & np.isfinite(tr["plen"]) & (tr["depth"] >= 0))
        if dend_nodes.size == 0:
            continue
        dists, nn = cKDTree(tr["pos"][dend_nodes]).query(post_um[idx_arr])
        v_ids = dend_nodes[nn]
        post_vtx[idx_arr] = v_ids
        post_snap[idx_arr] = dists
        L_post_swc[idx_arr] = tr["plen"][v_ids]

    sy["pre_vtx"] = pre_vtx
    sy["pre_snap"] = pre_snap
    sy["L_pre"] = L_pre
    sy["tau_sqrt"] = tau_pre_sqrt
    sy["tau_lin"] = tau_pre_lin
    sy["tau_hyb"] = tau_pre_hyb
    sy["rad_local"] = rad_pre_local
    sy["post_vtx"] = post_vtx
    sy["post_snap"] = post_snap
    sy["L_post_swc"] = L_post_swc
    sy["cx"] = c_um[:, 0]
    sy["cy"] = c_um[:, 1]
    sy["cz"] = c_um[:, 2]
    sy["manual_pre"] = [manual_map.get(int(x), "Unsure") for x in sy["pre_pt_root_id"]]

    valid_syn = sy[(sy["pre_snap"] <= SNAP_MAX_UM) & (sy["pre_vtx"] >= 0) & (sy["post_vtx"] >= 0) & (sy["post_snap"] <= SNAP_MAX_UM)].copy()

    # Build connection-level table across all k >= 2 connections, including exact pre-LCA & post-LCA tree decomposition
    conn_rows = []
    asym_branch_dr = []
    asym_branch_by_mtype = {m: [] for m in ["PTC", "DTC", "ITC", "STC"]}

    for (u_id, v_id), grp in valid_syn.groupby(["pre_pt_root_id", "post_pt_root_id"], sort=False):
        k = len(grp)
        if k < 2:
            continue
        u_i, v_i = int(u_id), int(v_id)
        tr_pre = trees[u_i]
        tr_post = trees[v_i]

        pv = grp["pre_vtx"].to_numpy(dtype=np.int32)
        qv = grp["post_vtx"].to_numpy(dtype=np.int32)
        lp = grp["L_pre"].to_numpy(dtype=np.float64)
        ts = grp["tau_sqrt"].to_numpy(dtype=np.float64)
        tl = grp["tau_lin"].to_numpy(dtype=np.float64)
        th = grp["tau_hyb"].to_numpy(dtype=np.float64)
        lq_csv = grp["dist_to_root"].to_numpy(dtype=np.float64)
        lq_swc = grp["L_post_swc"].to_numpy(dtype=np.float64)
        xyz = grp[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)

        ii, jj = np.triu_indices(k, k=1)
        de_pairs = np.linalg.norm(xyz[ii] - xyz[jj], axis=1)
        dl_pre_pairs = np.abs(lp[ii] - lp[jj])
        dt_sqrt_pairs = np.abs(ts[ii] - ts[jj])
        dt_lin_pairs = np.abs(tl[ii] - tl[jj])
        dt_hyb_pairs = np.abs(th[ii] - th[jj])

        # Presynaptic LCA decomposition
        lca_pre = lca_vec(pv[ii], pv[jj], tr_pre["up"], tr_pre["depth"])
        l_trunk = tr_pre["plen"][lca_pre]
        lt_a = lp[ii] - l_trunk
        lt_b = lp[jj] - l_trunk
        d_nbp = np.abs(tr_pre["nbp_cum"][pv[ii]] - tr_pre["nbp_cum"][pv[jj]])

        # Asymmetric post-LCA branch-calibre test: when one sibling branch is >= 10 um longer and both >= 5 um
        mtype_u = str(grp["m_type_pre"].iloc[0])
        both_pos = (lt_a >= 5.0) & (lt_b >= 5.0) & (np.abs(lt_a - lt_b) >= 10.0)
        if np.any(both_pos):
            rl_a = (tr_pre["rlen"][pv[ii][both_pos]] - tr_pre["rlen"][lca_pre[both_pos]]) / lt_a[both_pos]
            rl_b = (tr_pre["rlen"][pv[jj][both_pos]] - tr_pre["rlen"][lca_pre[both_pos]]) / lt_b[both_pos]
            a_longer = lt_a[both_pos] > lt_b[both_pos]
            r_long = np.where(a_longer, rl_a, rl_b)
            r_short = np.where(a_longer, rl_b, rl_a)
            dr_vec = (r_long - r_short).tolist()
            asym_branch_dr.extend(dr_vec)
            if mtype_u in asym_branch_by_mtype:
                asym_branch_by_mtype[mtype_u].extend(dr_vec)

        # Postsynaptic dendritic tree geodesic distance via exact LCA on target SWC tree
        lca_post = lca_vec(qv[ii], qv[jj], tr_post["up"], tr_post["depth"])
        dl_post_tree_pairs = np.maximum(0.0, lq_swc[ii] + lq_swc[jj] - 2.0 * tr_post["plen"][lca_post])
        dl_post_rad_pairs = np.abs(lq_csv[ii] - lq_csv[jj])

        rho_cov = np.nan
        r_pear = np.nan
        rho_cov_tau = np.nan
        if k >= 4 and np.all(np.isfinite(lq_swc)):
            vp = float(np.var(lp, ddof=1))
            vq = float(np.var(lq_swc, ddof=1))
            if vp + vq > 1e-9:
                rho_cov = float(2.0 * np.cov(lp, lq_swc, ddof=1)[0, 1] / (vp + vq))
            if vp > 1e-9 and vq > 1e-9:
                r_pear = float(np.corrcoef(lp, lq_swc)[0, 1])
            # Also delay covariance assuming passive dendritic propagation ~0.25 um/us
            tau_q = lq_swc / 0.25
            vtp = float(np.var(ts, ddof=1))
            vtq = float(np.var(tau_q, ddof=1))
            if vtp + vtq > 1e-9:
                rho_cov_tau = float(2.0 * np.cov(ts, tau_q, ddof=1)[0, 1] / (vtp + vtq))

        conn_rows.append({
            "pre_id": u_i,
            "post_id": v_i,
            "k": k,
            "m_type_pre": mtype_u,
            "manual_pre": str(grp["manual_pre"].iloc[0]),
            "valence_post": str(grp["valence"].iloc[0]),
            "D_E_um": float(np.median(de_pairs)),
            "D_L_pre_um": float(np.median(dl_pre_pairs)),
            "D_tau_sqrt_us": float(np.median(dt_sqrt_pairs)),
            "D_tau_lin_us": float(np.median(dt_lin_pairs)),
            "D_tau_hyb_us": float(np.median(dt_hyb_pairs)),
            "D_L_post_tree_um": float(np.median(dl_post_tree_pairs)),
            "D_L_post_radial_um": float(np.median(dl_post_rad_pairs)),
            "mean_L_pre_um": float(np.mean(lp)),
            "mean_L_post_um": float(np.mean(lq_swc)),
            "trunk_share": float(np.median(l_trunk) / max(float(np.mean(lp)), 1e-6)),
            "median_L_trunk_um": float(np.median(l_trunk)),
            "median_delta_nbp": float(np.median(d_nbp)),
            "mean_rad_local_um": float(np.mean(grp["rad_local"])),
            "rho_cov": rho_cov,
            "r_pear": r_pear,
            "rho_cov_tau": rho_cov_tau,
        })

    cdf = pd.DataFrame(conn_rows)

    # --- H1: Calibre-Weighted Arrival-Time Dispersion D_tau_sqrt vs 3D Spatial Spread D_E & Class Collapse ---
    h1_df = cdf[(cdf["D_tau_sqrt_us"] > 1e-6) & (cdf["D_E_um"] > 1e-6) & (cdf["D_L_pre_um"] > 1e-6)].copy()
    y_tau = np.log2(h1_df["D_tau_sqrt_us"].to_numpy())
    l2_de = np.log2(h1_df["D_E_um"].to_numpy())
    l2_k = np.log2(h1_df["k"].to_numpy())
    l2_lpre = np.log2(h1_df["mean_L_pre_um"].to_numpy())
    cl_pre = h1_df["pre_id"].to_numpy()

    m_dummies = pd.get_dummies(h1_df["m_type_pre"], drop_first=True, dtype=float)
    X_m0 = np.column_stack([np.ones(len(h1_df)), m_dummies.to_numpy()])
    fit_m0 = ols_cr1(y_tau, X_m0, cl_pre, ["intercept"] + list(m_dummies.columns))

    X_no_cls = np.column_stack([np.ones(len(h1_df)), l2_de, l2_k, l2_lpre])
    fit_no_cls = ols_cr1(y_tau, X_no_cls, cl_pre, ["intercept", "log2_DE", "log2_k", "log2_Lpre"])

    X_full = np.column_stack([np.ones(len(h1_df)), l2_de, l2_k, l2_lpre, m_dummies.to_numpy()])
    fit_full = ols_cr1(y_tau, X_full, cl_pre, ["intercept", "log2_DE", "log2_k", "log2_Lpre"] + [f"mtype_{c}" for c in m_dummies.columns])
    mtype_r2_collapse_pct = 100.0 * (1.0 - max(0.0, fit_full["r2"] - fit_no_cls["r2"]) / max(fit_m0["r2"], 1e-12))

    # Direct PTC vs DTC contrast on calibre-weighted delay (unadjusted vs log2_DE-adjusted, excitatory targets too)
    ptc_dtc = h1_df[h1_df["m_type_pre"].isin(["PTC", "DTC"])].copy()
    is_dtc = (ptc_dtc["m_type_pre"] == "DTC").to_numpy(dtype=float)
    fit_pd_raw = ols_cr1(np.log2(ptc_dtc["D_tau_sqrt_us"].to_numpy()), np.column_stack([np.ones(len(ptc_dtc)), is_dtc]), ptc_dtc["pre_id"].to_numpy(), ["intercept_PTC", "DTC_vs_PTC_oct"])
    fit_pd_adj = ols_cr1(
        np.log2(ptc_dtc["D_tau_sqrt_us"].to_numpy()),
        np.column_stack([np.ones(len(ptc_dtc)), is_dtc, np.log2(ptc_dtc["D_E_um"].to_numpy()), np.log2(ptc_dtc["k"].to_numpy()), np.log2(ptc_dtc["mean_L_pre_um"].to_numpy())]),
        ptc_dtc["pre_id"].to_numpy(),
        ["intercept_PTC", "DTC_vs_PTC_oct", "log2_DE", "log2_k", "log2_Lpre"],
    )

    # Manual classical BC vs MC contrast (Limitation #6 resolution)
    bc_mc = h1_df[h1_df["manual_pre"].isin(["BC", "MC"])].copy()
    is_mc = (bc_mc["manual_pre"] == "MC").to_numpy(dtype=float)
    fit_bm_raw = ols_cr1(np.log2(bc_mc["D_tau_sqrt_us"].to_numpy()), np.column_stack([np.ones(len(bc_mc)), is_mc]), bc_mc["pre_id"].to_numpy(), ["intercept_BC", "MC_vs_BC_oct"])
    fit_bm_adj = ols_cr1(
        np.log2(bc_mc["D_tau_sqrt_us"].to_numpy()),
        np.column_stack([np.ones(len(bc_mc)), is_mc, np.log2(bc_mc["D_E_um"].to_numpy()), np.log2(bc_mc["k"].to_numpy()), np.log2(bc_mc["mean_L_pre_um"].to_numpy())]),
        bc_mc["pre_id"].to_numpy(),
        ["intercept_BC", "MC_vs_BC_oct", "log2_DE", "log2_k", "log2_Lpre"],
    )

    # Per-class cell-median summary across all 4 automated M-types & 4 manual types
    per_mtype_summary = []
    for mt in ["PTC", "DTC", "ITC", "STC"]:
        sub_m = h1_df[h1_df["m_type_pre"] == mt]
        pc = sub_m.groupby("pre_id").agg(
            n_conn=("k", "count"),
            med_DE=("D_E_um", "median"),
            med_DL_pre=("D_L_pre_um", "median"),
            med_Dtau_sqrt=("D_tau_sqrt_us", "median"),
            med_Dtau_hyb=("D_tau_hyb_us", "median"),
            med_trunk_share=("trunk_share", "median"),
            med_rad=("mean_rad_local_um", "median"),
        )
        pc = pc[pc["n_conn"] >= 3]
        per_mtype_summary.append({
            "m_type": mt,
            "n_cells_ge3_conn": int(len(pc)),
            "n_connections": int(len(sub_m)),
            "cell_median_D_E_um": float(pc["med_DE"].median()),
            "cell_median_D_L_pre_um": float(pc["med_DL_pre"].median()),
            "cell_median_D_tau_sqrt_us": float(pc["med_Dtau_sqrt"].median()),
            "cell_median_D_tau_hybrid_us": float(pc["med_Dtau_hyb"].median()),
            "cell_median_LCA_trunk_share": float(pc["med_trunk_share"].median()),
            "cell_median_terminal_radius_um": float(pc["med_rad"].median()),
        })

    # --- H2: Within-Axon Sibling vs 3D-Distance-Matched Non-Sibling Calibre-Delay Equivalence ---
    bins_3d = np.geomspace(1.0, 200.0, 21)
    cell_log2_ratios = []
    cell_mtypes = []
    for rid, grp in valid_syn.groupby("pre_pt_root_id", sort=False):
        M = len(grp)
        if M < 15:
            continue
        if M > 900:
            # Deterministic subsample of boutons on huge axons to cap O(M^2) pair memory cleanly
            take = np.sort(rng.choice(M, size=900, replace=False))
            grp = grp.iloc[take]
            M = len(grp)
        xyz = grp[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)
        ts = grp["tau_sqrt"].to_numpy(dtype=np.float64)
        posts = grp["post_pt_root_id"].to_numpy(dtype=np.int64)
        ii, jj = np.triu_indices(M, k=1)
        de = np.linalg.norm(xyz[ii] - xyz[jj], axis=1)
        dt = np.abs(ts[ii] - ts[jj])
        is_sib = posts[ii] == posts[jj]
        b_idx = np.digitize(de, bins_3d) - 1
        bin_ratios = []
        bin_weights = []
        for b in range(20):
            mb = b_idx == b
            if not np.any(mb):
                continue
            s_vals = dt[mb & is_sib]
            n_vals = dt[mb & (~is_sib)]
            if s_vals.size >= 3 and n_vals.size >= 10:
                ms_v = float(np.median(s_vals))
                mn_v = float(np.median(n_vals))
                if ms_v > 1e-6 and mn_v > 1e-6:
                    bin_ratios.append(math.log2(ms_v / mn_v))
                    bin_weights.append(float(s_vals.size))
        if sum(bin_weights) >= 10:
            w_arr = np.array(bin_weights)
            r_arr = np.array(bin_ratios)
            cell_log2_ratios.append(float(np.sum(w_arr * r_arr) / np.sum(w_arr)))
            cell_mtypes.append(str(grp["m_type_pre"].iloc[0]))

    c_l2 = np.array(cell_log2_ratios, dtype=np.float64)
    mu_h2 = float(np.mean(c_l2))
    se_h2 = float(np.std(c_l2, ddof=1) / math.sqrt(len(c_l2)))
    t_low_h2 = (mu_h2 + DELTA_EQ_10PCT_LOG2) / se_h2
    t_high_h2 = (DELTA_EQ_10PCT_LOG2 - mu_h2) / se_h2
    p_tost_h2 = float(max(stats.t.sf(t_low_h2, df=len(c_l2) - 1), stats.t.sf(t_high_h2, df=len(c_l2) - 1)))
    b_idx_h2 = rng.integers(0, len(c_l2), size=(n_boot, len(c_l2)))
    b_means_h2 = c_l2[b_idx_h2].mean(axis=1)
    ci_geomean_h2 = [float(2.0 ** np.percentile(b_means_h2, 2.5)), float(2.0 ** np.percentile(b_means_h2, 97.5))]

    ptc_l2 = c_l2[np.array(cell_mtypes) == "PTC"]
    dtc_l2 = c_l2[np.array(cell_mtypes) == "DTC"]

    asym_arr = np.array(asym_branch_dr, dtype=np.float64)

    # --- H3: Proximal Trunk Myelination + Branch-Point Delay Hybrid Model & Direct VORTEX Myelin Check ---
    fit_hyb_adj = ols_cr1(
        np.log2(ptc_dtc["D_tau_hyb_us"].to_numpy()),
        np.column_stack([np.ones(len(ptc_dtc)), is_dtc, np.log2(ptc_dtc["D_E_um"].to_numpy()), np.log2(ptc_dtc["k"].to_numpy()), np.log2(ptc_dtc["mean_L_pre_um"].to_numpy())]),
        ptc_dtc["pre_id"].to_numpy(),
        ["intercept_PTC", "DTC_vs_PTC_oct", "log2_DE", "log2_k", "log2_Lpre"],
    )
    b_hyb = fit_hyb_adj["terms"]["DTC_vs_PTC_oct"]["beta"]
    se_hyb = fit_hyb_adj["terms"]["DTC_vs_PTC_oct"]["se_cr1"]
    df_hyb = fit_hyb_adj["df_t"]
    t_lo_h3 = (b_hyb + DELTA_EQ_15PCT_LOG2) / se_hyb
    t_hi_h3 = (DELTA_EQ_15PCT_LOG2 - b_hyb) / se_hyb
    p_tost_h3 = float(max(stats.t.sf(t_lo_h3, df=df_hyb), stats.t.sf(t_hi_h3, df=df_hyb)))

    # Direct VORTEX manual myelination check on column interneurons carrying tag == 't'
    nuc_df = pd.read_parquet(microns_dir / "nucleus_detection_v0_v1412.parquet", columns=["id", "pt_root_id"])
    my_df = pd.read_parquet(microns_dir / "vortex_manual_myelination_v0_v1412.parquet", columns=["pt_root_id", "tag", "pt_position_x", "pt_position_y", "pt_position_z"])
    col_inh = ct[ct["m_type"].isin(["PTC", "DTC", "ITC", "STC"])][["cell_id", "pt_root_id", "m_type"]].rename(columns={"pt_root_id": "col_root_id"})
    my_col = col_inh.merge(nuc_df, left_on="cell_id", right_on="id", how="inner").merge(my_df[my_df["tag"] == "t"], on="pt_root_id", how="inner")
    myelin_lca_upstream_fracs = []
    for col_rid, mgrp in my_col.groupby("col_root_id"):
        tr = trees.get(int(col_rid))
        if tr is None:
            continue
        ax_n = np.flatnonzero((tr["typ"] == 2) & np.isfinite(tr["plen"]))
        if ax_n.size == 0:
            continue
        mvox = mgrp[["pt_position_x", "pt_position_y", "pt_position_z"]].to_numpy(dtype=np.float64) * vox_scale
        mum = np.column_stack([mvox, np.ones(len(mvox))]) @ A_aff
        md, mnn = cKDTree(tr["pos"][ax_n]).query(mum)
        m_vtx = set(ax_n[mnn[md <= 10.0]].tolist())
        if not m_vtx:
            continue
        # Check across sibling pairs of this cell what fraction of myelinated vertices lie on soma->LCA trunk vs post-LCA branches
        sub_c = valid_syn[valid_syn["pre_pt_root_id"] == int(col_rid)]
        m_plen = tr["plen"][list(m_vtx)]
        c_lcas = cdf[cdf["pre_id"] == int(col_rid)]["median_L_trunk_um"].to_numpy()
        if len(c_lcas) > 0:
            med_lca_d = float(np.median(c_lcas))
            myelin_lca_upstream_fracs.append({
                "col_root_id": int(col_rid),
                "m_type": str(mgrp["m_type"].iloc[0]),
                "n_myelinated_pts_snapped": len(m_vtx),
                "median_myelin_path_from_soma_um": float(np.median(m_plen)),
                "median_sibling_LCA_trunk_um": med_lca_d,
                "n_connections": int(len(c_lcas)),
            })

    # --- H4: 3D Extracellular Spread D_E vs Postsynaptic Intracellular Dendritic Tree Geodesic Spread D_L_post_tree ---
    h4_df = cdf[(cdf["D_L_pre_um"] > 1e-6) & (cdf["D_E_um"] > 1e-6) & (cdf["D_L_post_tree_um"] > 1e-6)].copy()
    md4 = pd.get_dummies(h4_df["m_type_pre"], drop_first=True, dtype=float)
    X_h4 = np.column_stack([
        np.ones(len(h4_df)),
        np.log2(h4_df["D_E_um"].to_numpy()),
        np.log2(h4_df["D_L_post_tree_um"].to_numpy()),
        np.log2(h4_df["k"].to_numpy()),
        md4.to_numpy(),
    ])
    fit_h4 = ols_cr1(
        np.log2(h4_df["D_L_pre_um"].to_numpy()),
        X_h4,
        h4_df["pre_id"].to_numpy(),
        ["intercept", "log2_DE", "log2_DL_post_tree", "log2_k"] + [f"mtype_{c}" for c in md4.columns],
    )
    # Linear contrast c = [0, +1, -1, 0, ...]: beta_{log2_DE} - beta_{log2_DL_post_tree}
    c_vec = np.zeros(X_h4.shape[1], dtype=np.float64)
    c_vec[1] = 1.0
    c_vec[2] = -1.0
    diff_h4 = float(c_vec @ fit_h4["_beta"])
    se_diff_h4 = math.sqrt(max(float(c_vec @ fit_h4["_vcov"] @ c_vec), 1e-30))
    t_diff_h4 = diff_h4 / se_diff_h4
    p_diff_h4 = float(2.0 * stats.t.sf(abs(t_diff_h4), df=fit_h4["df_t"]))

    # Discordant cross-branch postsynaptic stratum where D_L_post_tree >= 2.0 * D_E
    disc = h4_df[h4_df["D_L_post_tree_um"] >= 2.0 * h4_df["D_E_um"]].copy()
    r_disc_de = float(stats.spearmanr(disc["D_L_pre_um"], disc["D_E_um"]).statistic) if len(disc) >= 10 else 0.0
    r_disc_dp = float(stats.spearmanr(disc["D_L_pre_um"], disc["D_L_post_tree_um"]).statistic) if len(disc) >= 10 else 0.0

    # --- H5: Mammalian Cortical k >= 4 Pre+Post Loop Covariance rho_cov(L_pre, L_post) ---
    h5_df = cdf[(cdf["k"] >= 4) & cdf["rho_cov"].notna()].copy()
    fit_h5 = ols_cr1(
        h5_df["rho_cov"].to_numpy(),
        np.ones((len(h5_df), 1), dtype=np.float64),
        h5_df["pre_id"].to_numpy(),
        ["mean_rho_cov"],
    )
    h5_by_mtype = {}
    for mt in ["PTC", "DTC", "ITC", "STC"]:
        sm_df = h5_df[h5_df["m_type_pre"] == mt]
        if len(sm_df) >= 5:
            h5_by_mtype[mt] = {
                "n_connections": int(len(sm_df)),
                "n_presyn_cells": int(sm_df["pre_id"].nunique()),
                "mean_rho_cov": float(sm_df["rho_cov"].mean()),
                "median_rho_cov": float(sm_df["rho_cov"].median()),
                "frac_abs_r_gt_080": float(np.mean(np.abs(sm_df["r_pear"].dropna()) > 0.80)),
            }

    # Primary Holm-Bonferroni m = 5 family
    raw_p5 = [
        fit_full["terms"]["log2_DE"]["p_two_sided"],
        p_tost_h2,
        p_tost_h3,
        p_diff_h4,
        fit_h5["terms"]["mean_rho_cov"]["p_two_sided"],
    ]
    holm_p5 = holm_bonferroni(raw_p5)

    def clean_fit(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    out = {
        "study": "KONU-16 Study 97: Mammalian Cortical Column Axonal Calibre Delay, LCA Trunk/Myelin Cancellation, Postsynaptic Dendritic Geodesic Spread & Pre+Post Loop Covariance (Resolving Zenodo Paper 2 Limitations #2, #6, #7, #9)",
        "pre_registration_sha256": "fc680fe2faeb57055bc5c1d5c06a41607b4da0d297692569238f4f8dea3635b3",
        "seed": SEED,
        "elapsed_sec": round(time.time() - t0, 2),
        "source_sha256": {
            "cell_types_csv": sha256_file(ct_path),
            "inhibitory_synapses_onto_column_csv": sha256_file(sy_path),
            "skeletons_swc_zip": sha256_file(swc_zip_path),
        },
        "dataset_summary": {
            "n_column_swc_trees_loaded": len(trees),
            "n_raw_inhibitory_synapses": int(N_syn),
            "n_dual_snapped_synapses_le_5um": int(len(valid_syn)),
            "max_affine_frame_residual_um": max_aff_err,
            "median_pre_snap_um": float(np.nanmedian(pre_snap)),
            "median_post_snap_um": float(np.nanmedian(post_snap)),
            "n_multisynapse_connections_k_ge_2": int(len(cdf)),
            "n_high_multiplicity_connections_k_ge_4": int((cdf["k"] >= 4).sum()),
        },
        "holm_bonferroni_family_m5": [
            {"id": "H1_calibre_delay_vs_3D_spread_scaling", "stat": fit_full["terms"]["log2_DE"]["beta"], "p_raw": raw_p5[0], "p_holm5": holm_p5[0], "significant_0p05": bool(holm_p5[0] < 0.05)},
            {"id": "H2_within_axon_sibling_vs_nonsibling_calibre_delay_TOST_10pct", "geomean_ratio": float(2.0 ** mu_h2), "p_raw": raw_p5[1], "p_holm5": holm_p5[1], "significant_0p05": bool(holm_p5[1] < 0.05)},
            {"id": "H3_hybrid_myelin_branch_delay_DTC_vs_PTC_TOST_15pct", "adj_DTC_over_PTC_fold": float(2.0 ** b_hyb), "p_raw": raw_p5[2], "p_holm5": holm_p5[2], "significant_0p05": bool(holm_p5[2] < 0.05)},
            {"id": "H4_extracellular_3D_DE_vs_intracellular_dendritic_geodesic_contrast", "beta_diff_DE_minus_DLpost": diff_h4, "p_raw": raw_p5[3], "p_holm5": holm_p5[3], "significant_0p05": bool(holm_p5[3] < 0.05)},
            {"id": "H5_mammalian_k_ge_4_pre_plus_post_loop_covariance", "mean_rho_cov": fit_h5["terms"]["mean_rho_cov"]["beta"], "p_raw": raw_p5[4], "p_holm5": holm_p5[4], "significant_0p05": bool(holm_p5[4] < 0.05)},
        ],
        "H1_calibre_weighted_delay_and_class_collapse": {
            "r2_m0_mtype_only": fit_m0["r2"],
            "r2_no_class_DE_k_Lpre": fit_no_cls["r2"],
            "r2_full_with_mtype": fit_full["r2"],
            "mtype_unique_r2_collapse_pct": mtype_r2_collapse_pct,
            "full_cr1_model": clean_fit(fit_full),
            "PTC_vs_DTC_calibre_delay": {
                "unadjusted_DTC_over_PTC_fold": float(2.0 ** fit_pd_raw["terms"]["DTC_vs_PTC_oct"]["beta"]),
                "unadjusted_p": fit_pd_raw["terms"]["DTC_vs_PTC_oct"]["p_two_sided"],
                "DE_adjusted_DTC_over_PTC_fold": float(2.0 ** fit_pd_adj["terms"]["DTC_vs_PTC_oct"]["beta"]),
                "DE_adjusted_ci95_fold": [float(2.0 ** x) for x in fit_pd_adj["terms"]["DTC_vs_PTC_oct"]["ci95"]],
                "DE_adjusted_p": fit_pd_adj["terms"]["DTC_vs_PTC_oct"]["p_two_sided"],
            },
            "manual_BC_vs_MC_calibre_delay": {
                "unadjusted_MC_over_BC_fold": float(2.0 ** fit_bm_raw["terms"]["MC_vs_BC_oct"]["beta"]),
                "unadjusted_p": fit_bm_raw["terms"]["MC_vs_BC_oct"]["p_two_sided"],
                "DE_adjusted_MC_over_BC_fold": float(2.0 ** fit_bm_adj["terms"]["MC_vs_BC_oct"]["beta"]),
                "DE_adjusted_ci95_fold": [float(2.0 ** x) for x in fit_bm_adj["terms"]["MC_vs_BC_oct"]["ci95"]],
                "DE_adjusted_p": fit_bm_adj["terms"]["MC_vs_BC_oct"]["p_two_sided"],
            },
            "per_mtype_cell_median_table": per_mtype_summary,
        },
        "H2_within_axon_calibre_delay_equivalence_and_branch_radius": {
            "n_interneurons_evaluated": int(len(c_l2)),
            "geomean_sibling_over_nonsibling_delay_ratio": float(2.0 ** mu_h2),
            "geomean_ci95": ci_geomean_h2,
            "median_cell_ratio": float(2.0 ** np.median(c_l2)),
            "PTC_geomean_ratio": float(2.0 ** np.mean(ptc_l2)) if len(ptc_l2) else None,
            "PTC_n_cells": int(len(ptc_l2)),
            "DTC_geomean_ratio": float(2.0 ** np.mean(dtc_l2)) if len(dtc_l2) else None,
            "DTC_n_cells": int(len(dtc_l2)),
            "t_tost_lower_10pct": float(t_low_h2),
            "t_tost_upper_10pct": float(t_high_h2),
            "p_tost_10pct": p_tost_h2,
            "asymmetric_post_LCA_branch_calibre_audit": {
                "n_asymmetric_sibling_pairs_dL_ge_10um": int(len(asym_arr)),
                "mean_r_long_minus_r_short_um": float(np.mean(asym_arr)) if len(asym_arr) else 0.0,
                "median_r_long_minus_r_short_um": float(np.median(asym_arr)) if len(asym_arr) else 0.0,
                "PTC_mean_dr_um": float(np.mean(asym_branch_by_mtype["PTC"])) if asym_branch_by_mtype["PTC"] else 0.0,
                "DTC_mean_dr_um": float(np.mean(asym_branch_by_mtype["DTC"])) if asym_branch_by_mtype["DTC"] else 0.0,
            },
        },
        "H3_LCA_trunk_myelination_and_branch_point_controls": {
            "overall_median_LCA_trunk_share": float(cdf["trunk_share"].median()),
            "overall_median_LCA_trunk_um": float(cdf["median_L_trunk_um"].median()),
            "overall_median_post_LCA_delta_branch_points": float(cdf["median_delta_nbp"].median()),
            "hybrid_4x_myelin_plus_30us_bp_DTC_vs_PTC_CR1": {
                "adjusted_DTC_over_PTC_fold": float(2.0 ** b_hyb),
                "adjusted_ci95_fold": [float(2.0 ** x) for x in fit_hyb_adj["terms"]["DTC_vs_PTC_oct"]["ci95"]],
                "p_diff_from_unity": fit_hyb_adj["terms"]["DTC_vs_PTC_oct"]["p_two_sided"],
                "p_tost_15pct_0p20oct": p_tost_h3,
            },
            "direct_vortex_manual_myelin_column_cells": myelin_lca_upstream_fracs,
        },
        "H4_extracellular_3D_vs_postsynaptic_dendritic_geodesic": {
            "horse_race_cr1": clean_fit(fit_h4),
            "contrast_beta_DE_minus_beta_DL_post_tree": {
                "diff": diff_h4,
                "se_cr1": se_diff_h4,
                "t_cr1": t_diff_h4,
                "p_two_sided": p_diff_h4,
            },
            "discordant_cross_branch_stratum_DLpost_ge_2x_DE": {
                "n_connections": int(len(disc)),
                "spearman_DLpre_vs_DE": r_disc_de,
                "spearman_DLpre_vs_DLpost_tree": r_disc_dp,
            },
        },
        "H5_mammalian_k_ge_4_pre_plus_post_loop_covariance": {
            "overall_cr1": clean_fit(fit_h5),
            "median_rho_cov": float(h5_df["rho_cov"].median()),
            "mean_delay_rho_cov_tau": float(h5_df["rho_cov_tau"].mean()),
            "frac_abs_pearson_r_gt_080": float(np.mean(np.abs(h5_df["r_pear"].dropna()) > 0.80)),
            "excitatory_targets_mean_rho_cov": float(h5_df[h5_df["valence_post"] == "Exc"]["rho_cov"].mean()),
            "inhibitory_targets_mean_rho_cov": float(h5_df[h5_df["valence_post"] == "Inh"]["rho_cov"].mean()),
            "by_mtype": h5_by_mtype,
        },
    }
    out_txt = json.dumps(out, indent=2) + chr(10)
    assert chr(36) not in out_txt
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(out_txt, encoding="utf-8")
    print("Completed Study 97 in", out["elapsed_sec"], "s ->", out_json)
    print(json.dumps(out["holm_bonferroni_family_m5"], indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zen-dir", type=Path, default=Path("/var/tmp/paper2_v3_ext/zen"))
    ap.add_argument("--microns-dir", type=Path, default=Path("/var/tmp/microns_2p_lab/data"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/alp/workspace/agent-hub/projects/noroloji/microns_column_calibre_lca_myelin_dendritic_geodesic_study97/study97_column_calibre_lca_results.json"))
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    run_study97(args.zen_dir, args.microns_dir, args.out_json, args.n_boot)
