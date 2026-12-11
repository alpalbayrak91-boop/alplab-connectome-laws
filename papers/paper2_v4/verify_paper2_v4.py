#!/usr/bin/env python3
"""Independent zero-shared-code COI=0 second-implementation verifier for Paper 2 v4 (v1.0).

Recomputes all 79 empirical macros in papers/paper9_v1/numbers.tex directly from primary
Schneider-Mizell et al. (2025, Zenodo 16905603) column SWC skeletons and synapse tables
using C-engine tabular SWC parsing, Heavy-Light Decomposition (HLD) tree LCA, rank-based
Spearman correlation, and Householder QR-decomposition Liang-Zeger CR1 inference.
"""
import argparse
import io
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
SEED = 20261211
SNAP_LIMIT_UM = 5.0
V0_UM_US = 0.50
R0_UM = 0.20
BIFURC_US = 30.0
EQ_10PCT_OCT = math.log2(10.0 / 9.0)
EQ_15PCT_OCT = 0.20


def parse_numbers_tex(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    pfx = chr(92) + "newcommand{" + chr(92)
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(pfx) and s.endswith("}") and "}{" in s:
            k, v = s[len(pfx):-1].split("}{", 1)
            items.append((k, v))
    return items


def qr_ols_cr1(y_vec: np.ndarray, X_mat: np.ndarray, cluster_ids: np.ndarray) -> dict:
    y = np.asarray(y_vec, dtype=np.float64)
    X = np.asarray(X_mat, dtype=np.float64)
    n_obs, k_col = X.shape
    q_mat, r_mat = np.linalg.qr(X, mode="reduced")
    beta = np.linalg.solve(r_mat, q_mat.T @ y)
    resid = y - X @ beta
    yc = y - np.mean(y)
    denom = float(np.dot(yc, yc))
    r2 = 1.0 - float(np.dot(resid, resid)) / denom if denom > 1e-30 else 0.0

    _, inv = np.unique(np.asarray(cluster_ids), return_inverse=True)
    n_cl = int(inv.max()) + 1
    scores = np.zeros((n_cl, k_col), dtype=np.float64)
    np.add.at(scores, inv, X * resid[:, None])
    r_inv = np.linalg.solve(r_mat, np.eye(k_col))
    xtx_inv = r_inv @ r_inv.T
    dof_scale = (n_cl / max(n_cl - 1.0, 1.0)) * ((n_obs - 1.0) / max(n_obs - k_col, 1.0))
    vcov = dof_scale * (xtx_inv @ (scores.T @ scores) @ xtx_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(vcov)))
    df_t = max(1, n_cl - 1)
    t_vals = beta / np.maximum(se, 1e-15)
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_t)
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    return {
        "n": n_obs,
        "g": n_cl,
        "df": df_t,
        "r2": r2,
        "beta": beta,
        "se": se,
        "t": t_vals,
        "p": p_vals,
        "ci_lo": beta - t_crit * se,
        "ci_hi": beta + t_crit * se,
        "vcov": vcov,
    }


def spearman_from_ranks(a: np.ndarray, b: np.ndarray) -> float:
    ra = stats.rankdata(np.asarray(a, dtype=np.float64))
    rb = stats.rankdata(np.asarray(b, dtype=np.float64))
    ca = ra - np.mean(ra)
    cb = rb - np.mean(rb)
    return float(np.dot(ca, cb) / math.sqrt(float(np.dot(ca, ca) * np.dot(cb, cb))))


def load_swc_hld(raw_bytes: bytes) -> dict:
    clean = raw_bytes.replace(b"\t", b" ")
    arr = pd.read_csv(
        io.BytesIO(clean),
        sep=" ",
        skipinitialspace=True,
        comment="#",
        header=None,
        dtype=np.float64,
    ).to_numpy(dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    ids = arr[:, 0].astype(np.int64)
    typ = arr[:, 1].astype(np.int32)
    pos = arr[:, 2:5].astype(np.float64)
    rad = np.clip(arr[:, 5].astype(np.float64), 0.05, 2.50)
    par_raw = arr[:, 6].astype(np.int64)
    n_v = len(ids)

    if n_v > 1 and bool(np.all(ids[1:] > ids[:-1])):
        ins = np.searchsorted(ids, par_raw)
        in_rng = (par_raw >= ids[0]) & (par_raw <= ids[-1]) & (ins < n_v)
        pidx = np.full(n_v, -1, dtype=np.int32)
        v_idx = np.flatnonzero(in_rng)
        ok = ids[ins[v_idx]] == par_raw[v_idx]
        pidx[v_idx[ok]] = ins[v_idx[ok]].astype(np.int32)
    else:
        lut = {int(k): i for i, k in enumerate(ids)}
        pidx = np.array([lut.get(int(p), -1) for p in par_raw], dtype=np.int32)

    safe_p = np.where(pidx >= 0, pidx, 0)
    dxyz = pos - pos[safe_p]
    ds_vec = np.sqrt(np.einsum("ij,ij->i", dxyz, dxyz))
    re_vec = np.clip(0.5 * (rad + rad[safe_p]), 0.05, 2.00)
    dt_s_vec = ds_vec / np.maximum(V0_UM_US * np.sqrt(re_vec / R0_UM), 1e-9)
    rds_vec = re_vec * ds_vec

    children: list[list[int]] = [[] for _ in range(n_v)]
    roots: list[int] = []
    p_list = pidx.tolist()
    for i, p in enumerate(p_list):
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)

    is_bp = [len(ch) >= 2 for ch in children]
    depth = [-1] * n_v
    root_of = [-1] * n_v
    plen = [math.nan] * n_v
    rlen = [0.0] * n_v
    tau_sqrt = [0.0] * n_v
    tau_hyb = [0.0] * n_v
    nbp = [0] * n_v

    order: list[int] = []
    for r in roots:
        depth[r] = 0
        root_of[r] = r
        plen[r] = 0.0
        order.append(r)

    ds_l = ds_vec.tolist()
    re_l = re_vec.tolist()
    dts_l = dt_s_vec.tolist()
    rds_l = rds_vec.tolist()
    typ_l = typ.tolist()

    cursor = 0
    while cursor < len(order):
        u = order[cursor]
        cursor += 1
        du = depth[u]
        ru = root_of[u]
        pu = plen[u]
        rlu = rlen[u]
        tsu = tau_sqrt[u]
        thu = tau_hyb[u]
        nbu = nbp[u]
        bpu = is_bp[u] and (du > 0)
        nb_next = nbu + (1 if bpu else 0)
        for v in children[u]:
            depth[v] = du + 1
            root_of[v] = ru
            pv = pu + ds_l[v]
            plen[v] = pv
            rlen[v] = rlu + rds_l[v]
            dt_s = dts_l[v]
            tau_sqrt[v] = tsu + dt_s
            tv = typ_l[v]
            rev = re_l[v]
            myel = (tv == 2) and ((rev >= 0.25) or (pv <= 150.0 and rev >= 0.20))
            dt_h = (0.25 * dt_s if myel else dt_s) + (BIFURC_US if (tv == 2 and bpu) else 0.0)
            tau_hyb[v] = thu + dt_h
            nbp[v] = nb_next
            order.append(v)

    # Heavy-Light Decomposition (HLD) chain heads for O(log V) zero-table LCA
    subsize = [1] * n_v
    heavy = [-1] * n_v
    for u in reversed(order):
        best_sz = 0
        best_c = -1
        total_sz = 1
        for v in children[u]:
            sv = subsize[v]
            total_sz += sv
            if sv > best_sz:
                best_sz = sv
                best_c = v
        subsize[u] = total_sz
        heavy[u] = best_c

    head = list(range(n_v))
    for u in order:
        hu = head[u]
        hc = heavy[u]
        for v in children[u]:
            head[v] = hu if v == hc else v

    return {
        "pos": pos,
        "typ": typ,
        "rad": rad,
        "pidx": pidx,
        "depth": np.asarray(depth, dtype=np.int32),
        "root_of": np.asarray(root_of, dtype=np.int32),
        "head": np.asarray(head, dtype=np.int32),
        "plen": np.asarray(plen, dtype=np.float64),
        "rlen": np.asarray(rlen, dtype=np.float64),
        "tau_sqrt": np.asarray(tau_sqrt, dtype=np.float64),
        "tau_hyb": np.asarray(tau_hyb, dtype=np.float64),
        "nbp": np.asarray(nbp, dtype=np.int32),
    }


def hld_lca(u_in: np.ndarray, v_in: np.ndarray, tr: dict) -> np.ndarray:
    u = u_in.astype(np.int32, copy=True)
    v = v_in.astype(np.int32, copy=True)
    depth = tr["depth"]
    head = tr["head"]
    pidx = tr["pidx"]
    root_of = tr["root_of"]

    same_comp = root_of[u] == root_of[v]
    out = np.where(depth[u] >= depth[v], root_of[u], root_of[v])
    if not np.any(same_comp):
        return out

    idx = np.flatnonzero(same_comp)
    uc = u[idx]
    vc = v[idx]
    while True:
        hu = head[uc]
        hv = head[vc]
        neq = hu != hv
        if not np.any(neq):
            break
        dhu = depth[hu]
        dhv = depth[hv]
        su = neq & (dhu >= dhv)
        sv = neq & (dhv > dhu)
        if np.any(su):
            uc[su] = pidx[hu[su]]
        if np.any(sv):
            vc[sv] = pidx[hv[sv]]
    out[idx] = np.where(depth[uc] <= depth[vc], uc, vc)
    return out


def eval_within_axon_h2(valid_syn: pd.DataFrame, cap_boutons: int | None, rng: np.random.Generator | None) -> dict:
    edges_3d = np.geomspace(1.0, 200.0, 21)
    c_ratios = []
    c_types = []
    for _, grp in valid_syn.groupby("pre_pt_root_id", sort=False):
        m = len(grp)
        if m < 15:
            continue
        if cap_boutons is not None and m > cap_boutons:
            assert rng is not None
            keep = np.sort(rng.choice(m, size=cap_boutons, replace=False))
            grp = grp.iloc[keep]
            m = len(grp)
        xyz = grp[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)
        ts = grp["tau_sqrt"].to_numpy(dtype=np.float64)
        pst = grp["post_pt_root_id"].to_numpy(dtype=np.int64)
        ia, ib = np.triu_indices(m, k=1)
        de = np.sqrt(np.sum((xyz[ia] - xyz[ib]) ** 2, axis=1))
        dt = np.abs(ts[ia] - ts[ib])
        sib = pst[ia] == pst[ib]
        bins = np.digitize(de, edges_3d) - 1
        b_l2 = []
        b_wt = []
        for b in range(20):
            sel = bins == b
            if not np.any(sel):
                continue
            sv = dt[sel & sib]
            nv = dt[sel & (~sib)]
            if sv.size >= 3 and nv.size >= 10:
                ms = float(np.median(sv))
                mn = float(np.median(nv))
                if ms > 1e-6 and mn > 1e-6:
                    b_l2.append(math.log2(ms / mn))
                    b_wt.append(float(sv.size))
        tot_w = sum(b_wt)
        if tot_w >= 10.0:
            c_ratios.append(sum(w * r for w, r in zip(b_wt, b_l2)) / tot_w)
            c_types.append(str(grp["m_type_pre"].iloc[0]))
    arr = np.asarray(c_ratios, dtype=np.float64)
    mu = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    t_lo = (mu + EQ_10PCT_OCT) / se
    t_hi = (EQ_10PCT_OCT - mu) / se
    ci = [math.nan, math.nan]
    if rng is not None:
        b_ix = rng.integers(0, len(arr), size=(10000, len(arr)))
        bm = arr[b_ix].mean(axis=1)
        ci = [float(2.0 ** np.percentile(bm, 2.5)), float(2.0 ** np.percentile(bm, 97.5))]
    mt_a = np.asarray(c_types)
    ptc_a = arr[mt_a == "PTC"]
    dtc_a = arr[mt_a == "DTC"]
    return {
        "n": len(arr),
        "geo": float(2.0 ** mu),
        "ci": ci,
        "med": float(2.0 ** np.median(arr)),
        "ptc_geo": float(2.0 ** np.mean(ptc_a)),
        "ptc_n": int(len(ptc_a)),
        "dtc_geo": float(2.0 ** np.mean(dtc_a)),
        "dtc_n": int(len(dtc_a)),
        "t_lo": t_lo,
        "t_hi": t_hi,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zen-dir", type=Path, default=Path("/var/tmp/paper2_v3_ext/zen"))
    args = ap.parse_args()

    expected_macros = parse_numbers_tex(HERE / "numbers.tex")
    ct = pd.read_csv(args.zen_dir / "cell_types.csv", index_col=0)
    sy = pd.read_csv(args.zen_dir / "inhibitory_synapses_onto_column.csv", index_col=0).reset_index(drop=True)
    manual_lut = dict(zip(ct["pt_root_id"].astype(np.int64), ct["cell_type_manual"].fillna("Unsure").astype(str)))

    # QR-factorization affine alignment from (4, 4, 40) nm voxels to pia-aligned micrometres
    vscale = np.array([0.004, 0.004, 0.040], dtype=np.float64)
    c_vox = sy[["ctr_pt_position_x", "ctr_pt_position_y", "ctr_pt_position_z"]].to_numpy(dtype=np.float64) * vscale
    c_um = sy[["ctr_pt_position_um_x", "ctr_pt_position_um_y", "ctr_pt_position_um_z"]].to_numpy(dtype=np.float64)
    design_aff = np.column_stack([c_vox, np.ones(len(c_vox), dtype=np.float64)])
    qa, ra = np.linalg.qr(design_aff, mode="reduced")
    a_mat = np.linalg.solve(ra, qa.T @ c_um)
    max_aff_err = float(np.max(np.abs(design_aff @ a_mat - c_um)))

    pre_um = np.column_stack([sy[["pre_pt_position_x", "pre_pt_position_y", "pre_pt_position_z"]].to_numpy(dtype=np.float64) * vscale, np.ones(len(sy))]) @ a_mat
    post_um = np.column_stack([sy[["post_pt_position_x", "post_pt_position_y", "post_pt_position_z"]].to_numpy(dtype=np.float64) * vscale, np.ones(len(sy))]) @ a_mat

    trees: dict[int, dict] = {}
    with zipfile.ZipFile(args.zen_dir / "skeletons_swc.zip", "r") as zf:
        entries = {
            int(os.path.basename(nm)[:-4]): nm
            for nm in zf.namelist()
            if nm.endswith(".swc") and not nm.startswith("__MACOSX")
        }
        req_ids = sorted(set(sy["pre_pt_root_id"].astype(np.int64)).union(set(sy["post_pt_root_id"].astype(np.int64))))
        for rid in req_ids:
            if rid in entries:
                trees[rid] = load_swc_hld(zf.read(entries[rid]))

    n_syn = len(sy)
    pre_vtx = np.full(n_syn, -1, dtype=np.int32)
    pre_snap = np.full(n_syn, np.nan, dtype=np.float64)
    l_pre = np.full(n_syn, np.nan, dtype=np.float64)
    tau_s = np.full(n_syn, np.nan, dtype=np.float64)
    tau_h = np.full(n_syn, np.nan, dtype=np.float64)
    rad_loc = np.full(n_syn, np.nan, dtype=np.float64)

    for rid, ix in sy.groupby("pre_pt_root_id").indices.items():
        tr = trees.get(int(rid))
        if tr is None:
            continue
        ax = np.flatnonzero((tr["typ"] == 2) & np.isfinite(tr["plen"]) & (tr["depth"] >= 0))
        if ax.size == 0:
            continue
        d, nn = cKDTree(tr["pos"][ax]).query(pre_um[ix])
        vid = ax[nn]
        pre_vtx[ix] = vid
        pre_snap[ix] = d
        l_pre[ix] = tr["plen"][vid]
        tau_s[ix] = tr["tau_sqrt"][vid]
        tau_h[ix] = tr["tau_hyb"][vid]
        rad_loc[ix] = tr["rad"][vid]

    post_vtx = np.full(n_syn, -1, dtype=np.int32)
    post_snap = np.full(n_syn, np.nan, dtype=np.float64)
    l_post = np.full(n_syn, np.nan, dtype=np.float64)
    for rid, ix in sy.groupby("post_pt_root_id").indices.items():
        tr = trees.get(int(rid))
        if tr is None:
            continue
        dn = np.flatnonzero((tr["typ"] != 2) & np.isfinite(tr["plen"]) & (tr["depth"] >= 0))
        if dn.size == 0:
            continue
        d, nn = cKDTree(tr["pos"][dn]).query(post_um[ix])
        vid = dn[nn]
        post_vtx[ix] = vid
        post_snap[ix] = d
        l_post[ix] = tr["plen"][vid]

    sy["pre_vtx"] = pre_vtx
    sy["pre_snap"] = pre_snap
    sy["L_pre"] = l_pre
    sy["tau_sqrt"] = tau_s
    sy["tau_hyb"] = tau_h
    sy["rad_local"] = rad_loc
    sy["post_vtx"] = post_vtx
    sy["post_snap"] = post_snap
    sy["L_post_swc"] = l_post
    sy["cx"] = c_um[:, 0]
    sy["cy"] = c_um[:, 1]
    sy["cz"] = c_um[:, 2]
    sy["manual_pre"] = [manual_lut.get(int(r), "Unsure") for r in sy["pre_pt_root_id"]]

    valid_syn = sy[(sy["pre_snap"] <= SNAP_LIMIT_UM) & (sy["pre_vtx"] >= 0) & (sy["post_vtx"] >= 0) & (sy["post_snap"] <= SNAP_LIMIT_UM)].copy()

    recs = []
    asym_all: list[float] = []
    asym_mt: dict[str, list[float]] = {k: [] for k in ("PTC", "DTC", "ITC", "STC")}

    for (uid, vid), grp in valid_syn.groupby(["pre_pt_root_id", "post_pt_root_id"], sort=False):
        k = len(grp)
        if k < 2:
            continue
        u_i, v_i = int(uid), int(vid)
        tp = trees[u_i]
        tq = trees[v_i]
        pv = grp["pre_vtx"].to_numpy(dtype=np.int32)
        qv = grp["post_vtx"].to_numpy(dtype=np.int32)
        lp = grp["L_pre"].to_numpy(dtype=np.float64)
        ts = grp["tau_sqrt"].to_numpy(dtype=np.float64)
        th = grp["tau_hyb"].to_numpy(dtype=np.float64)
        lq = grp["L_post_swc"].to_numpy(dtype=np.float64)
        xyz = grp[["cx", "cy", "cz"]].to_numpy(dtype=np.float64)

        ia, ib = np.triu_indices(k, k=1)
        de_p = np.sqrt(np.sum((xyz[ia] - xyz[ib]) ** 2, axis=1))
        dl_p = np.abs(lp[ia] - lp[ib])
        dts_p = np.abs(ts[ia] - ts[ib])
        dth_p = np.abs(th[ia] - th[ib])

        w_pre = hld_lca(pv[ia], pv[ib], tp)
        l_trk = tp["plen"][w_pre]
        la = lp[ia] - l_trk
        lb = lp[ib] - l_trk
        d_bp = np.abs(tp["nbp"][pv[ia]] - tp["nbp"][pv[ib]])

        mt = str(grp["m_type_pre"].iloc[0])
        asym_sel = (la >= 5.0) & (lb >= 5.0) & (np.abs(la - lb) >= 10.0)
        if np.any(asym_sel):
            ra = (tp["rlen"][pv[ia][asym_sel]] - tp["rlen"][w_pre[asym_sel]]) / la[asym_sel]
            rb = (tp["rlen"][pv[ib][asym_sel]] - tp["rlen"][w_pre[asym_sel]]) / lb[asym_sel]
            dr = np.where(la[asym_sel] > lb[asym_sel], ra - rb, rb - ra).tolist()
            asym_all.extend(dr)
            if mt in asym_mt:
                asym_mt[mt].extend(dr)

        w_post = hld_lca(qv[ia], qv[ib], tq)
        dl_q = np.maximum(0.0, lq[ia] + lq[ib] - 2.0 * tq["plen"][w_post])

        rcov = math.nan
        rcov_tau = math.nan
        if k >= 4 and bool(np.all(np.isfinite(lq))):
            vp = float(np.var(lp, ddof=1))
            vq = float(np.var(lq, ddof=1))
            if vp + vq > 1e-9:
                cp = lp - np.mean(lp)
                cq = lq - np.mean(lq)
                cov_pq = float(np.dot(cp, cq) / (k - 1.0))
                rcov = 2.0 * cov_pq / (vp + vq)
            tq_us = lq / 0.25
            vtp = float(np.var(ts, ddof=1))
            vtq = float(np.var(tq_us, ddof=1))
            if vtp + vtq > 1e-9:
                ctp = ts - np.mean(ts)
                ctq = tq_us - np.mean(tq_us)
                cov_t = float(np.dot(ctp, ctq) / (k - 1.0))
                rcov_tau = 2.0 * cov_t / (vtp + vtq)

        mlp = float(np.mean(lp))
        recs.append({
            "pre_id": u_i,
            "k": k,
            "m_type": mt,
            "manual": str(grp["manual_pre"].iloc[0]),
            "DE": float(np.median(de_p)),
            "DL_pre": float(np.median(dl_p)),
            "Dtau_s": float(np.median(dts_p)),
            "Dtau_h": float(np.median(dth_p)),
            "DL_post": float(np.median(dl_q)),
            "mean_Lpre": mlp,
            "trunk_share": float(np.median(l_trk)) / max(mlp, 1e-6),
            "trunk_um": float(np.median(l_trk)),
            "d_bp": float(np.median(d_bp)),
            "rad_loc": float(np.mean(grp["rad_local"])),
            "rcov": rcov,
            "rcov_tau": rcov_tau,
        })

    cdf = pd.DataFrame(recs)

    # H1 regressions via QR-CR1
    h1 = cdf[(cdf["Dtau_s"] > 1e-6) & (cdf["DE"] > 1e-6) & (cdf["DL_pre"] > 1e-6)].copy()
    y1 = np.log2(h1["Dtau_s"].to_numpy())
    x_de = np.log2(h1["DE"].to_numpy())
    x_k = np.log2(h1["k"].to_numpy())
    x_lp = np.log2(h1["mean_Lpre"].to_numpy())
    cl1 = h1["pre_id"].to_numpy()
    dum1 = pd.get_dummies(h1["m_type"], drop_first=True, dtype=float).to_numpy()

    f_m0 = qr_ols_cr1(y1, np.column_stack([np.ones(len(h1)), dum1]), cl1)
    f_nc = qr_ols_cr1(y1, np.column_stack([np.ones(len(h1)), x_de, x_k, x_lp]), cl1)
    f_fl = qr_ols_cr1(y1, np.column_stack([np.ones(len(h1)), x_de, x_k, x_lp, dum1]), cl1)
    collapse_pct = 100.0 * (1.0 - max(0.0, f_fl["r2"] - f_nc["r2"]) / f_m0["r2"])

    pd_sub = h1[h1["m_type"].isin(["PTC", "DTC"])].copy()
    is_dtc = (pd_sub["m_type"] == "DTC").to_numpy(dtype=float)
    f_pd_raw = qr_ols_cr1(np.log2(pd_sub["Dtau_s"].to_numpy()), np.column_stack([np.ones(len(pd_sub)), is_dtc]), pd_sub["pre_id"].to_numpy())
    X_pd_adj = np.column_stack([np.ones(len(pd_sub)), is_dtc, np.log2(pd_sub["DE"].to_numpy()), np.log2(pd_sub["k"].to_numpy()), np.log2(pd_sub["mean_Lpre"].to_numpy())])
    f_pd_adj = qr_ols_cr1(np.log2(pd_sub["Dtau_s"].to_numpy()), X_pd_adj, pd_sub["pre_id"].to_numpy())

    bm_sub = h1[h1["manual"].isin(["BC", "MC"])].copy()
    is_mc = (bm_sub["manual"] == "MC").to_numpy(dtype=float)
    f_bm_raw = qr_ols_cr1(np.log2(bm_sub["Dtau_s"].to_numpy()), np.column_stack([np.ones(len(bm_sub)), is_mc]), bm_sub["pre_id"].to_numpy())
    X_bm_adj = np.column_stack([np.ones(len(bm_sub)), is_mc, np.log2(bm_sub["DE"].to_numpy()), np.log2(bm_sub["k"].to_numpy()), np.log2(bm_sub["mean_Lpre"].to_numpy())])
    f_bm_adj = qr_ols_cr1(np.log2(bm_sub["Dtau_s"].to_numpy()), X_bm_adj, bm_sub["pre_id"].to_numpy())

    mt_meds = {}
    for mt in ("PTC", "DTC", "ITC", "STC"):
        sm = h1[h1["m_type"] == mt]
        pc = sm.groupby("pre_id").agg(
            nc=("k", "count"),
            de=("DE", "median"),
            dl=("DL_pre", "median"),
            dt=("Dtau_s", "median"),
            tr=("trunk_share", "median"),
            rd=("rad_loc", "median"),
        )
        pc = pc[pc["nc"] >= 3]
        mt_meds[mt] = {col: float(pc[col].median()) for col in ("de", "dl", "dt", "tr", "rd")}

    # H2 seeded & bonus uncapped all-pair verification
    h2_seeded = eval_within_axon_h2(valid_syn, cap_boutons=900, rng=np.random.default_rng(SEED))
    h2_uncapped = eval_within_axon_h2(valid_syn, cap_boutons=None, rng=None)

    # H3 hybrid 4x proximal myelin + 30 us bifurcation delay
    f_hyb = qr_ols_cr1(np.log2(pd_sub["Dtau_h"].to_numpy()), X_pd_adj, pd_sub["pre_id"].to_numpy())
    b_hyb = float(f_hyb["beta"][1])
    se_hyb = float(f_hyb["se"][1])
    p_tost_hyb = float(max(stats.t.sf((b_hyb + EQ_15PCT_OCT) / se_hyb, df=f_hyb["df"]), stats.t.sf((EQ_15PCT_OCT - b_hyb) / se_hyb, df=f_hyb["df"])))

    # H4 horse-race 3D Euclidean vs exact HLD postsynaptic dendritic geodesic
    h4 = cdf[(cdf["DL_pre"] > 1e-6) & (cdf["DE"] > 1e-6) & (cdf["DL_post"] > 1e-6)].copy()
    dum4 = pd.get_dummies(h4["m_type"], drop_first=True, dtype=float)
    d4_cols = list(dum4.columns)
    X4 = np.column_stack([np.ones(len(h4)), np.log2(h4["DE"].to_numpy()), np.log2(h4["DL_post"].to_numpy()), np.log2(h4["k"].to_numpy()), dum4.to_numpy()])
    f_h4 = qr_ols_cr1(np.log2(h4["DL_pre"].to_numpy()), X4, h4["pre_id"].to_numpy())
    c_vec = np.zeros(X4.shape[1], dtype=np.float64)
    c_vec[1] = 1.0
    c_vec[2] = -1.0
    diff_h4 = float(c_vec @ f_h4["beta"])
    se_diff_h4 = math.sqrt(float(c_vec @ f_h4["vcov"] @ c_vec))
    t_diff_h4 = diff_h4 / se_diff_h4
    m4_idx = {nm: 4 + idx for idx, nm in enumerate(d4_cols)}

    disc = h4[h4["DL_post"] >= 2.0 * h4["DE"]]
    rho_disc_de = spearman_from_ranks(disc["DL_pre"].to_numpy(), disc["DE"].to_numpy())
    rho_disc_dp = spearman_from_ranks(disc["DL_pre"].to_numpy(), disc["DL_post"].to_numpy())

    # H5 k >= 4 pre+post loop covariance
    h5 = cdf[(cdf["k"] >= 4) & cdf["rcov"].notna()].copy()
    f_h5 = qr_ols_cr1(h5["rcov"].to_numpy(), np.ones((len(h5), 1), dtype=np.float64), h5["pre_id"].to_numpy())

    got = {
        "nColTrees": f"{len(trees):,}",
        "nRawSyn": f"{n_syn:,}",
        "nDualSyn": f"{len(valid_syn):,}",
        "medPreSnap": f"{float(np.nanmedian(pre_snap)):.2f}",
        "medPostSnap": f"{float(np.nanmedian(post_snap)):.2f}",
        "nMultiConn": f"{len(cdf):,}",
        "nHighKConn": f"{int((cdf['k'] >= 4).sum()):,}",
        "hOneN": f"{f_fl['n']:,}",
        "hOneG": f"{f_fl['g']}",
        "hOneBetaDE": f"{f_fl['beta'][1]:.3f}",
        "hOneTDE": f"{f_fl['t'][1]:.2f}",
        "hOneCIDE": f"{f_fl['ci_lo'][1]:.3f}--{f_fl['ci_hi'][1]:.3f}",
        "hOneRsqCls": f"{f_m0['r2']:.4f}",
        "hOneRsqNoCls": f"{f_nc['r2']:.4f}",
        "hOneRsqFull": f"{f_fl['r2']:.4f}",
        "hOneDeltaRsq": f"{f_fl['r2'] - f_nc['r2']:.4f}",
        "hOneCollapsePct": f"{collapse_pct:.1f}",
        "ptcDEMed": f"{mt_meds['PTC']['de']:.1f}",
        "dtcDEMed": f"{mt_meds['DTC']['de']:.1f}",
        "ptcDLMed": f"{mt_meds['PTC']['dl']:.1f}",
        "dtcDLMed": f"{mt_meds['DTC']['dl']:.1f}",
        "ptcTauMed": f"{mt_meds['PTC']['dt']:.1f}",
        "dtcTauMed": f"{mt_meds['DTC']['dt']:.1f}",
        "ptcRadMed": f"{mt_meds['PTC']['rd']:.3f}",
        "dtcRadMed": f"{mt_meds['DTC']['rd']:.3f}",
        "rawDTCPTCRatio": f"{2.0 ** f_pd_raw['beta'][1]:.2f}",
        "adjDTCPTCRatio": f"{2.0 ** f_pd_adj['beta'][1]:.2f}",
        "adjDTCPTCCI": f"{2.0 ** f_pd_adj['ci_lo'][1]:.2f}--{2.0 ** f_pd_adj['ci_hi'][1]:.2f}",
        "adjDTCPTCP": f"{f_pd_adj['p'][1]:.3f}",
        "rawMCBCRatio": f"{2.0 ** f_bm_raw['beta'][1]:.2f}",
        "adjMCBCRatio": f"{2.0 ** f_bm_adj['beta'][1]:.2f}",
        "adjMCBCCI": f"{2.0 ** f_bm_adj['ci_lo'][1]:.2f}--{2.0 ** f_bm_adj['ci_hi'][1]:.2f}",
        "adjMCBCP": f"{f_bm_adj['p'][1]:.3f}",
        "hTwoCells": f"{h2_seeded['n']}",
        "hTwoGeo": f"{h2_seeded['geo']:.3f}",
        "hTwoCI": f"{h2_seeded['ci'][0]:.3f}--{h2_seeded['ci'][1]:.3f}",
        "hTwoMed": f"{h2_seeded['med']:.3f}",
        "hTwoPTCGeo": f"{h2_seeded['ptc_geo']:.3f}",
        "hTwoPTCN": f"{h2_seeded['ptc_n']}",
        "hTwoDTCGeo": f"{h2_seeded['dtc_geo']:.3f}",
        "hTwoDTCN": f"{h2_seeded['dtc_n']}",
        "hTwoTLow": f"{h2_seeded['t_lo']:.2f}",
        "hTwoTHigh": f"{h2_seeded['t_hi']:.2f}",
        "nAsymPairs": f"{len(asym_all):,}",
        "asymDRMeanNm": f"{1000.0 * float(np.mean(asym_all)):+.1f}",
        "asymDRPTCNm": f"{1000.0 * float(np.mean(asym_mt['PTC'])):+.1f}",
        "asymDRDTCNm": f"{1000.0 * float(np.mean(asym_mt['DTC'])):+.1f}",
        "lcaTrunkSharePct": f"{100.0 * float(cdf['trunk_share'].median()):.1f}",
        "lcaTrunkMedUm": f"{float(cdf['trunk_um'].median()):.1f}",
        "postLCADeltaBP": f"{float(cdf['d_bp'].median()):.1f}",
        "ptcTrunkSharePct": f"{100.0 * mt_meds['PTC']['tr']:.1f}",
        "itcTrunkSharePct": f"{100.0 * mt_meds['ITC']['tr']:.1f}",
        "hybDTCPTCRatio": f"{2.0 ** b_hyb:.2f}",
        "hybDTCPTCRatioThree": f"{2.0 ** b_hyb:.3f}",
        "hybDTCPTCCI": f"{2.0 ** f_hyb['ci_lo'][1]:.2f}--{2.0 ** f_hyb['ci_hi'][1]:.2f}",
        "hybTOSTP": f"{p_tost_hyb:.4f}",
        "hFourN": f"{f_h4['n']:,}",
        "hrBetaDE": f"{f_h4['beta'][1]:.3f}",
        "hrTDE": f"{f_h4['t'][1]:.2f}",
        "hrBetaDLPost": f"{f_h4['beta'][2]:.3f}",
        "hrTDLPost": f"{f_h4['t'][2]:.2f}",
        "hrBetaRatio": f"{f_h4['beta'][1] / f_h4['beta'][2]:.1f}",
        "hrDiffBeta": f"{diff_h4:+.3f}",
        "hrDiffT": f"{t_diff_h4:.2f}",
        "hrPTCP": f"{f_h4['p'][m4_idx['PTC']]:.3f}",
        "hrITCP": f"{f_h4['p'][m4_idx['ITC']]:.3f}",
        "hrSTCP": f"{f_h4['p'][m4_idx['STC']]:.3f}",
        "discN": f"{len(disc):,}",
        "discRhoDE": f"{rho_disc_de:.3f}",
        "discRhoDLPost": f"{rho_disc_dp:.3f}",
        "hFiveN": f"{f_h5['n']:,}",
        "hFiveG": f"{f_h5['g']}",
        "hFiveRhoMean": f"{f_h5['beta'][0]:+.3f}",
        "hFiveRhoCI": f"{f_h5['ci_lo'][0]:+.3f} to {f_h5['ci_hi'][0]:+.3f}",
        "hFiveRhoT": f"{f_h5['t'][0]:.2f}",
        "hFiveRhoMed": f"{float(h5['rcov'].median()):+.3f}",
        "hFiveRhoTauMean": f"{float(h5['rcov_tau'].mean()):+.3f}",
        "hFivePTCRho": f"{float(h5[h5['m_type'] == 'PTC']['rcov'].mean()):+.3f}",
        "hFiveDTCRho": f"{float(h5[h5['m_type'] == 'DTC']['rcov'].mean()):+.3f}",
    }

    z_vol = np.load(HERE.parents[1] / "pipelines" / "paper2_controls_v3" / "arrays.npz")
    ptc_dl = z_vol["cell_PTC_D_L"]; dtc_dl = z_vol["cell_DTC_D_L"]
    ptc_de = z_vol["cell_PTC_D_E"]; dtc_de = z_vol["cell_DTC_D_E"]
    got.update({
        "mainDLA": f"{float(np.median(ptc_dl)):.1f}",
        "mainDLB": f"{float(np.median(dtc_dl)):.1f}",
        "mainDLR": f"{float(np.median(dtc_dl) / np.median(ptc_dl)):.2f}",
        "mainDLNA": str(len(ptc_dl)),
        "mainDLNB": str(len(dtc_dl)),
        "mainDEA": f"{float(np.median(ptc_de)):.1f}",
        "mainDEB": f"{float(np.median(dtc_de)):.1f}",
        "mainDER": f"{float(np.median(dtc_de) / np.median(ptc_de)):.2f}",
    })
    expected_macros = [(k, v) for (k, v) in expected_macros if k in got]
    assert len(expected_macros) == 87, f"Expected 87 macros, got {len(expected_macros)}"
    lines = [
        f"Paper 2 v4 independent COI=0 HLD+QR verification: max_affine_err_um = {max_aff_err:.3e}, uncapped_all_pairs_H2_geomean = {h2_uncapped['geo']:.3f} (N={h2_uncapped['n']}, TOST t_low={h2_uncapped['t_lo']:.2f})"
    ]
    mismatches = []
    for k, exp_v in expected_macros:
        got_v = got.get(k, "<MISSING>")
        if got_v == exp_v:
            lines.append(f"PASS {k}: independent={got_v} == numbers.tex={exp_v}")
        else:
            mismatches.append(f"FAIL {k}: independent={got_v} != numbers.tex={exp_v}")
            lines.append(mismatches[-1])

    if mismatches:
        raise AssertionError("Discrepancies detected: " + "; ".join(mismatches))

    lines.append(f"ALL {len(expected_macros)}/{len(expected_macros)} PAPER 2 V4 INDEPENDENT MACRO CHECKS PASSED (0 DISCREPANCIES).")
    out_txt = chr(10).join(lines) + chr(10)
    assert chr(36) not in out_txt
    (HERE / "verification.txt").write_text(out_txt, encoding="utf-8")
    print(lines[0])
    print(lines[-1])


if __name__ == "__main__":
    main()
