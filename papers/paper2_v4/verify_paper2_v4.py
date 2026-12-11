#!/usr/bin/env python3
"""Verification script for the paper (version 4).

1. Recomputes the column-data numbers of Section 4.7 directly from the public column files of
   Schneider-Mizell et al. (Zenodo 10.5281/zenodo.16905603) with its own implementation
   (heavy-light decomposition for tree LCA, QR-based cluster-robust regression) and compares them
   with numbers.tex.
2. Compares the same macros with the output of the column pipeline
   (pipelines/paper9_column_calibre_lca_v1/study97_column_calibre_lca_results.json) where that
   output contains the quantity.
3. Recomputes the headline volume-wide macros from pipelines/paper2_controls_v3/arrays.npz.
Every column macro in numbers.tex must be checked; any mismatch raises an error.
Writes verification.txt.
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


def eval_within_axon_h2(valid_syn: pd.DataFrame, cap_boutons: int | None, rng: np.random.Generator | None, col: str = "tau_sqrt") -> dict:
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
        ts = grp[col].to_numpy(dtype=np.float64)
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
        "p_tost": float(max(stats.t.sf(t_lo, df=len(arr) - 1), stats.t.sf(t_hi, df=len(arr) - 1))),
        "ci_t": [float(2.0 ** (mu - stats.t.ppf(0.975, len(arr) - 1) * se)), float(2.0 ** (mu + stats.t.ppf(0.975, len(arr) - 1) * se))],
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
    asym_cell: list[int] = []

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
            asym_cell.extend([u_i] * len(dr))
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

    # ------------------------------------------------------------------ helpers for formatting as in make_tables_figs.py
    def f1(x: float) -> str:
        return f"{x:.1f}"

    def f2(x: float) -> str:
        return f"{x:.2f}"

    def fp(pv: float) -> str:
        return (f"{pv:.2f}" if pv >= 0.0095 else f"{pv:.3f}") if pv >= 0.001 else "<0.001"

    def fold(fit: dict, idx: int = 1) -> tuple[float, float, float, float]:
        return 2.0 ** fit["beta"][idx], 2.0 ** fit["ci_lo"][idx], 2.0 ** fit["ci_hi"][idx], float(fit["p"][idx])

    def fci(t4: tuple) -> str:
        return f"{f2(t4[1])}--{f2(t4[2])}"

    # path-length and sensitivity-model contrasts on the same connections as the delay contrasts
    y_dl_pd = np.log2(pd_sub["DL_pre"].to_numpy())
    y_dl_bm = np.log2(bm_sub["DL_pre"].to_numpy())
    one_pd = np.column_stack([np.ones(len(pd_sub)), is_dtc])
    one_bm = np.column_stack([np.ones(len(bm_sub)), is_mc])
    cl_pd = pd_sub["pre_id"].to_numpy()
    cl_bm = bm_sub["pre_id"].to_numpy()
    dl_pd_raw = fold(qr_ols_cr1(y_dl_pd, one_pd, cl_pd)); dl_pd_adj = fold(qr_ols_cr1(y_dl_pd, X_pd_adj, cl_pd))
    dl_bm_raw = fold(qr_ols_cr1(y_dl_bm, one_bm, cl_bm)); dl_bm_adj = fold(qr_ols_cr1(y_dl_bm, X_bm_adj, cl_bm))
    dt_pd_raw = fold(f_pd_raw); dt_pd_adj = fold(f_pd_adj); dt_bm_raw = fold(f_bm_raw); dt_bm_adj = fold(f_bm_adj)
    dh_pd_adj = fold(f_hyb)
    dh_bm_adj = fold(qr_ols_cr1(np.log2(bm_sub["Dtau_h"].to_numpy()), X_bm_adj, cl_bm))
    rr_pd = fold(qr_ols_cr1(np.log2(pd_sub["rad_loc"].to_numpy()), one_pd, cl_pd))

    # per-class cell medians (cells with >= 3 connections), as in Table 5
    tab = {}
    for mt in ("PTC", "DTC", "ITC", "STC"):
        sm = h1[h1["m_type"] == mt]
        pc = sm.groupby("pre_id").agg(nc=("k", "count"), de=("DE", "median"), dl=("DL_pre", "median"), dt=("Dtau_s", "median"),
                                      rd=("rad_loc", "median"), tr=("trunk_share", "median"))
        pc = pc[pc["nc"] >= 3]
        tab[mt] = {"cells": len(pc), "conns": len(sm), **{c_: float(pc[c_].median()) for c_ in ("de", "dl", "dt", "rd", "tr")}}

    # within-axon: model delay (as above) and path length, same seed and cap
    h2_L = eval_within_axon_h2(valid_syn, cap_boutons=None, rng=None, col="L_pre")   # all pairs, as in the text

    # branch radius at the level of cells (cells with >= 10 asymmetric pairs)
    adf = pd.DataFrame({"cell": asym_cell, "dr": asym_all})
    cg = adf.groupby("cell")["dr"].agg(["mean", "size"])
    cg = cg[cg["size"] >= 10]["mean"].to_numpy()
    br_m = float(np.mean(cg)); br_h = float(stats.t.ppf(0.975, len(cg) - 1) * np.std(cg, ddof=1) / math.sqrt(len(cg)))

    # target-dendrite distance
    y4 = np.log2(h4["DL_pre"].to_numpy())
    r2_de = qr_ols_cr1(y4, np.column_stack([np.ones(len(h4)), np.log2(h4["DE"].to_numpy()), np.log2(h4["k"].to_numpy())]), h4["pre_id"].to_numpy())["r2"]
    r2_dp = qr_ols_cr1(y4, np.column_stack([np.ones(len(h4)), np.log2(h4["DL_post"].to_numpy()), np.log2(h4["k"].to_numpy())]), h4["pre_id"].to_numpy())["r2"]
    pdp = pd_sub[pd_sub["DL_post"] > 1e-6]
    X_pdp = np.column_stack([np.ones(len(pdp)), (pdp["m_type"] == "DTC").to_numpy(dtype=float), np.log2(pdp["DL_post"].to_numpy()),
                             np.log2(pdp["k"].to_numpy()), np.log2(pdp["mean_Lpre"].to_numpy())])
    dl_adj_post = fold(qr_ols_cr1(np.log2(pdp["DL_pre"].to_numpy()), X_pdp, pdp["pre_id"].to_numpy()))

    xt = pd.crosstab(ct["m_type"], ct["cell_type_manual"])
    n_k2 = len(cdf)
    got = {
        "crSynRaw": f"{n_syn:,}", "crSynDual": f"{len(valid_syn):,}",
        "crPreSnap": f2(float(np.nanmedian(pre_snap))), "crPostSnap": f2(float(np.nanmedian(post_snap))),
        "crConn": f"{n_k2:,}", "crConnZero": f"{n_k2 - len(h1):,}",
        "crRadPTC": f"{tab['PTC']['rd']:.3f}", "crRadDTC": f"{tab['DTC']['rd']:.3f}",
        "crRadRatio": f2(rr_pd[0]), "crRadRatioCI": fci(rr_pd),
        "crTauPTC": f"{tab['PTC']['dt']:.0f}", "crTauDTC": f"{tab['DTC']['dt']:.0f}",
        "crDLRaw": f2(dl_pd_raw[0]), "crDTRaw": f2(dt_pd_raw[0]),
        "crDLAdj": f2(dl_pd_adj[0]), "crDLAdjCI": fci(dl_pd_adj),
        "crDTAdj": f2(dt_pd_adj[0]), "crDTAdjCI": fci(dt_pd_adj), "crDTAdjP": fp(dt_pd_adj[3]),
        "crDHAdj": f2(dh_pd_adj[0]), "crDHAdjCI": fci(dh_pd_adj),
        "crMBDLRaw": f2(dl_bm_raw[0]), "crMBDLAdj": f2(dl_bm_adj[0]), "crMBDLAdjCI": fci(dl_bm_adj),
        "crMBDTRaw": f2(dt_bm_raw[0]), "crMBDTAdj": f2(dt_bm_adj[0]), "crMBDTAdjCI": fci(dt_bm_adj), "crMBDTAdjP": fp(dt_bm_adj[3]),
        "crPTCn": str(int((ct["m_type"] == "PTC").sum())), "crBCasPTC": str(int(xt.loc["PTC", "BC"])),
        "crMCasDTC": str(int(xt.loc["DTC", "MC"])), "crDTCn": str(int((ct["m_type"] == "DTC").sum())),
        "crWAn": str(h2_uncapped["n"]), "crWAtau": f2(h2_uncapped["geo"]), "crWAtauCI": f"{f2(h2_uncapped['ci_t'][0])}--{f2(h2_uncapped['ci_t'][1])}",
        "crWAL": f2(h2_L["geo"]), "crWALCI": f"{f2(h2_L['ci_t'][0])}--{f2(h2_L['ci_t'][1])}",
        "crTrunkPct": f"{100.0 * float(cdf['trunk_share'].median()):.0f}", "crTrunkUm": f"{float(cdf['trunk_um'].median()):.0f}",
        "crBrPairs": f"{len(asym_all):,}", "crBrCells": str(len(cg)), "crBrNm": f1(1000 * br_m),
        "crBrCINm": f"{f1(1000 * (br_m - br_h))}--{f1(1000 * (br_m + br_h))}",
        "crGeoN": f"{f_h4['n']:,}", "crGeoRho": f2(spearman_from_ranks(h4["DE"].to_numpy(), h4["DL_post"].to_numpy())),
        "crGeoRatio": f1(float(np.median(h4["DL_post"].to_numpy() / h4["DE"].to_numpy()))),
        "crGeoRsqE": f2(r2_de), "crGeoRsqP": f2(r2_dp),
        "crGeoBE": f2(f_h4["beta"][1]), "crGeoBECI": f"{f2(f_h4['ci_lo'][1])}--{f2(f_h4['ci_hi'][1])}",
        "crGeoBP": f2(f_h4["beta"][2]), "crGeoBPCI": f"{f2(f_h4['ci_lo'][2])}--{f2(f_h4['ci_hi'][2])}",
        "crGeoDLAdj": f2(dl_adj_post[0]), "crGeoDLAdjCI": fci(dl_adj_post),
    }
    # statements made in words in the text
    assert h2_uncapped["p_tost"] < 0.001 and h2_L["p_tost"] < 0.001, "text says p < 0.001 for the within-axon equivalence test"
    assert int(xt.loc["PTC", "BC"]) == int((ct["m_type"] == "PTC").sum()), "text says all PTCs are labelled BC"

    # Tables 5 and 6 as printed
    tab_lines = (HERE / "tab_column_classes.tex").read_text(encoding="utf-8").replace("{,}", ",")
    for mt in ("PTC", "DTC", "STC", "ITC"):
        v = tab[mt]
        row = f"{mt} & {v['cells']} & {v['conns']:,} & {f1(v['de'])} & {f1(v['dl'])} & {v['dt']:.0f} & {v['rd']:.3f} & {100 * v['tr']:.0f}"
        got[f"Table5 row {mt}"] = row if row in tab_lines else "<row differs>"
    t6 = (HERE / "tab_column_contrasts.tex").read_text(encoding="utf-8")
    dh_pd_raw = fold(qr_ols_cr1(np.log2(pd_sub["Dtau_h"].to_numpy()), one_pd, cl_pd))
    dh_bm_raw = fold(qr_ols_cr1(np.log2(bm_sub["Dtau_h"].to_numpy()), one_bm, cl_bm))
    for lab, quad in [("path length", (dl_pd_raw, dl_pd_adj, dl_bm_raw, dl_bm_adj)), ("model delay", (dt_pd_raw, dt_pd_adj, dt_bm_raw, dt_bm_adj)),
                      ("sensitivity model", (dh_pd_raw, dh_pd_adj, dh_bm_raw, dh_bm_adj))]:
        row = lab + " & " + " & ".join(f"{f2(q[0])} ({fci(q)})" for q in quad)
        got[f"Table6 row {lab}"] = row if row in t6 else "<row differs>"

    # ------------------------------------------------------------------ comparison with numbers.tex
    expected = {k: v.replace("{,}", ",") for k, v in expected_macros}
    col_keys = [k for k in expected if k.startswith("cr")]
    missing = [k for k in col_keys if k not in got]
    assert not missing, f"column macros without an independent check: {missing}"
    lines = [f"Verification of paper2_v4 (version 4). Affine frame residual {max_aff_err:.1e} um; "
             f"uncapped within-axon geometric mean {h2_uncapped['geo']:.3f} over {h2_uncapped['n']} cells."]
    bad = []
    for k in col_keys:
        ok = got[k] == expected[k]
        lines.append(f"{'PASS' if ok else 'FAIL'} {k}: recomputed={got[k]} numbers.tex={expected[k]}")
        if not ok:
            bad.append(k)
    for k in [k for k in got if k.startswith("Table")]:
        ok = not got[k].startswith("<")
        lines.append(f"{'PASS' if ok else 'FAIL'} {k}: {got[k]}")
        if not ok:
            bad.append(k)

    # ------------------------------------------------------------------ comparison with the column pipeline output
    pj = HERE.parents[1] / "pipelines" / "paper9_column_calibre_lca_v1" / "study97_column_calibre_lca_results.json"
    if pj.exists():
        import json
        P = json.loads(pj.read_text(encoding="utf-8"))
        ds = P["dataset_summary"]; H1 = P["H1_calibre_weighted_delay_and_class_collapse"]
        H2 = P["H2_within_axon_calibre_delay_equivalence_and_branch_radius"]; H3 = P["H3_LCA_trunk_myelination_and_branch_point_controls"]
        H4 = P["H4_extracellular_3D_vs_postsynaptic_dendritic_geodesic"]
        mtt = {r_["m_type"]: r_ for r_ in H1["per_mtype_cell_median_table"]}
        pipe = {
            "crSynRaw": f"{ds['n_raw_inhibitory_synapses']:,}", "crSynDual": f"{ds['n_dual_snapped_synapses_le_5um']:,}",
            "crPreSnap": f2(ds["median_pre_snap_um"]), "crPostSnap": f2(ds["median_post_snap_um"]), "crConn": f"{ds['n_multisynapse_connections_k_ge_2']:,}",
            "crRadPTC": f"{mtt['PTC']['cell_median_terminal_radius_um']:.3f}", "crRadDTC": f"{mtt['DTC']['cell_median_terminal_radius_um']:.3f}",
            "crTauPTC": f"{mtt['PTC']['cell_median_D_tau_sqrt_us']:.0f}", "crTauDTC": f"{mtt['DTC']['cell_median_D_tau_sqrt_us']:.0f}",
            "crDTRaw": f2(H1["PTC_vs_DTC_calibre_delay"]["unadjusted_DTC_over_PTC_fold"]),
            "crDTAdj": f2(H1["PTC_vs_DTC_calibre_delay"]["DE_adjusted_DTC_over_PTC_fold"]),
            "crDTAdjCI": "--".join(f2(x) for x in H1["PTC_vs_DTC_calibre_delay"]["DE_adjusted_ci95_fold"]),
            "crDTAdjP": fp(H1["PTC_vs_DTC_calibre_delay"]["DE_adjusted_p"]),
            "crMBDTRaw": f2(H1["manual_BC_vs_MC_calibre_delay"]["unadjusted_MC_over_BC_fold"]),
            "crMBDTAdj": f2(H1["manual_BC_vs_MC_calibre_delay"]["DE_adjusted_MC_over_BC_fold"]),
            "crMBDTAdjCI": "--".join(f2(x) for x in H1["manual_BC_vs_MC_calibre_delay"]["DE_adjusted_ci95_fold"]),
            "crMBDTAdjP": fp(H1["manual_BC_vs_MC_calibre_delay"]["DE_adjusted_p"]),
            "crDHAdj": f2(H3["hybrid_4x_myelin_plus_30us_bp_DTC_vs_PTC_CR1"]["adjusted_DTC_over_PTC_fold"]),
            "crDHAdjCI": "--".join(f2(x) for x in H3["hybrid_4x_myelin_plus_30us_bp_DTC_vs_PTC_CR1"]["adjusted_ci95_fold"]),
            "crWAn": str(H2["n_interneurons_evaluated"]), "crWAtau": f2(H2["geomean_sibling_over_nonsibling_delay_ratio"]),
            "crTrunkPct": f"{100 * H3['overall_median_LCA_trunk_share']:.0f}", "crTrunkUm": f"{H3['overall_median_LCA_trunk_um']:.0f}",
            "crBrPairs": f"{H2['asymmetric_post_LCA_branch_calibre_audit']['n_asymmetric_sibling_pairs_dL_ge_10um']:,}",
            "crGeoN": f"{H4['horse_race_cr1']['n_obs']:,}",
            "crGeoBE": f2(H4["horse_race_cr1"]["terms"]["log2_DE"]["beta"]),
            "crGeoBECI": "--".join(f2(x) for x in H4["horse_race_cr1"]["terms"]["log2_DE"]["ci95"]),
            "crGeoBP": f2(H4["horse_race_cr1"]["terms"]["log2_DL_post_tree"]["beta"]),
            "crGeoBPCI": "--".join(f2(x) for x in H4["horse_race_cr1"]["terms"]["log2_DL_post_tree"]["ci95"]),
        }
        for k, v in pipe.items():
            ok = v == expected[k]
            lines.append(f"{'PASS' if ok else 'FAIL'} pipeline {k}: pipeline={v} numbers.tex={expected[k]}")
            if not ok:
                bad.append("pipeline " + k)

    # ------------------------------------------------------------------ headline volume-wide macros (version 3 outputs)
    z_vol = np.load(HERE.parents[1] / "pipelines" / "paper2_controls_v3" / "arrays.npz")
    ptc_dl = z_vol["cell_PTC_D_L"]; dtc_dl = z_vol["cell_DTC_D_L"]
    ptc_de = z_vol["cell_PTC_D_E"]; dtc_de = z_vol["cell_DTC_D_E"]
    vol = {
        "mainDLA": f"{float(np.median(ptc_dl)):.1f}", "mainDLB": f"{float(np.median(dtc_dl)):.1f}",
        "mainDLR": f"{float(np.median(dtc_dl) / np.median(ptc_dl)):.2f}", "mainDLNA": str(len(ptc_dl)), "mainDLNB": str(len(dtc_dl)),
        "mainDEA": f"{float(np.median(ptc_de)):.1f}", "mainDEB": f"{float(np.median(dtc_de)):.1f}",
        "mainDER": f"{float(np.median(dtc_de) / np.median(ptc_de)):.2f}",
    }
    for k, v in vol.items():
        ok = v == expected[k]
        lines.append(f"{'PASS' if ok else 'FAIL'} volume {k}: recomputed={v} numbers.tex={expected[k]}")
        if not ok:
            bad.append("volume " + k)
    # version-3 macros must be unchanged
    v3 = HERE.parents[0] / "paper2_v3" / "numbers.tex"
    if v3.exists():
        v3m = dict(parse_numbers_tex(v3))
        changed = [k for k, v in v3m.items() if dict(expected_macros).get(k) != v]
        lines.append(f"{'PASS' if not changed else 'FAIL'} version-3 macros unchanged: {len(v3m) - len(changed)}/{len(v3m)}")
        if changed:
            bad.append("v3 macros changed: " + ",".join(changed[:10]))

    n_checks = sum(1 for l_ in lines if l_.startswith(("PASS", "FAIL")))
    lines.append(f"{n_checks - len(bad)}/{n_checks} checks passed." + ("" if not bad else " FAILED: " + "; ".join(bad)))
    (HERE / "verification.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(l_ for l_ in lines if not l_.startswith("PASS")))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
