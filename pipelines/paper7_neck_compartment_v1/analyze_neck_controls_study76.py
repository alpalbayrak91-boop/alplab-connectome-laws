#!/usr/bin/env python3
import argparse, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

SEED = 20261211

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        rmax = max(rmax, val)
        adj[idx] = rmax
    return adj.tolist()

def stouffer_two_sided(p1: float, sign1: float, p2: float, sign2: float):
    s1 = 1.0 if sign1 >= 0 else -1.0
    s2 = 1.0 if sign2 >= 0 else -1.0
    z1 = s1 * float(stats.norm.isf(max(min(p1, 0.999999999999), 1e-300) / 2.0))
    z2 = s2 * float(stats.norm.isf(max(min(p2, 0.999999999999), 1e-300) / 2.0))
    z = (z1 + z2) / math.sqrt(2.0)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return z, p

def boot_mean_ci(arr: np.ndarray, rng: np.random.Generator, n_boot: int = 10000):
    arr = np.asarray(arr, dtype=float)
    if len(arr) < 2:
        v = float(arr[0]) if len(arr) == 1 else float("nan")
        return [v, v]
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]

def wilcoxon_two_sided(arr: np.ndarray) -> float:
    nz = np.asarray(arr, dtype=float)
    nz = nz[np.isfinite(nz) & (nz != 0.0)]
    if len(nz) < 5:
        return 1.0
    return float(stats.wilcoxon(nz, alternative="two-sided").pvalue)

def cr1_mean_vs_zero(vals: np.ndarray, clusters: np.ndarray):
    df = pd.DataFrame({"y": vals, "c": clusters})
    df = df[df["c"].fillna("").astype(str) != ""].copy()
    n = len(df)
    g_df = df.groupby("c")["y"]
    G = g_df.ngroups
    if G < 3 or n <= G:
        return {"mean": float(df["y"].mean()) if n else 0.0, "se_cr1": None, "t_cr1": None, "G": int(G), "p_two_sided": 1.0}
    mu = float(df["y"].mean())
    sums = g_df.apply(lambda s: float((s - mu).sum())).to_numpy()
    meat = float(np.sum(sums ** 2))
    scale = (G / (G - 1.0)) * ((n - 1.0) / max(n - 1.0, 1.0))
    var_mu = scale * meat / (n ** 2)
    se = math.sqrt(max(var_mu, 1e-30))
    t_stat = mu / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=G - 1))
    return {"mean": mu, "se_cr1": se, "t_cr1": t_stat, "G": int(G), "n_cells": int(n), "p_two_sided": p_val}

def perm_spearman(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = 10000):
    rx = stats.rankdata(x).astype(float)
    ry = stats.rankdata(y).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.sum(rx ** 2) * np.sum(ry ** 2)))
    if denom <= 0:
        return {"rho": 0.0, "p_perm": 1.0, "ci95": [0.0, 0.0], "n": int(len(x))}
    rho_obs = float(np.sum(rx * ry) / denom)
    cnt = 0
    for _ in range(n_boot):
        rp = rng.permutation(ry)
        r_val = float(np.sum(rx * rp) / denom)
        if abs(r_val) >= abs(rho_obs) - 1e-12:
            cnt += 1
    p_perm = float((cnt + 1) / (n_boot + 1))
    b_rhos = []
    n = len(x)
    for _ in range(min(n_boot, 4000)):
        ii = rng.integers(0, n, size=n)
        if len(np.unique(x[ii])) > 2 and len(np.unique(y[ii])) > 2:
            b_rhos.append(float(stats.spearmanr(x[ii], y[ii]).statistic))
    ci = [float(np.percentile(b_rhos, 2.5)), float(np.percentile(b_rhos, 97.5))] if b_rhos else [rho_obs, rho_obs]
    return {"rho": rho_obs, "p_perm": p_perm, "ci95": ci, "n": int(n)}

def agg_uv_edges(u: np.ndarray, v: np.ndarray, w: np.ndarray, N: int):
    if len(u) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    keys = u.astype(np.int64) * int(N) + v.astype(np.int64)
    order = np.argsort(keys)
    ks = keys[order]
    ws = w[order].astype(np.float64)
    diff = np.empty(len(ks), dtype=bool)
    diff[0] = True
    diff[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(diff)
    w_sum = np.add.reduceat(ws, starts)
    k_uniq = ks[starts]
    u_out = (k_uniq // int(N)).astype(np.int32)
    v_out = (k_uniq % int(N)).astype(np.int32)
    return u_out, v_out, w_sum

def build_adj(u: np.ndarray, v: np.ndarray, w: np.ndarray, denom: np.ndarray, N: int, th: int):
    uo, vo, wo = agg_uv_edges(u, v, w, N)
    keep = wo >= th
    uo, vo, wo = uo[keep], vo[keep], wo[keep]
    vals = wo / np.maximum(denom[vo].astype(np.float64), 1.0)
    return sp.csr_matrix((vals, (uo, vo)), shape=(N, N))

def eval_two_hop_matrix(A_step1: sp.csr_matrix, A_step2: sp.csr_matrix, src_idx: np.ndarray, gaba_int: np.ndarray, ach_int: np.ndarray, tgt_idx: np.ndarray, ctype: np.ndarray, hl: np.ndarray, rng: np.random.Generator, n_boot: int):
    AG2 = A_step2[gaba_int][:, tgt_idx]
    AA2 = A_step2[ach_int][:, tgt_idx]
    g1 = np.asarray(AG2.sum(axis=0)).ravel()
    a1 = np.asarray(AA2.sum(axis=0)).ravel()

    sg = np.asarray(A_step1[src_idx][:, gaba_int].sum(axis=0)).ravel()
    sa = np.asarray(A_step1[src_idx][:, ach_int].sum(axis=0)).ravel()
    fg = np.asarray(sg @ AG2).ravel()
    fa = np.asarray(sa @ AA2).ravel()

    ok = ((fg + fa) > 0) & ((g1 + a1) > 0)
    s2 = fg[ok] / (fg + fa)[ok]
    s1 = g1[ok] / (g1 + a1)[ok]
    ex = s2 - s1
    t_ok = tgt_idx[ok]

    df = pd.DataFrame({
        "idx": t_ok,
        "s2": s2,
        "s1": s1,
        "ex": ex,
        "ct": pd.Series(ctype[t_ok]).fillna("").astype(str).str.strip().to_numpy(),
        "hl": pd.Series(hl[t_ok]).fillna("").astype(str).str.strip().to_numpy(),
    })
    ct_df = df[df["ct"] != ""].groupby("ct")[["s2", "s1", "ex"]].mean()
    hl_counts = df[df["hl"] != ""].groupby("hl").size()
    valid_hls = hl_counts[hl_counts >= 3].index
    hl_df = df[df["hl"].isin(valid_hls)].groupby("hl")[["s2", "s1", "ex"]].mean()

    ct_ex = ct_df["ex"].to_numpy()
    ct_s2 = ct_df["s2"].to_numpy()
    ct_s1 = ct_df["s1"].to_numpy()
    hl_ex = hl_df["ex"].to_numpy()

    return {
        "n_cells": int(len(df)),
        "pooled_s2": float(fg.sum() / max((fg + fa).sum(), 1e-30)),
        "pooled_s1": float(g1.sum() / max((g1 + a1).sum(), 1e-30)),
        "cell_s2_mean": float(s2.mean()) if len(s2) else 0.0,
        "cell_s1_mean": float(s1.mean()) if len(s1) else 0.0,
        "cell_ex_mean": float(ex.mean()) if len(ex) else 0.0,
        "cell_ex_median": float(np.median(ex)) if len(ex) else 0.0,
        "cell_ex_wilcoxon_p": wilcoxon_two_sided(ex),
        "n_types": int(len(ct_df)),
        "type_s2_mean": float(ct_s2.mean()) if len(ct_s2) else 0.0,
        "type_s1_mean": float(ct_s1.mean()) if len(ct_s1) else 0.0,
        "type_ex_mean": float(ct_ex.mean()) if len(ct_ex) else 0.0,
        "type_ex_median": float(np.median(ct_ex)) if len(ct_ex) else 0.0,
        "type_ex_ci95": boot_mean_ci(ct_ex, rng, n_boot) if len(ct_ex) else [0.0, 0.0],
        "type_ex_wilcoxon_p": wilcoxon_two_sided(ct_ex),
        "type_pos_frac": float(np.mean(ct_ex > 0)) if len(ct_ex) else 0.0,
        "n_hemilineages": int(len(hl_df)),
        "hl_ex_mean": float(hl_ex.mean()) if len(hl_ex) else 0.0,
        "hl_ex_median": float(np.median(hl_ex)) if len(hl_ex) else 0.0,
        "hl_ex_ci95": boot_mean_ci(hl_ex, rng, n_boot) if len(hl_ex) else [0.0, 0.0],
        "hl_ex_wilcoxon_p": wilcoxon_two_sided(hl_ex),
        "hl_pos_frac": float(np.mean(hl_ex > 0)) if len(hl_ex) else 0.0,
        "cr1_hl_cluster": cr1_mean_vs_zero(df["ex"].to_numpy(), df["hl"].to_numpy()),
        "_ct_df": ct_df,
        "_hl_df": hl_df,
        "_cell_df": df,
    }

def strip_internal(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}

def analyze_dataset(ds_name: str, nodes: pd.DataFrame, edges: pd.DataFrame, role_col: str, nt_col: str, gt_col: str, ct_col: str, hl_col: str, manc_col: str, rng: np.random.Generator, n_boot: int, th: int = 5):
    N = len(nodes)
    cls = nodes[role_col].fillna("OTHER").astype(str).to_numpy()
    nt = nodes[nt_col].fillna("unclear").astype(str).str.lower().str.strip().to_numpy()
    gt_raw = nodes[gt_col].fillna("").astype(str).str.lower().str.strip().to_numpy()
    gt_clean = np.where(np.isin(gt_raw, ["", "nan", "none", "unknown", "na", "unclear"]), "", gt_raw)
    ctype = nodes[ct_col].fillna("").astype(str).str.strip().to_numpy()
    ctype = np.where(np.isin(ctype, ["nan", "None", "NA"]), "", ctype)
    hl = nodes[hl_col].fillna("").astype(str).str.strip().to_numpy()
    hl = np.where(np.isin(hl, ["nan", "None", "NA", "unknown", "0"]), "", hl)
    manc_ct = nodes[manc_col].fillna("").astype(str).str.strip().to_numpy()
    manc_ct = np.where(np.isin(manc_ct, ["nan", "None", "NA"]), "", manc_ct)

    idx = {k: np.where(cls == k)[0] for k in ["DN", "AN", "MN", "SA", "INT", "VSENS"]}
    dn_ach = idx["DN"][nt[idx["DN"]] == "acetylcholine"]
    gaba_int = idx["INT"][nt[idx["INT"]] == "gaba"]
    ach_int = idx["INT"][nt[idx["INT"]] == "acetylcholine"]

    u_all = edges["u"].to_numpy(dtype=np.int32)
    v_all = edges["v"].to_numpy(dtype=np.int32)
    cp_all = edges["pre_comp"].to_numpy(dtype=np.int8)
    cq_all = edges["post_comp"].to_numpy(dtype=np.int8)
    w_all = edges["count"].to_numpy(dtype=np.int32)

    tot_in = nodes["tot_in"].to_numpy(dtype=np.int64)
    in_dend = (nodes["in_dendrite"] + nodes["in_primary_dendrite"]).to_numpy(dtype=np.int64)
    in_dend_strict = nodes["in_dendrite"].to_numpy(dtype=np.int64)
    in_axon = nodes["in_axon"].to_numpy(dtype=np.int64)

    # 0. Total collapsed baseline matrix (exact match to Paper 4 v2)
    A_tot = build_adj(u_all, v_all, w_all, tot_in, N, th=th)
    base_an = eval_two_hop_matrix(A_tot, A_tot, dn_ach, gaba_int, ach_int, idx["AN"], ctype, hl, rng, n_boot)
    base_mn = eval_two_hop_matrix(A_tot, A_tot, dn_ach, gaba_int, ach_int, idx["MN"], ctype, hl, rng, n_boot)
    p_an_vs_mn_type = float(stats.mannwhitneyu(base_an["_ct_df"]["ex"], base_mn["_ct_df"]["ex"], alternative="two-sided").pvalue)
    p_an_vs_mn_hl = float(stats.mannwhitneyu(base_an["_hl_df"]["ex"], base_mn["_hl_df"]["ex"], alternative="two-sided").pvalue)

    # 1. H1: Anatomical compartment synapse budget for VNC_INT_GABA(axon) -> {VSENS, AN, MN}
    gaba_set = set(gaba_int.tolist())
    is_gaba_pre = np.isin(u_all, gaba_int) & (cp_all == 0)
    comp_budget = {}
    for tname in ["VSENS", "AN", "MN"]:
        mk_t = is_gaba_pre & np.isin(v_all, idx[tname])
        w_t = w_all[mk_t].astype(np.int64)
        cq_t = cq_all[mk_t]
        tot_syn = int(w_t.sum())
        dend_syn = int(w_t[np.isin(cq_t, [1, 2])].sum())
        axon_syn = int(w_t[cq_t == 0].sum())
        other_syn = tot_syn - dend_syn - axon_syn
        denom_k = max(dend_syn + axon_syn, 1)
        comp_budget[tname] = {
            "total_gaba_axon_synapses": tot_syn,
            "dendritic_synapses": dend_syn,
            "axonal_synapses": axon_syn,
            "other_or_unknown_synapses": other_syn,
            "frac_dendritic_all": float(dend_syn / max(tot_syn, 1)),
            "frac_axonal_all": float(axon_syn / max(tot_syn, 1)),
            "frac_dendritic_among_polarized": float(dend_syn / denom_k),
            "frac_axonal_among_polarized": float(axon_syn / denom_k),
        }

    # Build pure axo-dendritic (pre=axon[0], post=dendrite/primary_dendrite[1,2]) and axo-axonic (pre=0, post=0) matrices
    mk_ax_dend = (cp_all == 0) & np.isin(cq_all, [1, 2])
    A_ax_dend = build_adj(u_all[mk_ax_dend], v_all[mk_ax_dend], w_all[mk_ax_dend], in_dend, N, th=th)
    mk_ax_dend_strict = (cp_all == 0) & (cq_all == 1)
    A_ax_dend_strict = build_adj(u_all[mk_ax_dend_strict], v_all[mk_ax_dend_strict], w_all[mk_ax_dend_strict], in_dend_strict, N, th=th)
    mk_ax_ax = (cp_all == 0) & (cq_all == 0)
    A_ax_ax = build_adj(u_all[mk_ax_ax], v_all[mk_ax_ax], w_all[mk_ax_ax], in_axon, N, th=th)

    h1_dend_an = eval_two_hop_matrix(A_tot, A_ax_dend, dn_ach, gaba_int, ach_int, idx["AN"], ctype, hl, rng, n_boot)
    h1_dend_mn = eval_two_hop_matrix(A_tot, A_ax_dend, dn_ach, gaba_int, ach_int, idx["MN"], ctype, hl, rng, n_boot)
    h1_both_axdend_an = eval_two_hop_matrix(A_ax_dend, A_ax_dend, dn_ach, gaba_int, ach_int, idx["AN"], ctype, hl, rng, n_boot)
    h1_strict_dend_an = eval_two_hop_matrix(A_tot, A_ax_dend_strict, dn_ach, gaba_int, ach_int, idx["AN"], ctype, hl, rng, n_boot)
    h1_axon_an = eval_two_hop_matrix(A_tot, A_ax_ax, dn_ach, gaba_int, ach_int, idx["AN"], ctype, hl, rng, n_boot)
    h1_axon_vsens = eval_two_hop_matrix(A_tot, A_ax_ax, dn_ach, gaba_int, ach_int, idx["VSENS"], ctype, hl, rng, n_boot)

    shared_ct = h1_dend_an["_ct_df"].index.intersection(h1_axon_an["_ct_df"].index)
    paired_dend_vs_ax = None
    if len(shared_ct) >= 10:
        d_sh = h1_dend_an["_ct_df"].loc[shared_ct, "ex"].to_numpy()
        a_sh = h1_axon_an["_ct_df"].loc[shared_ct, "ex"].to_numpy()
        paired_dend_vs_ax = {
            "n_dual_AN_types": int(len(shared_ct)),
            "dend_ex_mean": float(d_sh.mean()),
            "axon_ex_mean": float(a_sh.mean()),
            "diff_dend_minus_axon": float((d_sh - a_sh).mean()),
            "paired_wilcoxon_p": wilcoxon_two_sided(d_sh - a_sh),
        }

    # 2. H2: Ground-truth verified neurotransmitter relays & sign/confidence sensitivity
    gaba_gt = idx["INT"][gt_clean[idx["INT"]] == "gaba"]
    ach_gt = idx["INT"][gt_clean[idx["INT"]] == "acetylcholine"]
    h2_gt_an = eval_two_hop_matrix(A_tot, A_tot, dn_ach, gaba_gt, ach_gt, idx["AN"], ctype, hl, rng, n_boot)
    h2_gt_mn = eval_two_hop_matrix(A_tot, A_tot, dn_ach, gaba_gt, ach_gt, idx["MN"], ctype, hl, rng, n_boot)

    gaba_glu_inh = idx["INT"][np.isin(nt[idx["INT"]], ["gaba", "glutamate"])]
    ach_glu_exc = idx["INT"][np.isin(nt[idx["INT"]], ["acetylcholine", "glutamate"])]
    h2_glu_inh_an = eval_two_hop_matrix(A_tot, A_tot, dn_ach, gaba_glu_inh, ach_int, idx["AN"], ctype, hl, rng, n_boot)
    h2_glu_exc_an = eval_two_hop_matrix(A_tot, A_tot, dn_ach, gaba_int, ach_glu_exc, idx["AN"], ctype, hl, rng, n_boot)

    h2_high_conf_syn = None
    if "pre_conf_nt_p" in edges.columns:
        mk_hc = edges["pre_conf_nt_p"].fillna(0.0).to_numpy() >= 0.80
        A_hc = build_adj(u_all[mk_hc], v_all[mk_hc], w_all[mk_hc], tot_in, N, th=th)
        hc_an = eval_two_hop_matrix(A_hc, A_hc, dn_ach, gaba_int, ach_int, idx["AN"], ctype, hl, rng, n_boot)
        h2_high_conf_syn = strip_internal(hc_an)

    # 3. H3: Leave-One-Hemilineage-Out (LOHO) on VNC_INT relays
    int_hls = pd.Series(hl[idx["INT"]])
    top_int_hls = int_hls[int_hls != ""].value_counts()
    top_int_hls = top_int_hls[top_int_hls >= 20].index.tolist()
    loho_means = []
    for drop_hl in top_int_hls:
        g_sub = gaba_int[hl[gaba_int] != drop_hl]
        a_sub = ach_int[hl[ach_int] != drop_hl]
        if len(g_sub) > 10 and len(a_sub) > 10:
            r_sub = eval_two_hop_matrix(A_tot, A_tot, dn_ach, g_sub, a_sub, idx["AN"], ctype, hl, rng, n_boot=200)
            loho_means.append((drop_hl, float(r_sub["type_ex_mean"]), float(r_sub["type_ex_wilcoxon_p"])))

    # 4. H5: 3-Hop 4-Motif Signed Disinhibition vs Net-Inhibition Algebra
    C1 = np.asarray(A_tot[dn_ach][:, ach_int].sum(axis=0)).ravel()
    G1 = np.asarray(A_tot[dn_ach][:, gaba_int].sum(axis=0)).ravel()
    M_CC = A_tot[ach_int][:, ach_int]
    M_CG = A_tot[ach_int][:, gaba_int]
    M_GC = A_tot[gaba_int][:, ach_int]
    M_GG = A_tot[gaba_int][:, gaba_int]

    h5_res = {}
    for tname in ["AN", "MN"]:
        tg = idx[tname]
        HC = A_tot[ach_int][:, tg]
        HG = A_tot[gaba_int][:, tg]

        f_cc = np.asarray((C1 @ M_CC) @ HC).ravel()
        f_cg = np.asarray((C1 @ M_CG) @ HG).ravel()
        f_gc = np.asarray((G1 @ M_GC) @ HC).ravel()
        f_gg = np.asarray((G1 @ M_GG) @ HG).ravel()
        f_tot = f_cc + f_cg + f_gc + f_gg

        one_c = np.ones(len(ach_int), dtype=np.float64)
        one_g = np.ones(len(gaba_int), dtype=np.float64)
        b_cc = np.asarray((one_c @ M_CC) @ HC).ravel()
        b_cg = np.asarray((one_c @ M_CG) @ HG).ravel()
        b_gc = np.asarray((one_g @ M_GC) @ HC).ravel()
        b_gg = np.asarray((one_g @ M_GG) @ HG).ravel()
        b_tot = b_cc + b_cg + b_gc + b_gg

        ok3 = (f_tot > 0) & (b_tot > 0)
        s3_net_inh = (f_cg[ok3] + f_gc[ok3]) / f_tot[ok3]
        b3_net_inh = (b_cg[ok3] + b_gc[ok3]) / b_tot[ok3]
        e3_net_inh = s3_net_inh - b3_net_inh

        s3_lasthop_gaba = (f_cg[ok3] + f_gg[ok3]) / f_tot[ok3]
        b3_lasthop_gaba = (b_cg[ok3] + b_gg[ok3]) / b_tot[ok3]
        e3_lasthop_gaba = s3_lasthop_gaba - b3_lasthop_gaba

        s3_disinh = f_gg[ok3] / f_tot[ok3]

        df3 = pd.DataFrame({
            "ct": ctype[tg[ok3]],
            "s3_net_inh": s3_net_inh,
            "b3_net_inh": b3_net_inh,
            "e3_net_inh": e3_net_inh,
            "e3_lasthop_gaba": e3_lasthop_gaba,
            "s3_disinh": s3_disinh,
        })
        ct3 = df3[df3["ct"] != ""].groupby("ct").mean()
        e3_ct = ct3["e3_net_inh"].to_numpy()
        e3_lh_ct = ct3["e3_lasthop_gaba"].to_numpy()

        base_ct = base_an["_ct_df"] if tname == "AN" else base_mn["_ct_df"]
        common_ct = base_ct.index.intersection(ct3.index)
        e2_common = base_ct.loc[common_ct, "ex"].to_numpy()
        e3_common = ct3.loc[common_ct, "e3_net_inh"].to_numpy()
        diff_2_minus_3 = e2_common - e3_common

        s_sum = max(float(f_tot.sum()), 1e-30)
        h5_res[tname] = {
            "n_cells": int(ok3.sum()),
            "n_types": int(len(ct3)),
            "pooled_motif_shares": {
                "ACh_to_ACh_pos": float(f_cc.sum() / s_sum),
                "ACh_to_GABA_neg": float(f_cg.sum() / s_sum),
                "GABA_to_ACh_neg": float(f_gc.sum() / s_sum),
                "GABA_to_GABA_disinh_pos": float(f_gg.sum() / s_sum),
                "net_inhibitory_odd_GABA": float((f_cg.sum() + f_gc.sum()) / s_sum),
                "naive_lasthop_GABA": float((f_cg.sum() + f_gg.sum()) / s_sum),
            },
            "type_s3_net_inh_mean": float(ct3["s3_net_inh"].mean()) if len(ct3) else 0.0,
            "type_b3_net_inh_mean": float(ct3["b3_net_inh"].mean()) if len(ct3) else 0.0,
            "type_e3_net_inh_mean": float(e3_ct.mean()) if len(e3_ct) else 0.0,
            "type_e3_net_inh_ci95": boot_mean_ci(e3_ct, rng, n_boot) if len(e3_ct) else [0.0, 0.0],
            "type_e3_net_inh_wilcoxon_p": wilcoxon_two_sided(e3_ct),
            "type_e3_lasthop_gaba_mean": float(e3_lh_ct.mean()) if len(e3_lh_ct) else 0.0,
            "type_e3_lasthop_gaba_wilcoxon_p": wilcoxon_two_sided(e3_lh_ct),
            "paired_2hop_vs_3hop": {
                "n_shared_types": int(len(common_ct)),
                "e2_mean": float(e2_common.mean()) if len(e2_common) else 0.0,
                "e3_net_inh_mean": float(e3_common.mean()) if len(e3_common) else 0.0,
                "attenuation_e2_minus_e3": float(diff_2_minus_3.mean()) if len(diff_2_minus_3) else 0.0,
                "attenuation_ci95": boot_mean_ci(diff_2_minus_3, rng, n_boot) if len(diff_2_minus_3) else [0.0, 0.0],
                "retention_ratio_e3_over_e2": float(e3_common.mean() / e2_common.mean()) if len(e2_common) and abs(e2_common.mean()) > 1e-9 else 0.0,
                "paired_wilcoxon_p": wilcoxon_two_sided(diff_2_minus_3),
            },
        }

    # Build manc_ct-keyed table for cross-sex H4 matching
    cell_df = base_an["_cell_df"].copy()
    cell_df["manc_ct"] = manc_ct[cell_df["idx"].to_numpy()]
    manc_grouped = cell_df[cell_df["manc_ct"] != ""].groupby("manc_ct")[["s2", "s1", "ex"]].mean()

    return {
        "dataset": ds_name,
        "threshold": th,
        "counts": {k: int(len(v)) for k, v in idx.items()},
        "n_dn_ach": int(len(dn_ach)),
        "n_int_gaba": int(len(gaba_int)),
        "n_int_ach": int(len(ach_int)),
        "n_int_gt_gaba": int(len(gaba_gt)),
        "n_int_gt_ach": int(len(ach_gt)),
        "baseline_unsplit": {
            "AN": strip_internal(base_an),
            "MN": strip_internal(base_mn),
            "p_AN_vs_MN_type_two_sided": p_an_vs_mn_type,
            "p_AN_vs_MN_hemilineage_two_sided": p_an_vs_mn_hl,
        },
        "H1_compartment_analysis": {
            "gaba_synapse_compartment_budget": comp_budget,
            "axo_dendritic_AN": strip_internal(h1_dend_an),
            "axo_dendritic_MN": strip_internal(h1_dend_mn),
            "both_hops_axo_dendritic_AN": strip_internal(h1_both_axdend_an),
            "strict_dendrite_only_AN": strip_internal(h1_strict_dend_an),
            "axo_axonic_AN": strip_internal(h1_axon_an),
            "axo_axonic_VSENS": strip_internal(h1_axon_vsens),
            "paired_dual_innervated_AN_dend_vs_axon": paired_dend_vs_ax,
        },
        "H2_verified_nt_and_sign_sensitivity": {
            "ground_truth_verified_relays_AN": strip_internal(h2_gt_an),
            "ground_truth_verified_relays_MN": strip_internal(h2_gt_mn),
            "glutamate_as_inhibitory_GluClalpha_AN": strip_internal(h2_glu_inh_an),
            "glutamate_as_excitatory_AN": strip_internal(h2_glu_exc_an),
            "synapse_conf_ge_0p80_AN": h2_high_conf_syn,
        },
        "H3_hemilineage_phylogeny_controls": {
            "AN_hemilineages": strip_internal(base_an),
            "MN_hemilineages": strip_internal(base_mn),
            "p_AN_vs_MN_hemilineage_two_sided": p_an_vs_mn_hl,
            "loho_relay_hemilineage_ablation": {
                "n_ablated_hemilineages": len(loho_means),
                "min_type_ex_mean": min([x[1] for x in loho_means]) if loho_means else None,
                "max_type_ex_mean": max([x[1] for x in loho_means]) if loho_means else None,
                "max_wilcoxon_p": max([x[2] for x in loho_means]) if loho_means else None,
                "per_hemilineage": [{"dropped_hl": x[0], "type_ex_mean": x[1], "wilcoxon_p": x[2]} for x in loho_means],
            },
            "per_AN_hemilineage_table": [
                {"hemilineage": str(k), "s2": float(r["s2"]), "s1": float(r["s1"]), "ex": float(r["ex"])}
                for k, r in base_an["_hl_df"].iterrows()
            ],
        },
        "H5_three_hop_signed_motifs": h5_res,
        "_manc_an_df": manc_grouped,
        "_ct_an_df": base_an["_ct_df"],
        "_cell_an_df": cell_df,
    }

def run_study76(data_dir: Path, out_json: Path, n_boot: int = 10000):
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    banc_nodes = pd.read_parquet(data_dir / "banc_nodes.parquet")
    banc_edges = pd.read_parquet(data_dir / "banc_compartment_edges.parquet")
    mcns_nodes = pd.read_parquet(data_dir / "mcns_nodes.parquet")
    mcns_edges = pd.read_parquet(data_dir / "mcns_compartment_edges.parquet")

    # Merge consensus_nt / neurotransmitter_predicted cleanly on MCNS
    mcns_nodes["nt_merged"] = mcns_nodes["consensus_nt"].fillna(mcns_nodes["neurotransmitter_predicted"]).fillna("unclear")
    mcns_nodes["ct_merged"] = mcns_nodes["type"].fillna(mcns_nodes["cell_type"]).fillna("")
    mcns_nodes["hl_merged"] = mcns_nodes["trumanHl"].fillna(mcns_nodes["hemilineage"]).fillna("")
    mcns_nodes["manc_merged"] = mcns_nodes["mancType"].fillna(mcns_nodes["manc_cell_type"]).fillna("")

    mcns_res = analyze_dataset(
        "MaleCNS_v09_Janelia", mcns_nodes, mcns_edges,
        role_col="role_cls_janelia", nt_col="nt_merged", gt_col="ground_truth",
        ct_col="ct_merged", hl_col="hl_merged", manc_col="manc_merged",
        rng=rng, n_boot=n_boot, th=5,
    )
    mcns_unified = analyze_dataset(
        "MaleCNS_v09_UnifiedOntology", mcns_nodes, mcns_edges,
        role_col="role_cls_unified", nt_col="nt_merged", gt_col="ground_truth",
        ct_col="ct_merged", hl_col="hl_merged", manc_col="manc_merged",
        rng=rng, n_boot=max(500, n_boot // 4), th=5,
    )
    banc_res = analyze_dataset(
        "BANC_v888", banc_nodes, banc_edges,
        role_col="role_cls", nt_col="neurotransmitter_predicted", gt_col="neurotransmitter_verified",
        ct_col="cell_type", hl_col="hemilineage", manc_col="manc_cell_type",
        rng=rng, n_boot=n_boot, th=5,
    )

    # Sensitivity TH=10 on axo-dendritic H1
    mcns_th10 = analyze_dataset(
        "MaleCNS_v09_TH10", mcns_nodes, mcns_edges,
        role_col="role_cls_janelia", nt_col="nt_merged", gt_col="ground_truth",
        ct_col="ct_merged", hl_col="hl_merged", manc_col="manc_merged",
        rng=rng, n_boot=500, th=10,
    )
    banc_th10 = analyze_dataset(
        "BANC_v888_TH10", banc_nodes, banc_edges,
        role_col="role_cls", nt_col="neurotransmitter_predicted", gt_col="neurotransmitter_verified",
        ct_col="cell_type", hl_col="hemilineage", manc_col="manc_cell_type",
        rng=rng, n_boot=500, th=10,
    )

    # H4: 1-to-1 Cross-Sex Homologous AN Cell-Type Conservation
    # Match 1: shared canonical manc_cell_type across MaleCNS (unified) & BANC
    m_manc = mcns_unified["_manc_an_df"]
    b_manc = banc_res["_manc_an_df"]
    shared_manc = m_manc.index.intersection(b_manc.index)
    h4_manc_s2 = perm_spearman(m_manc.loc[shared_manc, "s2"].to_numpy(), b_manc.loc[shared_manc, "s2"].to_numpy(), rng, n_boot)
    h4_manc_ex = perm_spearman(m_manc.loc[shared_manc, "ex"].to_numpy(), b_manc.loc[shared_manc, "ex"].to_numpy(), rng, n_boot)

    # Match 2: BANC malecns_cell_type <-> MaleCNS ct_merged
    b_cells = banc_res["_cell_an_df"].copy()
    b_cells["mcns_ct"] = banc_nodes["malecns_cell_type"].fillna("").astype(str).str.strip().to_numpy()[b_cells["idx"].to_numpy()]
    b_cells["sex_dim"] = banc_nodes["sexually_dimorphic"].fillna("").astype(str).str.strip().to_numpy()[b_cells["idx"].to_numpy()]
    b_by_mcns = b_cells[~b_cells["mcns_ct"].isin(["", "nan", "None", "NA"])].groupby("mcns_ct")[["s2", "s1", "ex"]].mean()
    m_by_ct = mcns_unified["_ct_an_df"]
    shared_mcns_ct = m_by_ct.index.intersection(b_by_mcns.index)
    h4_mcns_s2 = perm_spearman(m_by_ct.loc[shared_mcns_ct, "s2"].to_numpy(), b_by_mcns.loc[shared_mcns_ct, "s2"].to_numpy(), rng, n_boot)
    h4_mcns_ex = perm_spearman(m_by_ct.loc[shared_mcns_ct, "ex"].to_numpy(), b_by_mcns.loc[shared_mcns_ct, "ex"].to_numpy(), rng, n_boot)

    homolog_pairs_export = [
        {
            "homolog_type": str(t),
            "mcns_s2": float(m_by_ct.loc[t, "s2"]),
            "banc_s2": float(b_by_mcns.loc[t, "s2"]),
            "mcns_ex": float(m_by_ct.loc[t, "ex"]),
            "banc_ex": float(b_by_mcns.loc[t, "ex"]),
        }
        for t in shared_mcns_ct
    ]

    # Primary Holm-Bonferroni m=5 family (exact pre-registered tests H1..H5)
    z_h1, p_h1 = stouffer_two_sided(
        mcns_res["H1_compartment_analysis"]["axo_dendritic_AN"]["type_ex_wilcoxon_p"],
        mcns_res["H1_compartment_analysis"]["axo_dendritic_AN"]["type_ex_mean"],
        banc_res["H1_compartment_analysis"]["axo_dendritic_AN"]["type_ex_wilcoxon_p"],
        banc_res["H1_compartment_analysis"]["axo_dendritic_AN"]["type_ex_mean"],
    )
    z_h2, p_h2 = stouffer_two_sided(
        mcns_res["H2_verified_nt_and_sign_sensitivity"]["ground_truth_verified_relays_AN"]["type_ex_wilcoxon_p"],
        mcns_res["H2_verified_nt_and_sign_sensitivity"]["ground_truth_verified_relays_AN"]["type_ex_mean"],
        banc_res["H2_verified_nt_and_sign_sensitivity"]["ground_truth_verified_relays_AN"]["type_ex_wilcoxon_p"],
        banc_res["H2_verified_nt_and_sign_sensitivity"]["ground_truth_verified_relays_AN"]["type_ex_mean"],
    )
    z_h3, p_h3 = stouffer_two_sided(
        mcns_res["H3_hemilineage_phylogeny_controls"]["AN_hemilineages"]["hl_ex_wilcoxon_p"],
        mcns_res["H3_hemilineage_phylogeny_controls"]["AN_hemilineages"]["hl_ex_mean"],
        banc_res["H3_hemilineage_phylogeny_controls"]["AN_hemilineages"]["hl_ex_wilcoxon_p"],
        banc_res["H3_hemilineage_phylogeny_controls"]["AN_hemilineages"]["hl_ex_mean"],
    )
    p_h4 = h4_mcns_s2["p_perm"]
    z_h5, p_h5 = stouffer_two_sided(
        mcns_res["H5_three_hop_signed_motifs"]["AN"]["paired_2hop_vs_3hop"]["paired_wilcoxon_p"],
        mcns_res["H5_three_hop_signed_motifs"]["AN"]["paired_2hop_vs_3hop"]["attenuation_e2_minus_e3"],
        banc_res["H5_three_hop_signed_motifs"]["AN"]["paired_2hop_vs_3hop"]["paired_wilcoxon_p"],
        banc_res["H5_three_hop_signed_motifs"]["AN"]["paired_2hop_vs_3hop"]["attenuation_e2_minus_e3"],
    )

    raw_p = [p_h1, p_h2, p_h3, p_h4, p_h5]
    holm_p = holm_bonferroni(raw_p)

    upstream_sha = {}
    sha_path = data_dir / "upstream_sha256.json"
    if sha_path.exists():
        upstream_sha = json.loads(sha_path.read_text())

    out = {
        "study": "KONU-16 Study 76 / Paper 7 v1.0: Subcellular Compartment, Verified-NT, Hemilineage, Cross-Sex Homolog & 3-Hop Signed Resolution of Paper 4 (10.5281/zenodo.24954412)",
        "seed": SEED,
        "n_boot": n_boot,
        "elapsed_sec": round(time.time() - t0, 2),
        "upstream_sha256": upstream_sha,
        "holm_bonferroni_family_m5": [
            {"id": "H1_axo_dendritic_AN_excess", "stouffer_z": z_h1, "p_raw": raw_p[0], "p_holm5": holm_p[0], "significant_0p05": bool(holm_p[0] < 0.05)},
            {"id": "H2_verified_ground_truth_NT_relays", "stouffer_z": z_h2, "p_raw": raw_p[1], "p_holm5": holm_p[1], "significant_0p05": bool(holm_p[1] < 0.05)},
            {"id": "H3_independent_neuroblast_hemilineage_clades", "stouffer_z": z_h3, "p_raw": raw_p[2], "p_holm5": holm_p[2], "significant_0p05": bool(holm_p[2] < 0.05)},
            {"id": "H4_cross_sex_1to1_homologous_AN_conservation", "spearman_rho": h4_mcns_s2["rho"], "p_raw": raw_p[3], "p_holm5": holm_p[3], "significant_0p05": bool(holm_p[3] < 0.05)},
            {"id": "H5_three_hop_disinhibitory_attenuation_vs_2hop", "stouffer_z": z_h5, "p_raw": raw_p[4], "p_holm5": holm_p[4], "significant_0p05": bool(holm_p[4] < 0.05)},
        ],
        "MaleCNS_v09": strip_internal(mcns_res),
        "MaleCNS_v09_UnifiedOntology": {
            "counts": mcns_unified["counts"],
            "baseline_unsplit": mcns_unified["baseline_unsplit"],
            "axo_dendritic_AN": mcns_unified["H1_compartment_analysis"]["axo_dendritic_AN"],
        },
        "BANC_v888": strip_internal(banc_res),
        "H4_cross_sex_homolog_conservation": {
            "shared_malecns_cell_type_AN": {
                "two_hop_gaba_share_spearman": h4_mcns_s2,
                "dn_ach_excess_spearman": h4_mcns_ex,
            },
            "shared_manc_cell_type_AN": {
                "two_hop_gaba_share_spearman": h4_manc_s2,
                "dn_ach_excess_spearman": h4_manc_ex,
            },
            "homolog_pairs": homolog_pairs_export,
        },
        "sensitivity_TH10": {
            "MaleCNS_axo_dendritic_AN": mcns_th10["H1_compartment_analysis"]["axo_dendritic_AN"],
            "BANC_axo_dendritic_AN": banc_th10["H1_compartment_analysis"]["axo_dendritic_AN"],
        },
    }
    out_txt = json.dumps(out, indent=2) + chr(10)
    assert chr(36) not in out_txt
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(out_txt, encoding="utf-8")
    print("Wrote results to", out_json, "elapsed=", out["elapsed_sec"])
    print(json.dumps(out["holm_bonferroni_family_m5"], indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/var/tmp/paper7_neck_compartment_cache/extracted"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/alp/workspace/agent-hub/projects/noroloji/neck_compartment_hemilineage_3hop_homolog_controls_study76/study76_neck_controls_results.json"))
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    run_study76(args.data_dir, args.out_json, args.n_boot)
