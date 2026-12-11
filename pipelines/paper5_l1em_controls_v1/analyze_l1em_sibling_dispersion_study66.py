import os, sys, json, math, time, hashlib, argparse
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import stats

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

SEED = 20261211
B_PERM = 10000
DELTA_EQ_LOG2 = math.log2(10.0 / 9.0)

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()

def ols_cluster_cr1(X, y, cluster_ids):
    N, p = X.shape
    uniq_c, c_idx = np.unique(cluster_ids, return_inverse=True)
    G = len(uniq_c)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    xtx_inv = np.linalg.pinv(X.T @ X)
    U = np.zeros((G, p), dtype=float)
    np.add.at(U, c_idx, X * resid[:, None])
    meat = U.T @ U
    scale = (G / max(G - 1, 1)) * ((N - 1) / max(N - p, 1))
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 1e-30))
    t_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=max(G - 1, 1)))
    return {
        "beta": beta,
        "se": se,
        "t": t_vals,
        "p_t": p_vals,
        "r2": r2,
        "N": int(N),
        "G": int(G),
        "df_cluster": int(max(G - 1, 1)),
    }

def cluster_wild_freedman_lane_p(X_full, y, target_col, cluster_ids, rng, B=B_PERM):
    fit_full = ols_cluster_cr1(X_full, y, cluster_ids)
    t_obs = float(fit_full["t"][target_col])
    keep = [j for j in range(X_full.shape[1]) if j != target_col]
    Z = X_full[:, keep]
    x_t = X_full[:, target_col]
    bz, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
    y_hat_z = Z @ bz
    e_z = y - y_hat_z
    bx, _, _, _ = np.linalg.lstsq(Z, x_t, rcond=None)
    x_res = x_t - Z @ bx
    denom_x = float(np.sum(x_res ** 2))
    uniq_c, c_idx = np.unique(cluster_ids, return_inverse=True)
    G = len(uniq_c)
    N, p = X_full.shape
    scale = math.sqrt((G / max(G - 1, 1)) * ((N - 1) / max(N - p, 1)))

    c_xres_ez = np.zeros(G, dtype=float)
    np.add.at(c_xres_ez, c_idx, x_res * e_z)

    flips = rng.choice(np.array([-1.0, 1.0]), size=(B, G))
    num_b = flips @ c_xres_ez
    beta_b = num_b / max(denom_x, 1e-30)
    c_xres2 = np.zeros(G, dtype=float)
    np.add.at(c_xres2, c_idx, x_res ** 2)

    se_approx_list = (
        np.sqrt(np.maximum(
            np.sum((flips * c_xres_ez[None, :] - beta_b[:, None] * c_xres2[None, :]) ** 2, axis=1),
            1e-30
        )) * scale / max(denom_x, 1e-30)
    )
    t_perm = np.abs(beta_b / se_approx_list)
    t_obs_fwl_se = math.sqrt(max(float(np.sum((c_xres_ez - float(fit_full["beta"][target_col]) * c_xres2) ** 2)), 1e-30)) * scale / max(denom_x, 1e-30)
    t_obs_fwl = abs(float(fit_full["beta"][target_col]) / t_obs_fwl_se)
    k_ge = int(np.sum(t_perm >= t_obs_fwl - 1e-12))
    return float((k_ge + 1) / (B + 1)), t_obs

def build_connection_table(df_contacts, df_neurons):
    n_map = df_neurons.set_index("skeleton_id")[[
        "cell_class", "hemisphere", "has_soma_tag", "has_axon_split",
        "pair_partner_strict", "pair_partner_extended", "total_cable_um"
    ]].to_dict(orient="index")

    df_s = df_contacts.sort_values(["pre_skid", "post_skid"], kind="mergesort").reset_index(drop=True)
    pre_arr = df_s["pre_skid"].to_numpy(dtype=np.int64)
    post_arr = df_s["post_skid"].to_numpy(dtype=np.int64)
    pair_keys = (pre_arr << 32) | (post_arr & 0xFFFFFFFF)
    _, starts, counts = np.unique(pair_keys, return_index=True, return_counts=True)
    keep_mask = counts >= 2
    starts = starts[keep_mask]
    counts = counts[keep_mask]

    xyz_all = df_s[["conn_x_um", "conn_y_um", "conn_z_um"]].to_numpy(dtype=float)
    lp_all = df_s["L_pre_soma_um"].to_numpy(dtype=float)
    lq_all = df_s["L_post_soma_um"].to_numpy(dtype=float)
    lsum_all = lp_all + lq_all
    lps_all = df_s["L_pre_split_um"].to_numpy(dtype=float)
    pcomp_all = df_s["pre_comp"].to_numpy(dtype=object)
    qcomp_all = df_s["post_comp"].to_numpy(dtype=object)

    triu_cache = {}
    rows = []
    for st, k_val in zip(starts, counts):
        st_i = int(st)
        k = int(k_val)
        en_i = st_i + k
        pre_sk = int(pre_arr[st_i])
        post_sk = int(post_arr[st_i])

        if k not in triu_cache:
            triu_cache[k] = np.triu_indices(k, k=1)
        ii, jj = triu_cache[k]

        xyz = xyz_all[st_i:en_i]
        lp = lp_all[st_i:en_i]
        lq = lq_all[st_i:en_i]
        lsum = lsum_all[st_i:en_i]
        lps = lps_all[st_i:en_i]
        pcomp = pcomp_all[st_i:en_i]
        qcomp = qcomp_all[st_i:en_i]

        diff_xyz = xyz[ii] - xyz[jj]
        d_e = np.sqrt(np.sum(diff_xyz * diff_xyz, axis=1))
        d_lp = np.abs(lp[ii] - lp[jj])
        d_lq = np.abs(lq[ii] - lq[jj])
        d_lsum = np.abs(lsum[ii] - lsum[jj])

        if np.all(np.isfinite(lps)):
            d_lps = float(np.median(np.abs(lps[ii] - lps[jj])))
        else:
            d_lps = -1.0

        if k >= 4:
            vp = float(np.var(lp, ddof=1))
            vq = float(np.var(lq, ddof=1))
            vs = float(np.var(lsum, ddof=1))
            cpp = float(np.cov(lp, lq, ddof=1)[0, 1])
        else:
            vp, vq, vs, cpp = -1.0, -1.0, -1.0, 0.0

        nm_pre = n_map.get(pre_sk, {})
        nm_post = n_map.get(post_sk, {})
        has_ax = False
        has_de = False
        all_ax = True
        for c in pcomp:
            if c == "axon":
                has_ax = True
            else:
                all_ax = False
                if c == "dendrite":
                    has_de = True

        rows.append({
            "pre_skid": pre_sk,
            "post_skid": post_sk,
            "k": k,
            "D_E_um": float(np.median(d_e)),
            "D_L_pre_um": float(np.median(d_lp)),
            "D_L_post_um": float(np.median(d_lq)),
            "D_L_sum_um": float(np.median(d_lsum)),
            "D_L_pre_split_um": d_lps,
            "mean_L_pre_um": float(np.mean(lp)),
            "mean_L_post_um": float(np.mean(lq)),
            "all_pre_axon": all_ax,
            "all_post_dendrite": bool(all(c == "dendrite" for c in qcomp)),
            "pre_mixed_across_split": bool(has_ax and has_de),
            "var_L_pre": vp,
            "var_L_post": vq,
            "var_L_sum": vs,
            "cov_pre_post": cpp,
            "pre_class": str(nm_pre.get("cell_class", "unclassified")),
            "post_class": str(nm_post.get("cell_class", "unclassified")),
            "pre_has_soma": bool(nm_pre.get("has_soma_tag", False)),
            "post_has_soma": bool(nm_post.get("has_soma_tag", False)),
            "pre_hemi": str(nm_pre.get("hemisphere", "U")),
            "post_hemi": str(nm_post.get("hemisphere", "U")),
        })
    return pd.DataFrame(rows)

def within_arbor_matched_ratios(df_contacts, df_neurons, mode="pre", min_matched_sib=10):
    bins = np.geomspace(1.0, 100.0, 21)
    coarse_edges = [1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 100.0]
    soma_set = set(df_neurons[df_neurons["has_soma_tag"]]["skeleton_id"].astype(int).tolist())

    neuron_ratios_w = []
    neuron_ratios_med = []
    neuron_ids = []
    coarse_sib = {i: [] for i in range(len(coarse_edges) - 1)}
    coarse_non = {i: [] for i in range(len(coarse_edges) - 1)}

    if mode == "pre":
        for sk, grp in df_contacts.groupby("pre_skid", sort=False):
            sk_i = int(sk)
            if sk_i not in soma_set:
                continue
            tbar_df = grp.groupby("connector_id", as_index=False).agg(
                cx=("conn_x_um", "first"),
                cy=("conn_y_um", "first"),
                cz=("conn_z_um", "first"),
                L=("L_pre_soma_um", "first"),
            )
            M = len(tbar_df)
            if M < 4:
                continue
            cids = tbar_df["connector_id"].to_numpy(dtype=np.int64)
            cid_idx = {int(c): idx for idx, c in enumerate(cids)}
            posts = grp["post_skid"].unique()
            if len(posts) < 2:
                continue
            p_idx = {int(p): idx for idx, p in enumerate(posts)}
            inc = np.zeros((M, len(posts)), dtype=np.uint8)
            for c_val, p_val in zip(grp["connector_id"], grp["post_skid"]):
                inc[cid_idx[int(c_val)], p_idx[int(p_val)]] = 1
            sib_mat = (inc.astype(np.int32) @ inc.astype(np.int32).T) > 0

            xyz = tbar_df[["cx", "cy", "cz"]].to_numpy(dtype=float)
            L = tbar_df["L"].to_numpy(dtype=float)
            ii, jj = np.triu_indices(M, k=1)
            de = np.linalg.norm(xyz[ii] - xyz[jj], axis=1)
            dl = np.abs(L[ii] - L[jj])
            is_sib = sib_mat[ii, jj]

            b_idx = np.digitize(de, bins) - 1
            valid = (b_idx >= 0) & (b_idx < 20)
            if not np.any(valid):
                continue
            b_v = b_idx[valid]
            dl_v = dl[valid]
            sib_v = is_sib[valid]
            de_v = de[valid]

            log_ratios = []
            weights = []
            total_sib = 0
            for b in range(20):
                m_b = (b_v == b)
                if not np.any(m_b):
                    continue
                s_vals = dl_v[m_b & sib_v]
                n_vals = dl_v[m_b & (~sib_v)]
                if len(s_vals) >= 1 and len(n_vals) >= 1:
                    ms = float(np.median(s_vals))
                    mn = float(np.median(n_vals))
                    if ms > 1e-9 and mn > 1e-9:
                        log_ratios.append(math.log2(ms / mn))
                        weights.append(len(s_vals))
                        total_sib += len(s_vals)
            if total_sib >= min_matched_sib and len(log_ratios) >= 1:
                w_arr = np.array(weights, dtype=float)
                lr_arr = np.array(log_ratios, dtype=float)
                neuron_ratios_w.append(float(np.sum(w_arr * lr_arr) / np.sum(w_arr)))
                neuron_ratios_med.append(float(np.median(lr_arr)))
                neuron_ids.append(sk_i)
                cb_idx = np.digitize(de_v, coarse_edges) - 1
                for cb in range(len(coarse_edges) - 1):
                    sv = dl_v[(cb_idx == cb) & sib_v]
                    nv = dl_v[(cb_idx == cb) & (~sib_v)]
                    if len(sv) >= 1 and len(nv) >= 1:
                        coarse_sib[cb].append(float(np.median(sv)))
                        coarse_non[cb].append(float(np.median(nv)))
    else:
        for sk, grp in df_contacts.groupby("post_skid", sort=False):
            sk_i = int(sk)
            if sk_i not in soma_set:
                continue
            M = len(grp)
            if M < 4:
                continue
            srcs = grp["pre_skid"].to_numpy(dtype=np.int64)
            if len(np.unique(srcs)) < 2:
                continue
            xyz = grp[["conn_x_um", "conn_y_um", "conn_z_um"]].to_numpy(dtype=float)
            L = grp["L_post_soma_um"].to_numpy(dtype=float)
            ii, jj = np.triu_indices(M, k=1)
            de = np.linalg.norm(xyz[ii] - xyz[jj], axis=1)
            dl = np.abs(L[ii] - L[jj])
            is_sib = (srcs[ii] == srcs[jj])

            b_idx = np.digitize(de, bins) - 1
            valid = (b_idx >= 0) & (b_idx < 20)
            if not np.any(valid):
                continue
            b_v = b_idx[valid]
            dl_v = dl[valid]
            sib_v = is_sib[valid]
            de_v = de[valid]

            log_ratios = []
            weights = []
            total_sib = 0
            for b in range(20):
                m_b = (b_v == b)
                if not np.any(m_b):
                    continue
                s_vals = dl_v[m_b & sib_v]
                n_vals = dl_v[m_b & (~sib_v)]
                if len(s_vals) >= 1 and len(n_vals) >= 1:
                    ms = float(np.median(s_vals))
                    mn = float(np.median(n_vals))
                    if ms > 1e-9 and mn > 1e-9:
                        log_ratios.append(math.log2(ms / mn))
                        weights.append(len(s_vals))
                        total_sib += len(s_vals)
            if total_sib >= min_matched_sib and len(log_ratios) >= 1:
                w_arr = np.array(weights, dtype=float)
                lr_arr = np.array(log_ratios, dtype=float)
                neuron_ratios_w.append(float(np.sum(w_arr * lr_arr) / np.sum(w_arr)))
                neuron_ratios_med.append(float(np.median(lr_arr)))
                neuron_ids.append(sk_i)
                cb_idx = np.digitize(de_v, coarse_edges) - 1
                for cb in range(len(coarse_edges) - 1):
                    sv = dl_v[(cb_idx == cb) & sib_v]
                    nv = dl_v[(cb_idx == cb) & (~sib_v)]
                    if len(sv) >= 1 and len(nv) >= 1:
                        coarse_sib[cb].append(float(np.median(sv)))
                        coarse_non[cb].append(float(np.median(nv)))

    arr = np.array(neuron_ratios_w, dtype=float)
    arr_med = np.array(neuron_ratios_med, dtype=float)
    N = len(arr)
    rng = np.random.default_rng(SEED + (200 if mode == "pre" else 300))
    mu = float(np.mean(arr))
    med = float(np.median(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(N))
    t_low = (mu + DELTA_EQ_LOG2) / se
    t_high = (DELTA_EQ_LOG2 - mu) / se
    p_low = float(1.0 - stats.t.cdf(t_low, df=N - 1))
    p_high = float(1.0 - stats.t.cdf(t_high, df=N - 1))
    p_tost = float(max(p_low, p_high))

    t_obs = abs(mu / se)
    flips = rng.choice(np.array([-1.0, 1.0]), size=(B_PERM, N))
    perm_means = (flips * arr[None, :]).mean(axis=1)
    perm_sds = (flips * arr[None, :]).std(axis=1, ddof=1)
    t_perm = np.abs(perm_means / (perm_sds / math.sqrt(N)))
    p_perm_diff = float((int(np.sum(t_perm >= t_obs - 1e-12)) + 1) / (B_PERM + 1))

    boot_idx = rng.integers(0, N, size=(B_PERM, N))
    boot_means = arr[boot_idx].mean(axis=1)
    boot_meds = np.median(arr[boot_idx], axis=1)
    ci_geomean = [float(2.0 ** np.percentile(boot_means, 2.5)), float(2.0 ** np.percentile(boot_means, 97.5))]
    ci_median = [float(2.0 ** np.percentile(boot_meds, 2.5)), float(2.0 ** np.percentile(boot_meds, 97.5))]

    profile = []
    for cb in range(len(coarse_edges) - 1):
        if len(coarse_sib[cb]) >= 5:
            profile.append({
                "bin_um": f"{coarse_edges[cb]:.0f}-{coarse_edges[cb+1]:.0f}",
                "n_neurons": len(coarse_sib[cb]),
                "median_sibling_dL_um": round(float(np.median(coarse_sib[cb])), 4),
                "median_nonsibling_dL_um": round(float(np.median(coarse_non[cb])), 4),
                "median_cell_ratio": round(float(np.median(np.array(coarse_sib[cb]) / np.array(coarse_non[cb]))), 4),
            })

    return {
        "mode": mode,
        "n_neurons": int(N),
        "mean_log2_ratio": round(mu, 6),
        "se_log2_ratio": round(se, 6),
        "geomean_ratio": round(float(2.0 ** mu), 5),
        "geomean_ratio_ci95": [round(x, 5) for x in ci_geomean],
        "median_ratio": round(float(2.0 ** med), 5),
        "median_ratio_ci95": [round(x, 5) for x in ci_median],
        "unweighted_bin_median_geomean_ratio": round(float(2.0 ** np.mean(arr_med)), 5),
        "equivalence_bounds_log2": [-round(DELTA_EQ_LOG2, 6), round(DELTA_EQ_LOG2, 6)],
        "equivalence_bounds_ratio": [0.9, round(10.0 / 9.0, 5)],
        "t_tost_lower": round(float(t_low), 4),
        "t_tost_upper": round(float(t_high), 4),
        "p_tost_10pct": p_tost,
        "p_perm_two_sided_diff": p_perm_diff,
        "distance_profile": profile,
    }

def run_analysis(data_dir, out_dir, min_class_neurons=10, min_matched_sib=10, export_fixture=None):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    df_neurons = pd.read_parquet(os.path.join(data_dir, "neurons_winding2023.parquet"))
    df_unique = pd.read_parquet(os.path.join(data_dir, "unique_tbar_contacts_winding2023.parquet"))
    raw_path = os.path.join(data_dir, "raw_synaptic_links_winding2023.parquet")
    df_raw = pd.read_parquet(raw_path) if os.path.exists(raw_path) else df_unique

    df_conn = build_connection_table(df_unique, df_neurons)
    df_conn.to_parquet(os.path.join(out_dir, "multisynapse_connections_winding2023.parquet"), index=False)

    if export_fixture:
        os.makedirs(export_fixture, exist_ok=True)
        rng_fix = np.random.default_rng(SEED)
        soma_n = df_neurons[df_neurons["has_soma_tag"] & (df_neurons["cell_class"] != "unclassified")].copy()
        chosen_sks = set()
        for cc in ["KCs", "PNs", "LHNs", "MB-FBNs", "pre-DN-VNCs", "LNs"]:
            pool = soma_n[soma_n["cell_class"] == cc]["skeleton_id"].to_numpy()
            if len(pool) > 0:
                pick = rng_fix.choice(pool, size=min(14, len(pool)), replace=False)
                chosen_sks.update(int(x) for x in pick)
        lr_n = soma_n[soma_n["pair_partner_strict"] > 0]["skeleton_id"].tolist()
        for sk in lr_n[:40]:
            p = int(df_neurons.loc[df_neurons["skeleton_id"] == sk, "pair_partner_strict"].iloc[0])
            if p in set(df_neurons["skeleton_id"].tolist()):
                chosen_sks.add(int(sk))
                chosen_sks.add(p)
        sub_u = df_unique[df_unique["pre_skid"].isin(chosen_sks) & df_unique["post_skid"].isin(chosen_sks)].copy()
        all_sub_sks = chosen_sks | set(sub_u["pre_skid"].astype(int)) | set(sub_u["post_skid"].astype(int))
        sub_n = df_neurons[df_neurons["skeleton_id"].isin(all_sub_sks)].copy()
        sub_n.to_parquet(os.path.join(export_fixture, "neurons_winding2023.parquet"), index=False)
        sub_u.to_parquet(os.path.join(export_fixture, "unique_tbar_contacts_winding2023.parquet"), index=False)

    # --- Algebraic Tree-Trunk Cancellation Audit (mw axon split) ---
    sp_pure = df_conn[(df_conn["D_L_pre_split_um"] >= 0) & df_conn["all_pre_axon"]]
    sp_mixed = df_conn[(df_conn["D_L_pre_split_um"] >= 0) & df_conn["pre_mixed_across_split"]]
    max_diff_pure = float(np.max(np.abs(sp_pure["D_L_pre_um"] - sp_pure["D_L_pre_split_um"]))) if len(sp_pure) > 0 else 0.0
    med_diff_mixed = float(np.median(np.abs(sp_mixed["D_L_pre_um"] - sp_mixed["D_L_pre_split_um"]))) if len(sp_mixed) > 0 else 0.0

    # --- H1: Cross-Class Presynaptic Cable Dispersion vs 3D Euclidean Spread Collapse ---
    h1_sub = df_conn[
        df_conn["pre_has_soma"]
        & (df_conn["pre_class"] != "unclassified")
        & (df_conn["D_L_pre_um"] > 1e-6)
        & (df_conn["D_E_um"] > 1e-6)
        & (df_conn["mean_L_pre_um"] > 1e-6)
    ].copy()
    cls_counts = h1_sub.groupby("pre_class")["pre_skid"].nunique()
    valid_classes = sorted(cls_counts[cls_counts >= min_class_neurons].index.tolist())
    h1_sub = h1_sub[h1_sub["pre_class"].isin(valid_classes)].copy().reset_index(drop=True)

    class_summary = []
    for cc in valid_classes:
        sub_cc = h1_sub[h1_sub["pre_class"] == cc]
        per_cell = sub_cc.groupby("pre_skid").agg(
            med_dL=("D_L_pre_um", "median"),
            med_dE=("D_E_um", "median"),
            med_L=("mean_L_pre_um", "median"),
            n_conn=("k", "count"),
        )
        class_summary.append({
            "cell_class": cc,
            "n_presynaptic_neurons": int(len(per_cell)),
            "n_connections": int(len(sub_cc)),
            "cell_median_D_L_pre_um": round(float(per_cell["med_dL"].median()), 3),
            "cell_median_D_E_um": round(float(per_cell["med_dE"].median()), 3),
            "cell_median_L_pre_um": round(float(per_cell["med_L"].median()), 3),
            "cell_median_tortuosity_DL_over_DE": round(float((per_cell["med_dL"] / per_cell["med_dE"]).median()), 3),
        })

    y_h1 = np.log2(h1_sub["D_L_pre_um"].to_numpy(dtype=float))
    log2_de = np.log2(h1_sub["D_E_um"].to_numpy(dtype=float))
    log2_k = np.log2(h1_sub["k"].to_numpy(dtype=float))
    log2_lp = np.log2(h1_sub["mean_L_pre_um"].to_numpy(dtype=float))
    cl_ids = h1_sub["pre_skid"].to_numpy(dtype=np.int64)

    # Dummy encoding with reference class = first valid class
    dummies = np.column_stack([(h1_sub["pre_class"] == cc).to_numpy(dtype=float) for cc in valid_classes[1:]])
    X_m0 = np.column_stack([np.ones(len(h1_sub)), dummies])
    X_m1 = np.column_stack([np.ones(len(h1_sub)), dummies, log2_k, log2_lp])
    X_no_cls = np.column_stack([np.ones(len(h1_sub)), log2_de, log2_k, log2_lp])
    X_m2 = np.column_stack([np.ones(len(h1_sub)), dummies, log2_de, log2_k, log2_lp])

    fit_m0 = ols_cluster_cr1(X_m0, y_h1, cl_ids)
    fit_m1 = ols_cluster_cr1(X_m1, y_h1, cl_ids)
    fit_no_cls = ols_cluster_cr1(X_no_cls, y_h1, cl_ids)
    fit_m2 = ols_cluster_cr1(X_m2, y_h1, cl_ids)

    cls_eff_m0 = np.concatenate([[0.0], fit_m0["beta"][1:]])
    cls_eff_m1 = np.concatenate([[0.0], fit_m1["beta"][1:1+len(valid_classes)-1]])
    cls_eff_m2 = np.concatenate([[0.0], fit_m2["beta"][1:1+len(valid_classes)-1]])

    iqr_m0 = float(np.percentile(cls_eff_m0, 75) - np.percentile(cls_eff_m0, 25))
    iqr_m2 = float(np.percentile(cls_eff_m2, 75) - np.percentile(cls_eff_m2, 25))
    range_m0 = float(np.max(cls_eff_m0) - np.min(cls_eff_m0))
    range_m2 = float(np.max(cls_eff_m2) - np.min(cls_eff_m2))
    delta_r2_class = max(0.0, fit_m2["r2"] - fit_no_cls["r2"])
    r2_class_collapse_pct = 100.0 * (1.0 - delta_r2_class / max(fit_m0["r2"], 1e-12))
    iqr_collapse_pct = 100.0 * (1.0 - iqr_m2 / max(iqr_m0, 1e-12))
    range_collapse_pct = 100.0 * (1.0 - range_m2 / max(range_m0, 1e-12))

    idx_de = 1 + (len(valid_classes) - 1)
    rng_h1 = np.random.default_rng(SEED + 100)
    p_perm_h1, t_obs_h1 = cluster_wild_freedman_lane_p(X_m2, y_h1, idx_de, cl_ids, rng_h1, B=B_PERM)
    beta_de = float(fit_m2["beta"][idx_de])
    se_de = float(fit_m2["se"][idx_de])
    t_crit_h1 = float(stats.t.ppf(0.975, df=fit_m2["df_cluster"]))

    # --- H2 & H3: Within-Arbor Sibling vs 3D-Distance-Matched Non-Sibling Ratios ---
    res_h2 = within_arbor_matched_ratios(df_unique, df_neurons, mode="pre", min_matched_sib=min_matched_sib)
    res_h3 = within_arbor_matched_ratios(df_unique, df_neurons, mode="post", min_matched_sib=min_matched_sib)

    # --- H4: High-Multiplicity k >= 4 Pre+Post Total Cable Variance (Delay Compensation vs Co-Fasciculation) ---
    h4_sub = df_conn[
        df_conn["pre_has_soma"]
        & df_conn["post_has_soma"]
        & (df_conn["k"] >= 4)
        & ((df_conn["var_L_pre"] + df_conn["var_L_post"]) > 1e-9)
        & (df_conn["var_L_sum"] > 1e-9)
    ].copy().reset_index(drop=True)
    y_h4 = np.log2(h4_sub["var_L_sum"].to_numpy(dtype=float) / (h4_sub["var_L_pre"].to_numpy(dtype=float) + h4_sub["var_L_post"].to_numpy(dtype=float)))
    rho_cov_h4 = (2.0 * h4_sub["cov_pre_post"].to_numpy(dtype=float)) / (h4_sub["var_L_pre"].to_numpy(dtype=float) + h4_sub["var_L_post"].to_numpy(dtype=float))
    cl_h4 = h4_sub["pre_skid"].to_numpy(dtype=np.int64)
    fit_h4 = ols_cluster_cr1(np.ones((len(y_h4), 1), dtype=float), y_h4, cl_h4)
    mu_h4 = float(fit_h4["beta"][0])
    se_h4 = float(fit_h4["se"][0])
    t_obs_h4 = abs(float(fit_h4["t"][0]))

    uniq_c4, c4_idx = np.unique(cl_h4, return_inverse=True)
    G4 = len(uniq_c4)
    N4 = len(y_h4)
    c_sums4 = np.zeros(G4, dtype=float)
    c_cnts4 = np.zeros(G4, dtype=float)
    np.add.at(c_sums4, c4_idx, y_h4)
    np.add.at(c_cnts4, c4_idx, 1.0)
    rng_h4 = np.random.default_rng(SEED + 400)
    flips4 = rng_h4.choice(np.array([-1.0, 1.0]), size=(B_PERM, G4))
    mu_b4 = (flips4 @ c_sums4) / N4
    u_b4 = flips4 * c_sums4[None, :] - mu_b4[:, None] * c_cnts4[None, :]
    scale4 = (G4 / max(G4 - 1, 1)) * ((N4 - 1) / max(N4 - 1, 1))
    se_b4 = np.sqrt(np.maximum(scale4 * np.sum(u_b4 ** 2, axis=1), 1e-30)) / N4
    t_perm4 = np.abs(mu_b4 / se_b4)
    p_perm_h4 = float((int(np.sum(t_perm4 >= t_obs_h4 - 1e-12)) + 1) / (B_PERM + 1))
    t_crit_h4 = float(stats.t.ppf(0.975, df=fit_h4["df_cluster"]))
    ci_h4_ratio = [float(2.0 ** (mu_h4 - t_crit_h4 * se_h4)), float(2.0 ** (mu_h4 + t_crit_h4 * se_h4))]

    # Unbiased symmetric bounded normalized covariance rho_cov in [-1, +1] (null E[rho_cov] == 0)
    fit_h4_rho = ols_cluster_cr1(np.ones((len(rho_cov_h4), 1), dtype=float), rho_cov_h4, cl_h4)
    mu_rho4 = float(fit_h4_rho["beta"][0])
    se_rho4 = float(fit_h4_rho["se"][0])
    t_obs_rho4 = abs(float(fit_h4_rho["t"][0]))
    c_sums_rho4 = np.zeros(G4, dtype=float)
    np.add.at(c_sums_rho4, c4_idx, rho_cov_h4)
    mu_b_rho4 = (flips4 @ c_sums_rho4) / N4
    u_b_rho4 = flips4 * c_sums_rho4[None, :] - mu_b_rho4[:, None] * c_cnts4[None, :]
    se_b_rho4 = np.sqrt(np.maximum(scale4 * np.sum(u_b_rho4 ** 2, axis=1), 1e-30)) / N4
    t_perm_rho4 = np.abs(mu_b_rho4 / se_b_rho4)
    p_perm_rho4 = float((int(np.sum(t_perm_rho4 >= t_obs_rho4 - 1e-12)) + 1) / (B_PERM + 1))
    ci_rho4 = [round(mu_rho4 - t_crit_h4 * se_rho4, 5), round(mu_rho4 + t_crit_h4 * se_rho4, 5)]

    # Exact within-connection random L_post permutation null (Jensen inequality baseline for log2 ratio)
    df_s4 = df_unique.sort_values(["pre_skid", "post_skid"], kind="mergesort").reset_index(drop=True)
    pa4 = df_s4["pre_skid"].to_numpy(dtype=np.int64)
    qa4 = df_s4["post_skid"].to_numpy(dtype=np.int64)
    pk4 = (pa4 << 32) | (qa4 & 0xFFFFFFFF)
    _, st4, cn4 = np.unique(pk4, return_index=True, return_counts=True)
    soma_set4 = set(df_neurons[df_neurons["has_soma_tag"]]["skeleton_id"].astype(int).tolist())
    lp4_all = df_s4["L_pre_soma_um"].to_numpy(dtype=float)
    lq4_all = df_s4["L_post_soma_um"].to_numpy(dtype=float)
    rng_jensen = np.random.default_rng(SEED + 450)
    null_log2_per_conn = []
    for s_i, k_v in zip(st4[cn4 >= 4], cn4[cn4 >= 4]):
        s_i = int(s_i)
        k_v = int(k_v)
        if int(pa4[s_i]) not in soma_set4 or int(qa4[s_i]) not in soma_set4:
            continue
        lp_c = lp4_all[s_i:s_i+k_v]
        lq_c = lq4_all[s_i:s_i+k_v]
        denom_c = float(np.var(lp_c, ddof=1) + np.var(lq_c, ddof=1))
        if denom_c <= 1e-9 or float(np.var(lp_c + lq_c, ddof=1)) <= 1e-9:
            continue
        shuf_vals = []
        for _ in range(20):
            lq_p = rng_jensen.permutation(lq_c)
            vs_p = max(float(np.var(lp_c + lq_p, ddof=1)), 1e-12)
            shuf_vals.append(math.log2(vs_p / denom_c))
        null_log2_per_conn.append(float(np.mean(shuf_vals)))
    jensen_null_mean_log2 = float(np.mean(null_log2_per_conn)) if null_log2_per_conn else 0.0
    excess_log2_over_jensen_null = mu_h4 - jensen_null_mean_log2

    # --- H5: Bilateral Left-Right Homologous Neuron Pair Stereotypy & Shuffled Negative Control ---
    per_pre = df_conn[(df_conn["D_L_pre_um"] > 1e-6) & (df_conn["D_E_um"] > 1e-6)].groupby("pre_skid").agg(
        med_log2_dL=("D_L_pre_um", lambda s: float(np.log2(np.median(s)))),
        med_log2_tort=("D_L_pre_um", "count"),
        med_dL=("D_L_pre_um", "median"),
        med_dE=("D_E_um", "median"),
    )
    per_pre["log2_tort"] = np.log2(per_pre["med_dL"] / per_pre["med_dE"])
    pre_dict = per_pre.to_dict(orient="index")

    def eval_lr_pairs(col_name, seed_off):
        pairs = []
        seen = set()
        for _, row in df_neurons.iterrows():
            sk = int(row["skeleton_id"])
            pt = int(row[col_name])
            if pt <= 0 or sk in seen or pt in seen:
                continue
            if sk in pre_dict and pt in pre_dict:
                if row["hemisphere"] == "L":
                    l_sk, r_sk = sk, pt
                else:
                    l_sk, r_sk = pt, sk
                seen.add(l_sk)
                seen.add(r_sk)
                pairs.append({
                    "l_skid": l_sk,
                    "r_skid": r_sk,
                    "cell_class": str(row["cell_class"]),
                    "l_log2_dL": pre_dict[l_sk]["med_log2_dL"],
                    "r_log2_dL": pre_dict[r_sk]["med_log2_dL"],
                    "l_log2_tort": pre_dict[l_sk]["log2_tort"],
                    "r_log2_tort": pre_dict[r_sk]["log2_tort"],
                })
        pdf = pd.DataFrame(pairs)
        if len(pdf) < 5:
            return {"n_pairs": len(pdf), "spearman_rho_dL": 0.0, "p_perm_within_class": 1.0}
        xl = pdf["l_log2_dL"].to_numpy(dtype=float)
        xr = pdf["r_log2_dL"].to_numpy(dtype=float)
        tl = pdf["l_log2_tort"].to_numpy(dtype=float)
        tr = pdf["r_log2_tort"].to_numpy(dtype=float)
        rho_obs = float(stats.spearmanr(xl, xr).statistic)
        r_pearson = float(stats.pearsonr(xl, xr).statistic)
        rho_tort = float(stats.spearmanr(tl, tr).statistic)

        rl = stats.rankdata(xl)
        rr = stats.rankdata(xr)
        rl_c = rl - rl.mean()
        rr_c = rr - rr.mean()
        denom_r = math.sqrt(float(np.sum(rl_c ** 2) * np.sum(rr_c ** 2)))

        cls_arr = pdf["cell_class"].to_numpy()
        cls_groups = [np.where(cls_arr == c)[0] for c in np.unique(cls_arr)]
        rng_lr = np.random.default_rng(SEED + seed_off)
        null_rhos = np.empty(B_PERM, dtype=float)
        for b in range(B_PERM):
            perm_idx = np.empty(len(rr_c), dtype=np.int64)
            for g_idx in cls_groups:
                perm_idx[g_idx] = rng_lr.permutation(g_idx)
            null_rhos[b] = float(np.sum(rl_c * rr_c[perm_idx]) / max(denom_r, 1e-30))
        p_perm = float((int(np.sum(null_rhos >= rho_obs - 1e-12)) + 1) / (B_PERM + 1))
        global_null_rhos = np.empty(B_PERM, dtype=float)
        for b in range(B_PERM):
            g_idx = rng_lr.permutation(len(rr_c))
            global_null_rhos[b] = float(np.sum(rl_c * rr_c[g_idx]) / max(denom_r, 1e-30))
        tl_r = stats.rankdata(tl) - np.mean(stats.rankdata(tl))
        tr_r = stats.rankdata(tr) - np.mean(stats.rankdata(tr))
        denom_t = math.sqrt(float(np.sum(tl_r ** 2) * np.sum(tr_r ** 2)))
        tort_null = np.empty(B_PERM, dtype=float)
        for b in range(B_PERM):
            perm_idx = np.empty(len(tr_r), dtype=np.int64)
            for g_i in cls_groups:
                perm_idx[g_i] = rng_lr.permutation(g_i)
            tort_null[b] = float(np.sum(tl_r * tr_r[perm_idx]) / max(denom_t, 1e-30))
        p_perm_tort = float((int(np.sum(tort_null >= rho_tort - 1e-12)) + 1) / (B_PERM + 1))
        return {
            "n_pairs": int(len(pdf)),
            "spearman_rho_dL": round(rho_obs, 5),
            "pearson_r_dL": round(r_pearson, 5),
            "spearman_rho_tortuosity": round(rho_tort, 5),
            "p_perm_tortuosity_within_class": p_perm_tort,
            "p_perm_within_class": p_perm,
            "within_class_shuffled_baseline_mean_rho": round(float(np.mean(null_rhos)), 5),
            "within_class_shuffled_baseline_ci95": [round(float(np.percentile(null_rhos, 2.5)), 5), round(float(np.percentile(null_rhos, 97.5)), 5)],
            "global_shuffled_null_mean_rho": round(float(np.mean(global_null_rhos)), 5),
            "global_shuffled_null_ci95": [round(float(np.percentile(global_null_rhos, 2.5)), 5), round(float(np.percentile(global_null_rhos, 97.5)), 5)],
        }

    h5_strict = eval_lr_pairs("pair_partner_strict", 500)
    h5_extended = eval_lr_pairs("pair_partner_extended", 550)

    # --- Raw Uncollapsed Twigs Sensitivity Audit ---
    n_zero_de_unique = int((df_conn["D_E_um"] == 0).sum())
    if os.path.exists(raw_path):
        df_conn_raw = build_connection_table(df_raw, df_neurons)
        n_zero_de_raw = int((df_conn_raw["D_E_um"] == 0).sum())
    else:
        n_zero_de_raw = n_zero_de_unique

    # --- Holm-Bonferroni (m = 5) across pre-registered primary p-values ---
    raw_p5 = [
        p_perm_h1,
        res_h2["p_tost_10pct"],
        res_h3["p_tost_10pct"],
        p_perm_h4,
        h5_strict["p_perm_within_class"],
    ]
    holm_p5 = holm_bonferroni(raw_p5)

    results = {
        "study": "KONU-16-NOROBILIM-VERI Study 66 — Cross-Phylum Sibling-Synapse Cable Dispersion in Larval Drosophila Whole-Brain Connectome (Winding et al. 2023)",
        "zenodo_extension_of": "10.5281/zenodo.25047234",
        "seed": SEED,
        "permutations_B": B_PERM,
        "p_perm_floor": round(1.0 / (B_PERM + 1), 6),
        "dataset_summary": {
            "n_neurons_total": int(len(df_neurons)),
            "n_soma_tagged_neurons": int(df_neurons["has_soma_tag"].sum()),
            "n_axon_split_neurons": int(df_neurons["has_axon_split"].sum()),
            "n_raw_directed_links": int(len(df_raw)),
            "n_unique_tbar_contacts": int(len(df_unique)),
            "n_same_tbar_duplicate_twigs_collapsed": int(len(df_raw) - len(df_unique)),
            "n_multisynapse_connections_k_ge_2": int(len(df_conn)),
            "n_high_multiplicity_connections_k_ge_4": int((df_conn["k"] >= 4).sum()),
            "overall_median_D_L_pre_um": round(float(df_conn[df_conn["pre_has_soma"]]["D_L_pre_um"].median()), 4),
            "overall_median_D_L_post_um": round(float(df_conn[df_conn["post_has_soma"]]["D_L_post_um"].median()), 4),
            "overall_median_D_E_um": round(float(df_conn[df_conn["pre_has_soma"]]["D_E_um"].median()), 4),
        },
        "positive_and_methodological_controls": {
            "tree_trunk_cancellation_pure_axon_n": int(len(sp_pure)),
            "tree_trunk_cancellation_max_abs_diff_um": round(max_diff_pure, 10),
            "cross_split_mixed_compartment_n": int(len(sp_mixed)),
            "cross_split_mixed_median_abs_diff_um": round(med_diff_mixed, 4),
            "zero_DE_connections_after_tbar_dedup": n_zero_de_unique,
            "zero_DE_connections_without_tbar_dedup": n_zero_de_raw,
        },
        "H1_spatial_spread_and_class_collapse": {
            "n_connections": int(len(h1_sub)),
            "n_presynaptic_clusters": int(fit_m2["G"]),
            "n_cell_classes": int(len(valid_classes)),
            "beta_log2_DE": round(beta_de, 5),
            "se_cr1_log2_DE": round(se_de, 5),
            "ci95_log2_DE": [round(beta_de - t_crit_h1 * se_de, 5), round(beta_de + t_crit_h1 * se_de, 5)],
            "t_cr1_log2_DE": round(t_obs_h1, 4),
            "p_perm": p_perm_h1,
            "p_holm5": round(holm_p5[0], 6),
            "r2_m0_class_only": round(fit_m0["r2"], 5),
            "r2_m1_class_k_L": round(fit_m1["r2"], 5),
            "r2_de_k_L_without_class": round(fit_no_cls["r2"], 5),
            "r2_m2_full": round(fit_m2["r2"], 5),
            "delta_r2_class_given_DE_k_L": round(delta_r2_class, 5),
            "class_r2_collapse_pct": round(r2_class_collapse_pct, 2),
            "class_effect_iqr_m0_oct": round(iqr_m0, 4),
            "class_effect_iqr_m2_oct": round(iqr_m2, 4),
            "class_effect_iqr_collapse_pct": round(iqr_collapse_pct, 2),
            "class_effect_range_m0_oct": round(range_m0, 4),
            "class_effect_range_m2_oct": round(range_m2, 4),
            "class_effect_range_collapse_pct": round(range_collapse_pct, 2),
            "per_class_table": class_summary,
        },
        "H2_within_presynaptic_arbor_sibling_vs_nonsibling": {
            **res_h2,
            "p_holm5": round(holm_p5[1], 6),
        },
        "H3_within_postsynaptic_arbor_sibling_vs_nonsibling": {
            **res_h3,
            "p_holm5": round(holm_p5[2], 6),
        },
        "H4_pre_plus_post_cable_variance_k_ge_4": {
            "n_connections": int(len(y_h4)),
            "n_presynaptic_clusters": int(fit_h4["G"]),
            "mean_log2_var_ratio": round(mu_h4, 5),
            "se_cr1_log2_var_ratio": round(se_h4, 5),
            "geomean_var_ratio": round(float(2.0 ** mu_h4), 5),
            "geomean_var_ratio_ci95": [round(x, 5) for x in ci_h4_ratio],
            "median_var_ratio": round(float(2.0 ** np.median(y_h4)), 5),
            "jensen_within_conn_shuffle_null_mean_log2": round(jensen_null_mean_log2, 5),
            "jensen_within_conn_shuffle_null_geomean_ratio": round(float(2.0 ** jensen_null_mean_log2), 5),
            "excess_log2_over_within_conn_shuffle_null": round(excess_log2_over_jensen_null, 5),
            "mean_normalized_cov_rho": round(mu_rho4, 5),
            "se_cr1_normalized_cov_rho": round(se_rho4, 5),
            "ci95_normalized_cov_rho": ci_rho4,
            "t_cr1_normalized_cov_rho": round(float(fit_h4_rho["t"][0]), 4),
            "p_perm_normalized_cov_rho": p_perm_rho4,
            "median_normalized_cov_rho": round(float(np.median(rho_cov_h4)), 5),
            "frac_positive_cov": round(float(np.mean(rho_cov_h4 > 0)), 4),
            "t_cr1": round(float(fit_h4["t"][0]), 4),
            "p_perm": p_perm_h4,
            "p_holm5": round(holm_p5[3], 6),
        },
        "H5_bilateral_left_right_homolog_stereotypy": {
            "strict_reciprocal_pairs": {
                **h5_strict,
                "p_holm5": round(holm_p5[4], 6),
            },
            "extended_mw_pairs_sensitivity": h5_extended,
        },
        "holm_bonferroni_m5_summary": [
            {"id": "H1", "raw_p": raw_p5[0], "p_holm5": round(holm_p5[0], 6), "significant_fwer05": bool(holm_p5[0] < 0.05)},
            {"id": "H2_TOST_10pct", "raw_p": raw_p5[1], "p_holm5": round(holm_p5[1], 6), "significant_fwer05": bool(holm_p5[1] < 0.05)},
            {"id": "H3_TOST_10pct", "raw_p": raw_p5[2], "p_holm5": round(holm_p5[2], 6), "significant_fwer05": bool(holm_p5[2] < 0.05)},
            {"id": "H4", "raw_p": raw_p5[3], "p_holm5": round(holm_p5[3], 6), "significant_fwer05": bool(holm_p5[3] < 0.05)},
            {"id": "H5", "raw_p": raw_p5[4], "p_holm5": round(holm_p5[4], 6), "significant_fwer05": bool(holm_p5[4] < 0.05)},
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(out_dir, "study66_l1em_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/var/tmp/l1em_winding2023_cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-class-neurons", type=int, default=10)
    ap.add_argument("--min-matched-sib", type=int, default=10)
    ap.add_argument("--export-fixture", default=None)
    ap.add_argument("--permutations", type=int, default=10000)
    args = ap.parse_args()
    global B_PERM
    B_PERM = int(args.permutations)
    res = run_analysis(
        args.data_dir,
        args.out_dir,
        min_class_neurons=args.min_class_neurons,
        min_matched_sib=args.min_matched_sib,
        export_fixture=args.export_fixture,
    )
    print(json.dumps(res["holm_bonferroni_m5_summary"], indent=2))

if __name__ == "__main__":
    main()
