import os, time, math, pickle, ctypes
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np, pandas as pd
from scipy import stats

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0: return p
    o = np.argsort(p)
    r = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    q = np.empty_like(p)
    q[o] = np.clip(r, 0.0, 1.0)
    return q

def fl_perm_vec(x, y, Z, strata_raw, n_perm=2000, seed=42):
    uniq_s, s_int = np.unique(strata_raw, return_inverse=True)
    k_s = len(uniq_s)
    cnts = np.maximum(np.bincount(s_int, minlength=k_s), 1).astype(np.float64)
    xt = x - (np.bincount(s_int, weights=x, minlength=k_s)/cnts)[s_int]
    yt = y - (np.bincount(s_int, weights=y, minlength=k_s)/cnts)[s_int]
    Zt = np.column_stack([Z[:, j] - (np.bincount(s_int, weights=Z[:, j], minlength=k_s)/cnts)[s_int] for j in range(Z.shape[1])])
    Q, R = np.linalg.qr(Zt, mode='reduced')
    Q = Q[:, np.abs(np.diag(R)) > 1e-10]
    xr = xt - Q @ (Q.T @ xt)
    yr = yt - Q @ (Q.T @ yt)
    nx, ny = np.linalg.norm(xr), np.linalg.norm(yr)
    if nx < 1e-12 or ny < 1e-12:
        return 0.0, 1.0, 1.0
    xu, yu = xr / nx, yr / ny
    r_obs = float(np.dot(xu, yu))
    df_res = max(len(x) - k_s - Q.shape[1] - 1, 1)
    sxx = nx * nx
    beta = float(np.dot(xr, yr)) / sxx
    e = yr - beta * xr
    h = np.clip((xr*xr)/sxx + np.sum(Q*Q, axis=1) + 1.0/cnts[s_int], 0.0, 0.99)
    se_hc3 = math.sqrt(float(np.sum((xr * e / (1.0 - h))**2))) / sxx
    p_hc3 = float(2.0 * stats.t.sf(abs(beta / max(se_hc3, 1e-15)), df=df_res))
    # Fast C++ OpenMP stratified permutation via libperm.so!
    out = np.zeros(5, dtype=np.float64)
    lib.stratified_perm_corr(
        np.ascontiguousarray(xr, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        np.ascontiguousarray(yr, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        np.ascontiguousarray(s_int, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(len(x)), ctypes.c_int32(k_s), ctypes.c_int32(n_perm), ctypes.c_uint64(seed),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return r_obs, float(out[3]), p_hc3

t0 = time.time()
lib = ctypes.CDLL('/var/tmp/microns_2p_lab/libperm.so')
lib.stratified_perm_corr.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]
lib.qap_node_perm_pairs.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]

DATA_DIR = '/var/tmp/microns_2p_lab/data'
m1 = pd.read_parquet(f'{DATA_DIR}/master_single_c1_pr1871.parquet')
m2 = pd.read_parquet(f'{DATA_DIR}/master_single_c2_expanded.parquet')

predictors = [
    'ptc_sd_tau_all_cal', 'ptc_ms2_sd_cal', 'ptc_ms3_sd_cal',
    'med_dT_ptc_cal', 'med_dT_ptc_myel', 'sd_dT_ptc_cal',
    'frac_tight_ptc_myel', 'med_dT_dtc_minus_ptc_myel'
]
outcomes = [
    ('onset_tsi_clip', True), ('onset_tsi_scenecut', True), ('temp_sharpness_hf', True),
    ('lifetime_sparseness', True), ('acf_tau50_ms', True), ('osi_iv', True), ('gosi_iv', True),
    ('OSI', True), ('DSI', True), ('gOSI', True), ('gDSI', True),
    ('oracle_emp_30hz', False), ('cc_max', False)
]

def conf_mat(sub, inc_rate):
    y_z = (sub['y'].values - sub['y'].mean()) / max(sub['y'].std(), 1.0)
    r_c = (sub['r_col_horiz_um'].values - sub['r_col_horiz_um'].mean()) / max(sub['r_col_horiz_um'].std(), 1.0)
    c = [y_z, y_z**2, r_c, r_c**2, np.log1p(sub['exc_w_syn'].fillna(0).values), np.log1p(sub['ptc_w_syn'].fillna(0).values), np.log1p(sub['dtc_w_syn'].fillna(0).values), sub['exc_k_syn'].fillna(0).values, sub['ptc_k_syn'].fillna(0).values, sub['dtc_k_syn'].fillna(0).values, sub['ptc_frac_w'].fillna(0.5).values, sub['ptc_mean_d_soma'].fillna(100.0).values, sub['exc_mean_d_soma'].fillna(150.0).values, (sub['brain_area'].fillna('V1').astype(str).isin(['V1', 'VISp'])).astype(np.float64).values]
    if inc_rate and 'mean_rate_30hz' in sub.columns:
        c.append(np.log1p(np.maximum(sub['mean_rate_30hz'].fillna(0.0).values, 0.0)))
    return np.column_stack(c)

print('=== PART 1 START ===', flush=True)
sd_ctr = 100
for df, lbl, mo, v1 in [
    (m1[m1['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C1_PR1871_ManualDing', -1.0, False),
    (m1[m1['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C1_PR1871_Reliable_V1', 0.15, True),
    (m2[m2['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C2_Expanded_ManualDing', -1.0, False),
    (m2[m2['coreg_tier'].isin(['ding_2025', 'manual_v4'])], 'C2_Expanded_Reliable_V1', 0.15, True),
]:
    w = df.copy()
    if v1:
        ba = w['ding_brain_area'].fillna(w['brain_area']).fillna('V1').astype(str)
        w = w[ba.isin(['V1', 'VISp'])].copy()
    if mo > 0:
        w = w[w['oracle_emp_30hz'].fillna(-1.0) >= mo].copy()
    rows = []
    for pcol in predictors:
        if pcol not in w.columns: continue
        mp = w[pcol].notna() & np.isfinite(w[pcol])
        for ycol, ir in outcomes:
            if ycol not in w.columns: continue
            m = mp & w[ycol].notna() & np.isfinite(w[ycol])
            sub = w[m]
            if len(sub) < 35: continue
            sd_ctr += 1
            Z = conf_mat(sub, ir)
            st = (sub['layer'].astype(str) + '_' + sub['use_session'].fillna(0).astype(int).astype(str) + '_' + sub['use_scan_idx'].fillna(0).astype(int).astype(str)).values
            rp, pp, ph = fl_perm_vec(sub[pcol].values.astype(np.float64), sub[ycol].values.astype(np.float64), Z, st, n_perm=2000, seed=sd_ctr)
            rows.append((pcol, ycol, len(sub), rp, pp, ph))
    rdf = pd.DataFrame(rows, columns=['pred', 'out', 'n', 'r_part', 'p_perm', 'p_hc3'])
    rdf['q_perm'] = bh_fdr(rdf['p_perm'].values)
    rdf['q_hc3'] = bh_fdr(rdf['p_hc3'].values)
    print(f'[{time.time()-t0:.1f}s] {lbl}: tests={len(rdf)} | q_perm<0.05={(rdf["q_perm"]<0.05).sum()} | q_perm<0.10={(rdf["q_perm"]<0.10).sum()} | q_hc3<0.05={(rdf["q_hc3"]<0.05).sum()}', flush=True)
    for _, r in rdf.sort_values('p_perm').head(4).iterrows():
        print(f'   {r["pred"]:26s} -> {r["out"]:20s} | n={int(r["n"]):5d} | r_part={r["r_part"]:+.4f} | p_perm={r["p_perm"]:.4f} (q={r["q_perm"]:.4f}) | p_hc3={r["p_hc3"]:.4f} (q_hc3={r["q_hc3"]:.4f})', flush=True)

print('=== PART 2 START (LOADING SCAN VECS) ===', flush=True)
import step4_falsification_suite as s4
s4.multipletests = lambda p, method='fdr_bh': (None, bh_fdr(p), None, None)
orig_fl = s4.run_freedman_lane_perm
s4.run_freedman_lane_perm = lambda x, y, Z_df, strata, n_perm=2000, seed=42, use_ranks=False: orig_fl(x, y, Z_df, strata, n_perm=2000, seed=seed, use_ranks=use_ranks)
e1 = pd.read_parquet(f'{DATA_DIR}/edges_agg_c1.parquet')
t1 = pd.read_parquet(f'{DATA_DIR}/tri_ffi_c1.parquet')
e2 = pd.read_parquet(f'{DATA_DIR}/edges_agg_c2.parquet')
t2 = pd.read_parquet(f'{DATA_DIR}/tri_ffi_c2.parquet')
with open(f'{DATA_DIR}/scan_norm_vecs.pkl', 'rb') as f:
    scan_vecs = pickle.load(f)
print(f'[{time.time()-t0:.1f}s] Loaded scan_vecs, running C1_PR1871_Exact3D pairwise...', flush=True)
p_c1, _, _ = s4.run_pairwise_noise_signal_battery(m1, e1, t1, scan_vecs, 'C1_PR1871_Exact3D')
p_c1.to_parquet(f'{DATA_DIR}/results_part2_c1.parquet', index=False)
print(f'[{time.time()-t0:.1f}s] C1_PR1871_Exact3D: tests={len(p_c1)} | FL_q<0.05={(p_c1["q_fdr_lin"]<0.05).sum()} | QAP_q<0.05={(p_c1["q_fdr_qap"].fillna(1)<0.05).sum()} | FL_q<0.10={(p_c1["q_fdr_lin"]<0.10).sum()}', flush=True)
for _, r in p_c1.sort_values('p_perm_lin').head(6).iterrows():
    print(f'   [{r["design"]}] {r["predictor"]:22s} -> {r["outcome"]:22s} | n={int(r["n"]):5d} | r_part={r["r_part"]:+.4f} | p_FL={r["p_perm_lin"]:.4f} (q={r["q_fdr_lin"]:.4f}) | p_QAP={r["p_qap_2000"]:.4f} (q_QAP={r["q_fdr_qap"]:.4f})', flush=True)

print(f'[{time.time()-t0:.1f}s] Running C2_Expanded_3D pairwise...', flush=True)
p_c2, _, _ = s4.run_pairwise_noise_signal_battery(m2, e2, t2, scan_vecs, 'C2_Expanded_3D')
p_c2.to_parquet(f'{DATA_DIR}/results_part2_c2.parquet', index=False)
print(f'[{time.time()-t0:.1f}s] C2_Expanded_3D: tests={len(p_c2)} | FL_q<0.05={(p_c2["q_fdr_lin"]<0.05).sum()} | QAP_q<0.05={(p_c2["q_fdr_qap"].fillna(1)<0.05).sum()} | FL_q<0.10={(p_c2["q_fdr_lin"]<0.10).sum()}', flush=True)
for _, r in p_c2.sort_values('p_perm_lin').head(6).iterrows():
    print(f'   [{r["design"]}] {r["predictor"]:22s} -> {r["outcome"]:22s} | n={int(r["n"]):5d} | r_part={r["r_part"]:+.4f} | p_FL={r["p_perm_lin"]:.4f} (q={r["q_fdr_lin"]:.4f}) | p_QAP={r["p_qap_2000"]:.4f} (q_QAP={r["q_fdr_qap"]:.4f})', flush=True)
print('=== ALL DONE ===', flush=True)
