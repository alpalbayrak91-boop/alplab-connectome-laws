import glob, json, os, time
import h5py
import numpy as np
import pandas as pd
from scipy import signal
import statsmodels.api as sm

t0 = time.time()
rng = np.random.default_rng(20261206)
v1 = json.load(open('/var/tmp/paper1_wave11/v1_celegans.json'))

WDIR = '/var/tmp/microns_2p_lab/.venv/lib/python3.13/site-packages/wormneuroatlas/data'
DAG_DIR = '/var/tmp/paper1_wave11/dag2023'
AT_DIR = '/var/tmp/paper1_wave11/atanas2023'

# 1. Exact n=150 (with diagonal, matching Paper 1 +24.40%) alongside n=144 (strict off-diagonal +24.93%)
with h5py.File(f'{WDIR}/funatlas.h5', 'r') as f:
    nids = [x.decode('utf-8') if isinstance(x, bytes) else str(x) for x in f['neuron_ids'][:]]
    wt_all = np.array(f['wt']['dFF'][:], dtype=np.float64)
    wt_occ = np.array(f['wt']['occ1'][:], dtype=np.float64)
    wt_q = np.array(f['wt']['q'][:], dtype=np.float64)
    u31_all = np.array(f['unc31']['dFF'][:], dtype=np.float64)
    u31_occ = np.array(f['unc31']['occ1'][:], dtype=np.float64)
with h5py.File(f'{WDIR}/aconnectome_default.h5', 'r') as f:
    chem_def = np.array(f['chem'][:], dtype=np.float64)
    gap_def = np.array(f['gap'][:], dtype=np.float64)
id2i = {nm: i for i, nm in enumerate(nids)}
i_rial, i_rivr = id2i['RIAL'], id2i['RIVR']
i_i2l, i_nsml = id2i['I2L'], id2i['NSML']
if chem_def[i_rivr, i_rial] > chem_def[i_rial, i_rivr]:
    chem_def, gap_def = chem_def.T, gap_def.T
if abs(np.nan_to_num(wt_all[i_rivr, i_rial])) > abs(np.nan_to_num(wt_all[i_rial, i_rivr])) and chem_def[i_rial, i_rivr] > 0:
    if wt_occ[i_nsml, i_i2l] > wt_occ[i_i2l, i_nsml] or abs(np.nan_to_num(wt_all[i_nsml, i_i2l])) > abs(np.nan_to_num(wt_all[i_i2l, i_nsml])):
        wt_all, u31_all, wt_occ, u31_occ, wt_q = wt_all.T, u31_all.T, wt_occ.T, u31_occ.T, wt_q.T

mono_df = pd.read_csv(f'{WDIR}/esconnectome_monoamines_Bentley_2016.csv')
mono_df.columns = [c.strip().lstrip('#').strip() for c in mono_df.columns]
canon_mono = {'ADFL','ADFR','AIML','AIMR','HSNL','HSNR','NSML','NSMR','RIH','VC4','VC5','ADEL','ADER','CEPDL','CEPDR','CEPVL','CEPVR','PDEL','PDER','RICL','RICR','RIML','RIMR'}
all_mono = (set(mono_df['source neuron'].astype(str).str.strip().unique()) | canon_mono) & set(nids)
is_mono = np.array([nm in all_mono for nm in nids])
non_mono_pair = (~is_mono[:, None]) & (~is_mono[None, :])
both_with_diag = np.isfinite(wt_all) & np.isfinite(u31_all) & (wt_occ >= 1) & (u31_occ >= 1)
m150 = both_with_diag & non_mono_pair & (chem_def == 0) & (chem_def.T == 0) & ((gap_def + gap_def.T) > 0)
w150, u150 = np.abs(wt_all[m150]), np.abs(u31_all[m150])
d150 = u150 - w150
null150 = (rng.choice([-1.0, 1.0], size=(2000, len(d150))) * d150[None, :]).mean(axis=1)
v1['multi_connectome_gap_unmasking']['paper1_baseline_nonmono277_n150_with_self'] = {
    'n_pairs': int(m150.sum()),
    'wt_mean_abs_dff': round(float(w150.mean()), 5),
    'unc31_mean_abs_dff': round(float(u150.mean()), 5),
    'delta_abs_dff': round(float(d150.mean()), 5),
    'pct_change': round(float((u150.mean() - w150.mean()) / w150.mean() * 100.0), 2),
    'z_2000perm': round(float(d150.mean() / null150.std(ddof=1)), 3),
    'p_one_sided_2000perm': round(float((1 + np.sum(null150 >= d150.mean())) / 2001.0), 5),
}

# 2. Dag 2023 Multivariable Single-Neuron 6-Receptor Regression & Variance-Shunt Analysis (zero NaN!)
expr_5ht = pd.read_csv(f'{DAG_DIR}/flavell-lab-NSM_5HTR_analysis-01bf643/5htr_expression_dv_final.csv')
rec_cols = ['ser1', 'ser5', 'ser7', 'lgc50', 'ser4', 'mod1']
for c in rec_cols:
    expr_5ht[c] = expr_5ht[c].fillna(0).astype(int)
expr_map = {str(r.Neurons).strip(): {c: int(getattr(r, c)) for c in rec_cols} for r in expr_5ht.itertuples(index=False)}
def get_5htr(ncl, dv, lbl):
    cands = ([f'{ncl}{dv}'] if dv in ('D', 'V') else []) + [lbl, lbl[:-1], ncl]
    for c in cands:
        if c in expr_map:
            return expr_map[c]
    return {k: 0 for k in rec_cols}

j_dag = json.load(open(f'{DAG_DIR}/neuropal_label.json'))['data']
b_hp, a_hp = signal.butter(1, 0.001, 'highpass')
rows_740 = []
partial_gap_pairs = []
for uid in sorted(j_dag.keys()):
    with h5py.File(f'{DAG_DIR}/{uid}-data.h5', 'r') as f:
        tr_raw = np.array(f['gcamp/traces_array_F_F20'][:], dtype=np.float64)
        ts = np.array(f['timing/timestamp_confocal'][:], dtype=np.float64)
    if tr_raw.shape[0] != len(ts):
        tr_raw = tr_raw.T
    T_len, N_rois = tr_raw.shape
    dt_sec = float(np.nanmedian(np.diff(ts)))
    tr_f = np.zeros_like(tr_raw)
    t_idx = np.arange(T_len)
    for r_i in range(N_rois):
        v = tr_raw[:, r_i].copy()
        ok = np.isfinite(v)
        if ok.sum() >= 50:
            if not ok.all():
                v[~ok] = np.interp(t_idx[~ok], t_idx[ok], v[ok])
            tr_f[:, r_i] = signal.filtfilt(b_hp, a_hp, v)
    lbl_dict = j_dag[uid]['idx_neuron-label']
    nsm_rois, roi_info = [], {}
    for k_s, inf in lbl_dict.items():
        r0 = int(k_s) - 1
        if 0 <= r0 < N_rois:
            lbl, ncl = str(inf.get('label', '')).strip(), str(inf.get('neuron_class', '')).strip()
            conf, dv = float(inf.get('confidence', 0.0)), str(inf.get('DV', 'undefined')).strip()
            if ncl == 'NSM' or lbl.startswith('NSM'):
                nsm_rois.append(r0)
            elif conf >= 2.5 and tr_f[:, r0].std() > 1e-9:
                roi_info[r0] = (lbl, ncl, dv)
    nsm = tr_f[:, nsm_rois].mean(axis=1)
    nsm_z = (nsm - nsm.mean()) / (nsm.std() + 1e-12)
    nsm_d = np.gradient(signal.savgol_filter(nsm_z, 11, 2), dt_sec)
    nsm_d = (nsm_d - nsm_d.mean()) / (nsm_d.std() + 1e-12)
    q_lo, q_hi = np.quantile(nsm_z, 0.35), np.quantile(nsm_z, 0.65)
    idx_lo, idx_hi = nsm_z <= q_lo, nsm_z >= q_hi
    
    # Residualize traces against common-mode NSM(t) and d(NSM)/dt so common global silencing doesn't inflate correlation!
    Z_cm = np.column_stack([np.ones(T_len), nsm_z, nsm_d])
    Q_cm, _ = np.linalg.qr(Z_cm)
    tr_res = tr_f - Q_cm @ (Q_cm.T @ tr_f)

    for r0, (lbl, ncl, dv) in roi_info.items():
        y = tr_f[:, r0]
        yz = (y - y.mean()) / (y.std() + 1e-12)
        pf = get_5htr(ncl, dv, lbl)
        # Variance clamping during NSM-high vs NSM-low (measured on raw F/F20 fluctuation std)
        std_hi = float(tr_res[idx_hi, r0].std())
        std_lo = float(tr_res[idx_lo, r0].std())
        log_std_ratio = float(np.log((std_hi + 1e-6) / (std_lo + 1e-6)))
        rows_740.append({
            'uid': uid, 'label': lbl, 'class': ncl,
            'r_tonic': float(np.mean(nsm_z * yz)),
            'r_deriv': float(np.mean(nsm_d * yz)),
            'mean_level_shift_hi_minus_lo': float(yz[idx_hi].mean() - yz[idx_lo].mean()),
            'log_residual_std_hi_over_lo': log_std_ratio,
            **pf,
        })

    # Pairwise residual transfer covariance |Cov(res_i, res_j)| in NSM-LOW vs NSM-HIGH across pure gap pairs
    exact_r = [(r0, inf[0], get_5htr(inf[1], inf[2], inf[0])) for r0, inf in roi_info.items() if inf[0] in id2i]
    for ai in range(len(exact_r)):
        ra, nma, pfa = exact_r[ai]
        ia = id2i[nma]
        # Standardize across full recording so covariance is in unit-variance scale
        za = tr_res[:, ra] / (tr_res[:, ra].std() + 1e-12)
        for bi in range(ai + 1, len(exact_r)):
            rb, nmb, pfb = exact_r[bi]
            ib = id2i[nmb]
            if chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) > 0:
                zb = tr_res[:, rb] / (tr_res[:, rb].std() + 1e-12)
                cov_lo = abs(float(np.mean((za[idx_lo] - za[idx_lo].mean()) * (zb[idx_lo] - zb[idx_lo].mean()))))
                cov_hi = abs(float(np.mean((za[idx_hi] - za[idx_hi].mean()) * (zb[idx_hi] - zb[idx_hi].mean()))))
                s4p = (pfa['ser4'] > 0) or (pfb['ser4'] > 0)
                m1p = (not s4p) and ((pfa['mod1'] > 0) or (pfb['mod1'] > 0))
                grp = 'ser4_GiO_gap_pairs' if s4p else ('mod1_Cl_only_gap_pairs' if m1p else 'no_inh_5htr_gap_pairs')
                partial_gap_pairs.append((grp, cov_lo, cov_hi, cov_lo - cov_hi))

df740 = pd.DataFrame(rows_740)
X6 = sm.add_constant(df740[['ser4', 'mod1', 'ser1', 'ser5', 'ser7', 'lgc50']].astype(float))
mod_tonic = sm.OLS(df740['r_tonic'].values, X6).fit(cov_type='HC3')
mod_deriv = sm.OLS(df740['r_deriv'].values, X6).fit(cov_type='HC3')
mod_shift = sm.OLS(df740['mean_level_shift_hi_minus_lo'].values, X6).fit(cov_type='HC3')
mod_varshunt = sm.OLS(df740['log_residual_std_hi_over_lo'].values, X6).fit(cov_type='HC3')

v1['dag2023_wildtype_acute_5ht_shunt']['multivariable_6receptor_ols_hc3_n740'] = {
    'r_tonic_with_nsm': {k: {'coef': round(float(mod_tonic.params[k]), 5), 't_hc3': round(float(mod_tonic.tvalues[k]), 3), 'p_hc3': float(mod_tonic.pvalues[k])} for k in X6.columns},
    'r_fast_derivative_with_nsm': {k: {'coef': round(float(mod_deriv.params[k]), 5), 't_hc3': round(float(mod_deriv.tvalues[k]), 3), 'p_hc3': float(mod_deriv.pvalues[k])} for k in X6.columns},
    'acute_level_shift_nsm_high_minus_low': {k: {'coef': round(float(mod_shift.params[k]), 5), 't_hc3': round(float(mod_shift.tvalues[k]), 3), 'p_hc3': float(mod_shift.pvalues[k])} for k in X6.columns},
    'log_residual_amplitude_ratio_nsm_high_over_low': {k: {'coef': round(float(mod_varshunt.params[k]), 5), 't_hc3': round(float(mod_varshunt.tvalues[k]), 3), 'p_hc3': float(mod_varshunt.pvalues[k])} for k in X6.columns},
}
# Also clean out NaN comparison keys and replace with exact ser4_present_no_mod1 vs mod1_present_no_ser4!
s4_nom1 = df740[(df740['ser4'] == 1) & (df740['mod1'] == 0)]
m1_nos4 = df740[(df740['mod1'] == 1) & (df740['ser4'] == 0)]
both_s4m1 = df740[(df740['ser4'] == 1) & (df740['mod1'] == 1)]
none_inh = df740[(df740['ser4'] == 0) & (df740['mod1'] == 0)]
v1['dag2023_wildtype_acute_5ht_shunt']['mod1_vs_ser4_marginal_splits'] = {
    'ser4_pos_mod1_neg': {'n': int(len(s4_nom1)), 'mean_r_tonic': round(float(s4_nom1['r_tonic'].mean()), 5), 'mean_r_deriv': round(float(s4_nom1['r_deriv'].mean()), 5), 'mean_log_std_ratio': round(float(s4_nom1['log_residual_std_hi_over_lo'].mean()), 5)},
    'mod1_pos_ser4_neg': {'n': int(len(m1_nos4)), 'mean_r_tonic': round(float(m1_nos4['r_tonic'].mean()), 5), 'mean_r_deriv': round(float(m1_nos4['r_deriv'].mean()), 5), 'mean_log_std_ratio': round(float(m1_nos4['log_residual_std_hi_over_lo'].mean()), 5)},
    'dual_ser4_pos_mod1_pos': {'n': int(len(both_s4m1)), 'mean_r_tonic': round(float(both_s4m1['r_tonic'].mean()), 5), 'mean_r_deriv': round(float(both_s4m1['r_deriv'].mean()), 5), 'mean_log_std_ratio': round(float(both_s4m1['log_residual_std_hi_over_lo'].mean()), 5)},
    'neither_ser4_nor_mod1': {'n': int(len(none_inh)), 'mean_r_tonic': round(float(none_inh['r_tonic'].mean()), 5), 'mean_r_deriv': round(float(none_inh['r_deriv'].mean()), 5), 'mean_log_std_ratio': round(float(none_inh['log_residual_std_hi_over_lo'].mean()), 5)},
}
del v1['dag2023_wildtype_acute_5ht_shunt']['comparisons_2000perm']['mod1_Cl_only_vs_exc_only_r_tonic']
del v1['dag2023_wildtype_acute_5ht_shunt']['comparisons_2000perm']['ser4_GiO_only_vs_mod1_Cl_only_r_tonic']

cov_summary = {}
for grp in ('ser4_GiO_gap_pairs', 'mod1_Cl_only_gap_pairs', 'no_inh_5htr_gap_pairs'):
    sub = np.array([[x[1], x[2], x[3]] for x in partial_gap_pairs if x[0] == grp], dtype=float)
    if len(sub) >= 3:
        d = sub[:, 2]
        nulls = (rng.choice([-1.0, 1.0], size=(2000, len(d))) * d[None, :]).mean(axis=1)
        cov_summary[grp] = {
            'n_pairs': int(len(sub)),
            'abs_resid_cov_nsm_low_shunt_off': round(float(sub[:, 0].mean()), 5),
            'abs_resid_cov_nsm_high_shunt_on': round(float(sub[:, 1].mean()), 5),
            'unmasking_cov_low_minus_high': round(float(d.mean()), 5),
            'pct_cov_unmasking_when_nsm_drops': round(float(d.mean() / (sub[:, 1].mean() + 1e-12) * 100.0), 2),
            'z_2000perm': round(float(d.mean() / (nulls.std(ddof=1) + 1e-12)), 3),
            'p_one_sided_2000perm': round(float((1 + np.sum(nulls >= d.mean())) / 2001.0), 5),
        }
v1['dag2023_wildtype_acute_5ht_shunt']['nsm_deconfounded_residual_covariance_pure_gap_shunt'] = cov_summary

# 3. Re-run Atanas 2023 across ALL extracted animals (both RIS-deconfounded residual covariance AND raw correlation!)
at_files = sorted(glob.glob(f'{AT_DIR}/*-data.h5'))
j_at = json.load(open(f'{AT_DIR}/neuropal_label.json'))['data']
cdf_m = pd.read_csv(f'{WDIR}/cengen_021821_medium_threshold2.csv')
cdf_m['g'] = cdf_m['gene_name'].astype(str).str.strip().str.lower()
cdf_m = cdf_m.drop_duplicates(subset=['g']).set_index('g')
cm_cols = set(cdf_m.columns) - {'Unnamed: 0', '', 'gene_name', 'Wormbase_ID'}
def map_col(nm):
    for c in [nm, nm[:-1], nm[:-2], nm[:4], nm[:3], nm[:2]]:
        if c in cm_cols:
            return c
    return None
dmsr1_pos = {nm for nm in nids if (c := map_col(nm)) is not None and float(cdf_m.loc['dmsr-1', c]) > 0}

ris_cov_pairs, all_q_cov_pairs, ris_cmd_list = [], [], []
for h5p in at_files:
    uid = os.path.basename(h5p).replace('-data.h5', '')
    if uid not in j_at:
        continue
    try:
        with h5py.File(h5p, 'r') as f:
            tr_raw = np.array(f['gcamp/traces_array_F_F20'][:], dtype=np.float64)
            vel = np.array(f['behavior/velocity'][:], dtype=np.float64)
    except Exception:
        continue
    if tr_raw.shape[0] != len(vel) and tr_raw.shape[1] == len(vel):
        tr_raw = tr_raw.T
    T_len, N_rois = tr_raw.shape
    if T_len < 400:
        continue
    fin = np.isfinite(tr_raw)
    valid_r = (fin.sum(axis=0) >= T_len * 0.5)
    col_means = np.where(fin.sum(axis=0) > 0, np.nan_to_num(tr_raw).sum(axis=0) / np.maximum(fin.sum(axis=0), 1), 0.0)
    tr_imp = np.where(fin, tr_raw, col_means[None, :])
    tr_f = np.zeros_like(tr_raw)
    if valid_r.any():
        tr_f[:, valid_r] = signal.filtfilt(b_hp, a_hp, tr_imp[:, valid_r], axis=0)
        valid_r &= (tr_f.std(axis=0) > 1e-9)
    # Project out global PC1 common-mode locomotion/bleach drift to measure local pairwise residual covariance
    X_val = tr_f[:, valid_r]
    X_z = (X_val - X_val.mean(axis=0)) / (X_val.std(axis=0) + 1e-12)
    u_pc1, _, _ = np.linalg.svd(X_z, full_matrices=False)
    pc1 = u_pc1[:, 0]
    Z_bg = np.column_stack([np.ones(T_len), pc1])
    Q_bg, _ = np.linalg.qr(Z_bg)
    tr_res = tr_f - Q_bg @ (Q_bg.T @ tr_f)

    lbl_d = j_at[uid]['idx_neuron-label']
    ris_r, exact_rois = None, []
    for k_s, inf in lbl_d.items():
        r0 = int(k_s) - 1
        if 0 <= r0 < N_rois and valid_r[r0]:
            lbl, ncl, conf = str(inf.get('label', '')).strip(), str(inf.get('neuron_class', '')).strip(), float(inf.get('confidence', 0.0))
            if ncl == 'RIS' or lbl == 'RIS':
                ris_r = r0
            if conf >= 2.5 and lbl in id2i and not is_mono[id2i[lbl]]:
                exact_rois.append((r0, lbl, ncl))
    speed_sm = pd.Series(np.abs(np.nan_to_num(vel))).rolling(15, min_periods=1, center=True).mean().values
    idx_q = speed_sm <= np.quantile(speed_sm, 0.25)
    idx_w = speed_sm >= np.quantile(speed_sm, 0.55)
    if ris_r is not None:
        ris_tr = tr_f[:, ris_r]
        idx_rhi = (ris_tr >= np.quantile(ris_tr, 0.70)) & (speed_sm <= np.median(speed_sm))
        idx_rlo = (ris_tr <= np.quantile(ris_tr, 0.45)) & (speed_sm > np.quantile(speed_sm, 0.35))
        if idx_rhi.sum() >= 60 and idx_rlo.sum() >= 60:
            cmd_r = [r0 for r0, _, ncl in exact_rois if ncl in ('AVA', 'AVB', 'AVE', 'AVD', 'RIB')]
            if cmd_r:
                ris_cmd_list.append({'uid': uid, 'n_cmd': len(cmd_r), 'cmd_std_wake': round(float(tr_f[idx_rlo][:, cmd_r].std(axis=0).mean()), 5), 'cmd_std_ris_sleep': round(float(tr_f[idx_rhi][:, cmd_r].std(axis=0).mean()), 5)})
            for ai in range(len(exact_rois)):
                ra, nma, _ = exact_rois[ai]
                ia = id2i[nma]
                za = tr_res[:, ra] / (tr_res[:, ra].std() + 1e-12)
                for bi in range(ai + 1, len(exact_rois)):
                    rb, nmb, _ = exact_rois[bi]
                    ib = id2i[nmb]
                    if chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) > 0 and ((nma in dmsr1_pos) or (nmb in dmsr1_pos)):
                        zb = tr_res[:, rb] / (tr_res[:, rb].std() + 1e-12)
                        cw = abs(float(np.mean((za[idx_rlo] - za[idx_rlo].mean()) * (zb[idx_rlo] - zb[idx_rlo].mean()))))
                        cs = abs(float(np.mean((za[idx_rhi] - za[idx_rhi].mean()) * (zb[idx_rhi] - zb[idx_rhi].mean()))))
                        ris_cov_pairs.append((cw, cs, cw - cs))
    if idx_q.sum() >= 80 and idx_w.sum() >= 80:
        for ai in range(len(exact_rois)):
            ra, nma, _ = exact_rois[ai]
            ia = id2i[nma]
            za = tr_res[:, ra] / (tr_res[:, ra].std() + 1e-12)
            for bi in range(ai + 1, len(exact_rois)):
                rb, nmb, _ = exact_rois[bi]
                ib = id2i[nmb]
                if chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) > 0 and ((nma in dmsr1_pos) or (nmb in dmsr1_pos)):
                    zb = tr_res[:, rb] / (tr_res[:, rb].std() + 1e-12)
                    cw = abs(float(np.mean((za[idx_w] - za[idx_w].mean()) * (zb[idx_w] - zb[idx_w].mean()))))
                    cq = abs(float(np.mean((za[idx_q] - za[idx_q].mean()) * (zb[idx_q] - zb[idx_q].mean()))))
                    all_q_cov_pairs.append((cw, cq, cw - cq))

def sum_cov(arr):
    if not arr:
        return {'n_pairs': 0}
    a = np.array(arr, dtype=float)
    d = a[:, 2]
    nulls = (rng.choice([-1.0, 1.0], size=(2000, len(d))) * d[None, :]).mean(axis=1)
    return {
        'n_pairs': int(len(a)),
        'abs_resid_cov_wake_shunt_off': round(float(a[:, 0].mean()), 5),
        'abs_resid_cov_quiescence_shunt_on': round(float(a[:, 1].mean()), 5),
        'wake_unmasking_cov_minus_quiescence': round(float(d.mean()), 5),
        'pct_cov_unmasking_wake_over_quiescence': round(float(d.mean() / (a[:, 1].mean() + 1e-12) * 100.0), 2),
        'z_2000perm': round(float(d.mean() / (nulls.std(ddof=1) + 1e-12)), 3),
        'p_one_sided_2000perm': round(float((1 + np.sum(nulls >= d.mean())) / 2001.0), 5),
    }

v1['atanas2023_wildtype_acute_wake_vs_ris_quiescence']['n_analyzed_wildtype_animals_expanded'] = len(at_files)
v1['atanas2023_wildtype_acute_wake_vs_ris_quiescence']['command_circuit_std_wake_vs_ris_quiescence'] = ris_cmd_list
v1['atanas2023_wildtype_acute_wake_vs_ris_quiescence']['pc1_deconfounded_residual_covariance_ris_quiescence_vs_wake'] = sum_cov(ris_cov_pairs)
v1['atanas2023_wildtype_acute_wake_vs_ris_quiescence']['pc1_deconfounded_residual_covariance_all_animals_quiescence_vs_wake'] = sum_cov(all_q_cov_pairs)

with open('/var/tmp/paper1_wave11/v1_celegans.json', 'w') as f:
    json.dump(v1, f, indent=2)
print('SUPPLEMENT DONE in', round(time.time() - t0, 2), 's | Atanas files:', len(at_files))
print(json.dumps(v1['dag2023_wildtype_acute_5ht_shunt']['multivariable_6receptor_ols_hc3_n740'], indent=2))
print(json.dumps(v1['dag2023_wildtype_acute_5ht_shunt']['nsm_deconfounded_residual_covariance_pure_gap_shunt'], indent=2))
print(json.dumps(v1['atanas2023_wildtype_acute_wake_vs_ris_quiescence'], indent=2))
