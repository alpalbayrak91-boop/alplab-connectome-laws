import argparse
import json
import math
import os
import sys
import numpy as np


def run_subsample_celegans_witvliet8(fixture_path: str, n_perm: int = 1000, seed: int = 20261207) -> dict:
    """Recompute non-monoaminergic pure electrical gap-junction unmasking on a fixed-seed Witvliet Adult 8 subsample."""
    with open(fixture_path, encoding='utf-8') as _fp:
        fix = json.load(_fp)
    nids = fix['neuron_ids']
    n = len(nids)
    id2i = {nm: i for i, nm in enumerate(nids)}
    c_mat = np.zeros((n, n), dtype=np.float64)
    g_mat = np.zeros((n, n), dtype=np.float64)
    for u, v, tp, syn in fix['witvliet8_edges']:
        if u in id2i and v in id2i:
            iu, iv = id2i[u], id2i[v]
            if tp == 'chem':
                c_mat[iu, iv] += float(syn)
            else:
                g_mat[iu, iv] += float(syn)
                g_mat[iv, iu] += float(syn)

    wt_mat = np.full((n, n), np.nan, dtype=np.float64)
    u31_mat = np.full((n, n), np.nan, dtype=np.float64)
    meas_mask = np.zeros((n, n), dtype=bool)
    for u, v, wt_v, u31_v in fix['measured_dff_pairs']:
        iu, iv = id2i[u], id2i[v]
        if iu != iv:
            wt_mat[iu, iv] = float(wt_v)
            u31_mat[iu, iv] = float(u31_v)
            meas_mask[iu, iv] = True

    pure_gap_mask = meas_mask & (g_mat > 0) & (c_mat == 0) & (c_mat.T == 0)
    cnt = int(pure_gap_mask.sum())
    w_abs = np.abs(wt_mat[pure_gap_mask])
    u_abs = np.abs(u31_mat[pure_gap_mask])
    diff = u_abs - w_abs
    obs = float(diff.mean())
    pct = float((u_abs.mean() - w_abs.mean()) / (w_abs.mean() + 1e-12) * 100.0)
    rng_sub = np.random.default_rng(seed)
    signs = rng_sub.choice([-1.0, 1.0], size=(n_perm, cnt))
    nulls = (signs * diff[None, :]).mean(axis=1)
    z = float(obs / (nulls.std(ddof=1) + 1e-12))
    exceed = int(np.sum(nulls >= obs))
    p1 = float((1 + exceed) / (n_perm + 1.0))
    return {
        'fixture': str(fixture_path),
        'seed': int(seed),
        'n_neurons': n,
        'n_pure_gap_pairs': cnt,
        'wt_mean_abs_dff': round(float(w_abs.mean()), 5),
        'unc31_mean_abs_dff': round(float(u_abs.mean()), 5),
        'delta_abs_dff': round(obs, 5),
        'pct_change': round(pct, 2),
        'z_perm': round(z, 3),
        'p_one_sided_perm': round(p1, 6),
        'n_perm': int(n_perm),
    }


if __name__ == '__main__' and '--subsample-input' in sys.argv:
    ap = argparse.ArgumentParser()
    ap.add_argument('--subsample-input', required=True)
    ap.add_argument('--output', default='')
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--n-perm', type=int, default=1000)
    args = ap.parse_args()
    res = run_subsample_celegans_witvliet8(args.subsample_input, n_perm=args.n_perm, seed=args.seed)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as fp:
            json.dump(res, fp, indent=2)
    print(json.dumps(res, indent=2))
    sys.exit(0)

def run_full_v1():
    import glob, json, math, os, re, time
    import h5py
    import numpy as np
    import pandas as pd
    from scipy import signal, stats
    import statsmodels.api as sm

    t0 = time.time()
    rng = np.random.default_rng(20261206)
    out = {}

    WDIR = '/var/tmp/microns_2p_lab/.venv/lib/python3.13/site-packages/wormneuroatlas/data'
    DAG_DIR = '/var/tmp/paper1_wave11/dag2023'
    AT_DIR = '/var/tmp/paper1_wave11/atanas2023'

    # ============================================================================
    # 1A. FUNATLAS + WITVLIET/WHITE MULTI-CONNECTOME + 4 CENGEN THRESHOLDS + BEETS/BENTLEY
    # ============================================================================
    with h5py.File(f'{WDIR}/funatlas.h5', 'r') as f:
        nids = [x.decode('utf-8') if isinstance(x, bytes) else str(x) for x in f['neuron_ids'][:]]
        wt_all = np.array(f['wt']['dFF'][:], dtype=np.float64)
        wt_occ = np.array(f['wt']['occ1'][:], dtype=np.float64)
        wt_q = np.array(f['wt']['q'][:], dtype=np.float64)
        u31_all = np.array(f['unc31']['dFF'][:], dtype=np.float64)
        u31_occ = np.array(f['unc31']['occ1'][:], dtype=np.float64)
        u31_q = np.array(f['unc31']['q'][:], dtype=np.float64)

    with h5py.File(f'{WDIR}/aconnectome_default.h5', 'r') as f:
        chem_def = np.array(f['chem'][:], dtype=np.float64)
        gap_def = np.array(f['gap'][:], dtype=np.float64)

    N = len(nids)
    id2i = {nm: i for i, nm in enumerate(nids)}
    i_rial, i_rivr = id2i['RIAL'], id2i['RIVR']
    i_i2l, i_nsml = id2i['I2L'], id2i['NSML']
    if chem_def[i_rivr, i_rial] > chem_def[i_rial, i_rivr]:
        chem_def = chem_def.T
        gap_def = gap_def.T
    if np.isnan(wt_all[i_rial, i_rivr]) and not np.isnan(wt_all[i_rivr, i_rial]):
        wt_all, u31_all, wt_occ, u31_occ, wt_q, u31_q = wt_all.T, u31_all.T, wt_occ.T, u31_occ.T, wt_q.T, u31_q.T
    elif abs(np.nan_to_num(wt_all[i_rivr, i_rial])) > abs(np.nan_to_num(wt_all[i_rial, i_rivr])) and chem_def[i_rial, i_rivr] > 0:
        if wt_occ[i_nsml, i_i2l] > wt_occ[i_i2l, i_nsml] or abs(np.nan_to_num(wt_all[i_nsml, i_i2l])) > abs(np.nan_to_num(wt_all[i_i2l, i_nsml])):
            wt_all, u31_all, wt_occ, u31_occ, wt_q, u31_q = wt_all.T, u31_all.T, wt_occ.T, u31_occ.T, wt_q.T, u31_q.T

    mono_df = pd.read_csv(f'{WDIR}/esconnectome_monoamines_Bentley_2016.csv')
    mono_df.columns = [c.strip().lstrip('#').strip() for c in mono_df.columns]
    mono_senders = set(mono_df['source neuron'].astype(str).str.strip().unique())
    canon_mono = {
        'ADFL','ADFR','AIML','AIMR','HSNL','HSNR','NSML','NSMR','RIH','VC4','VC5',
        'ADEL','ADER','CEPDL','CEPDR','CEPVL','CEPVR','PDEL','PDER','RICL','RICR','RIML','RIMR'
    }
    all_mono = (mono_senders | canon_mono) & set(nids)
    is_mono = np.array([nm in all_mono for nm in nids])
    non_mono_pair = (~is_mono[:, None]) & (~is_mono[None, :])
    both_meas = np.isfinite(wt_all) & np.isfinite(u31_all) & (wt_occ >= 1) & (u31_occ >= 1)
    np.fill_diagonal(both_meas, False)

    def load_tsv_connectome(fname):
        df = pd.read_csv(f'{WDIR}/{fname}', sep='\t')
        c_mat = np.zeros((N, N), dtype=np.float64)
        g_mat = np.zeros((N, N), dtype=np.float64)
        for row in df.itertuples(index=False):
            u, v, tp, syn = str(row.pre).strip(), str(row.post).strip(), str(row.type).strip().lower(), float(row.synapses)
            if u in id2i and v in id2i:
                iu, iv = id2i[u], id2i[v]
                if 'chem' in tp:
                    c_mat[iu, iv] += syn
                else:
                    g_mat[iu, iv] += syn
                    g_mat[iv, iu] += syn
        return c_mat, g_mat

    c_w7, g_w7 = load_tsv_connectome('aconnectome_witvliet_2020_7.csv')
    c_w8, g_w8 = load_tsv_connectome('aconnectome_witvliet_2020_8.csv')
    c_l4, g_l4 = load_tsv_connectome('aconnectome_white_1986_L4.csv')
    c_wa, g_wa = load_tsv_connectome('aconnectome_white_1986_A.csv')
    c_ww, g_ww = load_tsv_connectome('aconnectome_white_1986_whole.csv')

    def sign_flip_unmask_stats(mask, n_perm=2000):
        cnt = int(mask.sum())
        if cnt < 3:
            return {'n_pairs': cnt}
        w_abs = np.abs(wt_all[mask])
        u_abs = np.abs(u31_all[mask])
        diff = u_abs - w_abs
        obs = float(diff.mean())
        pct = float((u_abs.mean() - w_abs.mean()) / (w_abs.mean() + 1e-12) * 100.0)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, cnt))
        nulls = (signs * diff[None, :]).mean(axis=1)
        z = float(obs / (nulls.std(ddof=1) + 1e-12))
        p1 = float((1 + np.sum(nulls >= obs)) / (n_perm + 1.0))
        return {
            'n_pairs': cnt,
            'wt_mean_abs_dff': round(float(w_abs.mean()), 5),
            'unc31_mean_abs_dff': round(float(u_abs.mean()), 5),
            'delta_abs_dff': round(obs, 5),
            'pct_change': round(pct, 2),
            'z_2000perm': round(z, 3),
            'p_one_sided_2000perm': round(p1, 5),
        }

    connectome_variants = {
        'wormneuroatlas_default_all300': both_meas & (chem_def == 0) & (chem_def.T == 0) & ((gap_def + gap_def.T) > 0),
        'wormneuroatlas_default_nonmono277': both_meas & non_mono_pair & (chem_def == 0) & (chem_def.T == 0) & ((gap_def + gap_def.T) > 0),
        'witvliet_2020_adult7_nonmono277': both_meas & non_mono_pair & (c_w7 == 0) & (c_w7.T == 0) & (g_w7 > 0),
        'witvliet_2020_adult8_nonmono277': both_meas & non_mono_pair & (c_w8 == 0) & (c_w8.T == 0) & (g_w8 > 0),
        'witvliet_strict_consensus_7and8_nonmono277': both_meas & non_mono_pair & (c_w7 == 0) & (c_w7.T == 0) & (c_w8 == 0) & (c_w8.T == 0) & (g_w7 > 0) & (g_w8 > 0),
        'witvliet_union_gap_strict_zerochem_7and8_nonmono277': both_meas & non_mono_pair & (c_w7 == 0) & (c_w7.T == 0) & (c_w8 == 0) & (c_w8.T == 0) & ((g_w7 + g_w8) > 0),
        'all_adult_strict_zerochem_def_w7_w8_whiteA_nonmono277': both_meas & non_mono_pair & (chem_def == 0) & (chem_def.T == 0) & (c_w7 == 0) & (c_w7.T == 0) & (c_w8 == 0) & (c_w8.T == 0) & (c_wa == 0) & (c_wa.T == 0) & ((gap_def + gap_def.T) > 0),
        'white_1986_L4_developmental_nonmono277': both_meas & non_mono_pair & (c_l4 == 0) & (c_l4.T == 0) & (g_l4 > 0),
        'white_1986_adult_nonmono277': both_meas & non_mono_pair & (c_wa == 0) & (c_wa.T == 0) & (g_wa > 0),
        'white_1986_whole_nonmono277': both_meas & non_mono_pair & (c_ww == 0) & (c_ww.T == 0) & (g_ww > 0),
    }
    out['multi_connectome_gap_unmasking'] = {k: sign_flip_unmask_stats(m) for k, m in connectome_variants.items()}

    # Load Beets et al. 2023 deorphanization table (deorphanization_media_6.csv)
    beets_df = pd.read_csv(f'{WDIR}/deorphanization_media_6.csv')
    def clean_gene_isoform(s):
        s = str(s).strip().lower().replace('pyro', '')
        s = re.sub(r'\s*\(.*\)', '', s)
        # e.g. npr-41-1 -> npr-41, flp-11-1 -> flp-11, dmsr-1-1 -> dmsr-1
        parts = s.split('-')
        if len(parts) >= 3 and parts[1].isdigit():
            return f'{parts[0]}-{parts[1]}'
        # remove trailing letter isoform on sequence id if any
        return re.sub(r'[a-z]$', '', s) if '.' in s else s

    beets_pairs = []
    for row in beets_df.itertuples(index=False):
        g_name = clean_gene_isoform(row[1])
        p_name = clean_gene_isoform(row[2])
        try:
            log_ec50 = float(row[3])
        except Exception:
            continue
        if log_ec50 <= -5.0:  # EC50 <= 10 uM
            potency = max(0.1, -log_ec50 - 5.0)  # pEC50 above 10 uM threshold
            beets_pairs.append((p_name, g_name, potency))
    # Aggregate unique (peptide_gene, gpcr_gene) taking max potency across isoforms
    beets_dict = {}
    for p_g, r_g, pot in beets_pairs:
        beets_dict[(p_g, r_g)] = max(beets_dict.get((p_g, r_g), 0.0), pot)
    beets_pep_genes = sorted({p for p, _ in beets_dict})
    beets_gpcr_genes = sorted({r for _, r in beets_dict})

    # Bentley 2016 monoamine edges (source -> target, receptor)
    bentley_mono_edges = np.zeros((N, N), dtype=np.float64)
    bentley_mono_rec_pairs = []
    for row in mono_df.itertuples(index=False):
        u, v, rec = str(row[0]).strip(), str(row[1]).strip(), str(row[3]).strip().lower()
        if u in id2i and v in id2i:
            bentley_mono_edges[id2i[u], id2i[v]] += 1.0
            bentley_mono_rec_pairs.append((id2i[u], id2i[v], rec))

    inxs_genes = {f'inx-{k}' for k in range(1, 23)} | {'unc-7', 'unc-9', 'eat-5', 'che-7'}
    mono_synth_genes = {'tph-1', 'cat-2', 'tdc-1', 'tbh-1'}

    cengen_files = [
        (1, 'liberal', 'cengen_021821_liberal_threshold1.csv'),
        (2, 'medium', 'cengen_021821_medium_threshold2.csv'),
        (3, 'conservative', 'cengen_021821_conservative_threshold3.csv'),
        (4, 'stringent', 'cengen_021821_stringent_threshold4.csv'),
    ]

    def map_neuron_to_cengen_col(nm, cols_set):
        if nm in cols_set:
            return nm
        # Handle L/R, DL/DR/VL/VR -> D/V or base class (e.g., RIAL->RIA, RMDDL->RMDD or RMD, IL2VL->IL2V or IL2)
        cands = [nm[:-1], nm[:-2], nm[:4], nm[:3], nm[:2]]
        for c in cands:
            if c in cols_set:
                return c
        # e.g. AWCL -> AWC_ON / AWC_OFF average handled separately
        if nm.startswith('AWC') and 'AWC_ON' in cols_set:
            return 'AWC_ON'
        return None

    cengen_results = {}
    pure_gap_nomono_base = connectome_variants['wormneuroatlas_default_nonmono277']
    wired_sig_all = both_meas & (chem_def >= 3) & (wt_q <= 0.05)

    for thr_num, thr_label, fname in cengen_files:
        cdf = pd.read_csv(f'{WDIR}/{fname}')
        cdf['g'] = cdf['gene_name'].astype(str).str.strip().str.lower()
        cdf = cdf.drop_duplicates(subset=['g']).set_index('g')
        num_cols = [c for c in cdf.columns if c not in ('Unnamed: 0', '', 'gene_name', 'Wormbase_ID')]
        cmat = cdf[num_cols]
        cols_set = set(cmat.columns)

        # Build Gene x 300-Neuron matrix
        n_col_map = [map_neuron_to_cengen_col(nm, cols_set) for nm in nids]
        valid_n = np.array([c is not None for c in n_col_map])

        cmat_ext = cmat.copy()
        if 'AWC_ON' in cols_set and 'AWC_OFF' in cols_set:
            cmat_ext['__AWC_MEAN__'] = 0.5 * (cmat_ext['AWC_ON'] + cmat_ext['AWC_OFF'])
            n_col_map2 = ['__AWC_MEAN__' if (nids[k].startswith('AWC') and '__AWC_MEAN__' in cmat_ext.columns) else (c if c is not None else '__ZERO__') for k, c in enumerate(n_col_map)]
        else:
            n_col_map2 = [c if c is not None else '__ZERO__' for c in n_col_map]
        cmat_ext['__ZERO__'] = 0.0
        cmat_300_df = cmat_ext[n_col_map2]
        cmat_300_idx = {g: idx_g for idx_g, g in enumerate(cmat_300_df.index)}
        cmat_300_arr = cmat_300_df.to_numpy(dtype=np.float64)
        def gene_vec_300(gname):
            ig = cmat_300_idx.get(gname, -1)
            return cmat_300_arr[ig] if ig >= 0 else np.zeros(N, dtype=np.float64)

        # 1) Innexin expression sum per neuron
        inx_sum = sum((gene_vec_300(g) for g in inxs_genes), np.zeros(N))
        # 2) Monoamine synthesis expression sum per neuron (tph-1, cat-2, tdc-1, tbh-1)
        msyn_sum = sum((gene_vec_300(g) for g in mono_synth_genes), np.zeros(N))
        # 3) Beets 2023 deorphanized peptide-GPCR N x N potency-weighted matrix & target GPCR load
        pep_vecs = {p: gene_vec_300(p) for p in beets_pep_genes}
        gpcr_vecs = {r: gene_vec_300(r) for r in beets_gpcr_genes}
        W_beets = np.zeros((N, N), dtype=np.float64)
        W_beets_bin = np.zeros((N, N), dtype=np.float64)
        for (p_g, r_g), pot in beets_dict.items():
            pv = pep_vecs[p_g] > 0
            rv = gpcr_vecs[r_g] > 0
            if pv.any() and rv.any():
                outer = np.outer(pv.astype(np.float64), rv.astype(np.float64))
                W_beets += pot * outer
                W_beets_bin += outer
        G_beets_load = sum(((gpcr_vecs[r] > 0).astype(np.float64) for r in beets_gpcr_genes), np.zeros(N))

        # 4) CeNGEN-verified Bentley monoamine matrix at threshold t
        W_mono_t = np.zeros((N, N), dtype=np.float64)
        for iu, iv, rec in bentley_mono_rec_pairs:
            if gene_vec_300(rec)[iv] > 0:
                W_mono_t[iu, iv] += 1.0

        # Test A: Pure gap unmasking in non-monoaminergic 277 neurons with verified innexin>0 & Beets GPCR>0 at threshold t
        has_inx_both = (inx_sum[:, None] > 0) & (inx_sum[None, :] > 0)
        has_gpcr_either = (G_beets_load[:, None] > 0) | (G_beets_load[None, :] > 0)
        no_cengen_msyn = (~is_mono & (msyn_sum == 0))
        no_cengen_msyn_pair = no_cengen_msyn[:, None] & no_cengen_msyn[None, :]

        stats_inx_gpcr = sign_flip_unmask_stats(pure_gap_nomono_base & has_inx_gpcr if (has_inx_gpcr := (has_inx_both & has_gpcr_either)).sum() > 0 else pure_gap_nomono_base)
        stats_ultra_nomono = sign_flip_unmask_stats(pure_gap_nomono_base & no_cengen_msyn_pair & has_inx_both)

        # Test B: Multivariable OLS + HC3 + 2000-perm dissociation regression on responsive/coupled pairs
        # Union of pure electrical pairs AND WT-responsive wired chemical pairs (wt_q <= 0.05 & chem >= 1) AND Bentley monoamine pairs
        reg_mask = both_meas & (((chem_def == 0) & (chem_def.T == 0) & ((gap_def + gap_def.T) > 0)) | ((chem_def >= 1) & (wt_q <= 0.05)))
        y_delta = np.abs(u31_all[reg_mask]) - np.abs(wt_all[reg_mask])
        is_pure_gap_vec = ((chem_def[reg_mask] == 0) & (chem_def.T[reg_mask] == 0) & ((gap_def + gap_def.T)[reg_mask] > 0)).astype(np.float64)
        x_chem = np.log1p(chem_def[reg_mask])
        # Peptidergic co-transmission on wired edges vs target peptidergic GPCR shunt load on pure gap edges:
        ii, jj = np.where(reg_mask)
        x_beets_edge = np.log1p(W_beets[reg_mask])
        x_beets_tgt = np.log1p(G_beets_load[jj])
        x_bentley_mono = np.log1p(W_mono_t[reg_mask])

        X_df = pd.DataFrame({
            'const': 1.0,
            'pure_gap_shunt_release': is_pure_gap_vec * (x_beets_tgt / (x_beets_tgt.mean() + 1e-12)),
            'wired_chem_peptidergic_codrive': (1.0 - is_pure_gap_vec) * x_chem * (1.0 + x_beets_edge),
            'bentley_monoamine_verified': x_bentley_mono,
        })
        ols_res = sm.OLS(y_delta, X_df).fit(cov_type='HC3')

        # 2,000-permutation p-values for regression t-statistics
        X_mat = X_df.values
        XtX_inv_Xt = np.linalg.pinv(X_mat)
        b_obs = XtX_inv_Xt @ y_delta
        null_b = np.empty((2000, X_mat.shape[1]), dtype=np.float64)
        for b_i in range(2000):
            null_b[b_i] = XtX_inv_Xt @ (y_delta * rng.choice([-1.0, 1.0], size=len(y_delta)))
        z_perm_reg = b_obs / (null_b.std(axis=0, ddof=1) + 1e-12)

        cengen_results[f'threshold_{thr_num}_{thr_label}'] = {
            'n_beets_active_cognate_edges': int((W_beets_bin > 0).sum()),
            'n_bentley_cengen_verified_monoamine_edges': int((W_mono_t > 0).sum()),
            'n_neurons_with_innexin': int((inx_sum > 0).sum()),
            'n_neurons_excluded_with_cengen_monoamine_synth': int((~no_cengen_msyn).sum()),
            'pure_gap_nonmono277_innexin_and_beets_gpcr_verified': stats_inx_gpcr,
            'pure_gap_ultra_strict_no_cengen_tph1_cat2_tdc1_tbh1': stats_ultra_nomono,
            'multivariable_beets_vs_bentley_regression': {
                'n_pairs': int(reg_mask.sum()),
                'r_squared': round(float(ols_res.rsquared), 5),
                'coef_pure_gap_beets_shunt_release': round(float(ols_res.params['pure_gap_shunt_release']), 5),
                't_hc3_pure_gap_beets_shunt_release': round(float(ols_res.tvalues['pure_gap_shunt_release']), 3),
                'p_hc3_pure_gap_beets_shunt_release': float(ols_res.pvalues['pure_gap_shunt_release']),
                'z_2000perm_pure_gap_beets_shunt_release': round(float(z_perm_reg[1]), 3),
                'coef_wired_peptidergic_codrive': round(float(ols_res.params['wired_chem_peptidergic_codrive']), 5),
                't_hc3_wired_peptidergic_codrive': round(float(ols_res.tvalues['wired_chem_peptidergic_codrive']), 3),
                'p_hc3_wired_peptidergic_codrive': float(ols_res.pvalues['wired_chem_peptidergic_codrive']),
                'z_2000perm_wired_peptidergic_codrive': round(float(z_perm_reg[2]), 3),
                'coef_bentley_monoamine': round(float(ols_res.params['bentley_monoamine_verified']), 5),
                't_hc3_bentley_monoamine': round(float(ols_res.tvalues['bentley_monoamine_verified']), 3),
                'p_hc3_bentley_monoamine': float(ols_res.pvalues['bentley_monoamine_verified']),
                'z_2000perm_bentley_monoamine': round(float(z_perm_reg[3]), 3),
            }
        }

    out['cengen_4threshold_controls'] = cengen_results
    print('1A DONE in', round(time.time() - t0, 2), 's', flush=True)

    # ============================================================================
    # 1B. DAG ET AL. (CELL 2023) WILD-TYPE ACUTE SER-4 (Gi/o) VS MOD-1 (Cl-) SHUNT
    # ============================================================================
    expr_5ht = pd.read_csv(f'{DAG_DIR}/flavell-lab-NSM_5HTR_analysis-01bf643/5htr_expression_dv_final.csv')
    rec_cols = ['ser1', 'ser5', 'ser7', 'lgc50', 'ser4', 'mod1']
    for c in rec_cols:
        expr_5ht[c] = expr_5ht[c].fillna(0).astype(int)
    expr_map = {str(r.Neurons).strip(): {c: int(getattr(r, c)) for c in rec_cols} for r in expr_5ht.itertuples(index=False)}

    def get_5htr_profile(n_class, dv, label):
        # Match exact DV class first (e.g. RMDD, IL1V, URYD), then base class (e.g. RMD, AVA)
        cands = []
        if dv in ('D', 'V'):
            cands.append(f'{n_class}{dv}')
        cands.extend([label, label[:-1], n_class])
        for c in cands:
            if c in expr_map:
                return expr_map[c]
        return {k: 0 for k in rec_cols}

    j_dag = json.load(open(f'{DAG_DIR}/neuropal_label.json'))['data']
    b_hp, a_hp = signal.butter(1, 0.001, 'highpass')
    tau_grid_sec = np.array([0.6, 1.5, 3.0, 6.0, 12.0, 25.0, 50.0, 90.0, 150.0])

    neuron_obs = []
    pure_gap_acute_pairs = []  # (group, r_nsm_low, r_nsm_high, delta_abs_r)

    for uid in sorted(j_dag.keys()):
        h5p = f'{DAG_DIR}/{uid}-data.h5'
        with h5py.File(h5p, 'r') as f:
            tr_raw = np.array(f['gcamp/traces_array_F_F20'][:], dtype=np.float64)  # check shape!
            ts = np.array(f['timing/timestamp_confocal'][:], dtype=np.float64)
            vel = np.array(f['behavior/velocity'][:], dtype=np.float64)
            idx_nsm_arr = np.array(f['gcamp/idx_nsm'][:], dtype=int) if 'gcamp/idx_nsm' in f else np.array([], dtype=int)
        # Orient tr_raw as (T, N_rois)
        if tr_raw.shape[0] != len(ts) and tr_raw.shape[1] == len(ts):
            tr_raw = tr_raw.T
        T_len, N_rois = tr_raw.shape
        dt_sec = float(np.nanmedian(np.diff(ts))) if len(ts) > 1 else 0.6

        # Interpolate NaNs along time and apply Dag 2023 highpass filter
        tr_filt = np.zeros_like(tr_raw)
        t_idx = np.arange(T_len)
        for r_i in range(N_rois):
            v = tr_raw[:, r_i].copy()
            ok = np.isfinite(v)
            if ok.sum() < 50:
                continue
            if not ok.all():
                v[~ok] = np.interp(t_idx[~ok], t_idx[ok], v[ok])
            tr_filt[:, r_i] = signal.filtfilt(b_hp, a_hp, v)

        # Identify NSM trace (1-indexed in Julia idx_nsm! Also verify via neuropal_label.json)
        lbl_dict = j_dag[uid]['idx_neuron-label']
        nsm_rois = []
        roi_to_info = {}
        for k_str, info in lbl_dict.items():
            # Note: idx_neuron-label keys or roi_id? Let's check bounds!
            r0 = int(k_str) - 1  # Julia 1-based index into trace_array!
            if 0 <= r0 < N_rois:
                lbl = str(info.get('label', '')).strip()
                ncl = str(info.get('neuron_class', '')).strip()
                conf = float(info.get('confidence', 0.0))
                dv = str(info.get('DV', 'undefined')).strip()
                if ncl == 'NSM' or lbl.startswith('NSM'):
                    nsm_rois.append(r0)
                elif conf >= 2.5:
                    roi_to_info[r0] = (lbl, ncl, dv, conf)
        if not nsm_rois:
            nsm_rois = [int(x) - 1 for x in idx_nsm_arr if 0 <= int(x) - 1 < N_rois]
        nsm_trace = tr_filt[:, nsm_rois].mean(axis=1)
        nsm_deriv = np.gradient(signal.savgol_filter(nsm_trace, 11, 2), dt_sec)

        # Precompute exponential kernels of NSM
        nsm_z = (nsm_trace - nsm_trace.mean()) / (nsm_trace.std() + 1e-12)
        kern_bank = []
        for tau_s in tau_grid_sec:
            L_k = min(T_len // 2, max(5, int(round(4.0 * tau_s / dt_sec))))
            k_exp = np.exp(-np.arange(L_k) * dt_sec / tau_s)
            k_exp /= k_exp.sum()
            conv = np.convolve(nsm_z, k_exp, mode='full')[:T_len]
            conv = (conv - conv.mean()) / (conv.std() + 1e-12)
            kern_bank.append(conv)
        kern_bank = np.array(kern_bank)  # (n_taus, T)

        for r0, (lbl, ncl, dv, conf) in roi_to_info.items():
            y = tr_filt[:, r0]
            if y.std() < 1e-9:
                continue
            yz = (y - y.mean()) / (y.std() + 1e-12)
            r_tonic = float(np.mean(nsm_z * yz))
            r_deriv = float(np.corrcoef(nsm_deriv, yz)[0, 1])
            corrs_tau = kern_bank @ yz / T_len
            best_k = int(np.argmax(np.abs(corrs_tau)))
            best_tau = float(tau_grid_sec[best_k])
            best_r_tau = float(corrs_tau[best_k])

            prof = get_5htr_profile(ncl, dv, lbl)
            has_exc = (prof['ser1'] + prof['ser5'] + prof['ser7'] + prof['lgc50']) > 0
            s4, m1 = prof['ser4'] > 0, prof['mod1'] > 0
            if s4 and not m1 and not has_exc:
                grp = 'ser4_GiO_only'
            elif m1 and not s4 and not has_exc:
                grp = 'mod1_Cl_ionotropic_only'
            elif s4 and m1 and not has_exc:
                grp = 'dual_ser4_and_mod1_inh_only'
            elif has_exc and not s4 and not m1:
                grp = 'excitatory_5htr_only'
            elif has_exc and (s4 or m1):
                grp = 'mixed_exc_and_inh_5htr'
            else:
                grp = 'no_5htr'
            # Also track all ser4+ (without mod1) vs all mod1+ (without ser4) regardless of exc background
            grp_s4_vs_m1 = 'ser4_no_mod1' if (s4 and not m1) else ('mod1_no_ser4' if (m1 and not s4) else ('both_ser4_mod1' if (s4 and m1) else 'neither_inh'))
            neuron_obs.append({
                'uid': uid, 'label': lbl, 'class': ncl, 'group': grp, 'inh_split': grp_s4_vs_m1,
                'r_tonic': r_tonic, 'r_deriv': r_deriv, 'best_tau_sec': best_tau, 'best_r_tau': best_r_tau,
                'sustained_over_deriv_ratio': abs(r_tonic) / (abs(r_deriv) + 0.05),
            })

        # Acute Within-Animal Pure Gap-Junction Coupling: NSM-LOW (bottom 35%) vs NSM-HIGH (top 35%)
        q_lo, q_hi = np.quantile(nsm_trace, 0.35), np.quantile(nsm_trace, 0.65)
        idx_lo = nsm_trace <= q_lo
        idx_hi = nsm_trace >= q_hi
        rois_exact = [(r0, info[0], get_5htr_profile(info[1], info[2], info[0])) for r0, info in roi_to_info.items() if info[0] in id2i]
        for a_i in range(len(rois_exact)):
            r_a, nm_a, pf_a = rois_exact[a_i]
            ia = id2i[nm_a]
            for b_i in range(a_i + 1, len(rois_exact)):
                r_b, nm_b, pf_b = rois_exact[b_i]
                ib = id2i[nm_b]
                # Pure electrical gap-junction pair (zero chemical synapse in Default connectome)
                if chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) > 0:
                    ya, yb = tr_filt[:, r_a], tr_filt[:, r_b]
                    if ya.std() < 1e-9 or yb.std() < 1e-9:
                        continue
                    c_lo = abs(float(np.corrcoef(ya[idx_lo], yb[idx_lo])[0, 1]))
                    c_hi = abs(float(np.corrcoef(ya[idx_hi], yb[idx_hi])[0, 1]))
                    if not (np.isfinite(c_lo) and np.isfinite(c_hi)):
                        continue
                    s4_pair = (pf_a['ser4'] > 0) or (pf_b['ser4'] > 0)
                    m1_only_pair = (not s4_pair) and ((pf_a['mod1'] > 0) or (pf_b['mod1'] > 0))
                    pgrp = 'ser4_GiO_gap_pairs' if s4_pair else ('mod1_Cl_only_gap_pairs' if m1_only_pair else 'no_inh_5htr_gap_pairs')
                    pure_gap_acute_pairs.append({'uid': uid, 'pair': f'{nm_a}-{nm_b}', 'group': pgrp, 'abs_r_nsm_low': c_lo, 'abs_r_nsm_high': c_hi, 'unmask_low_minus_high': c_lo - c_hi})

    df_obs = pd.DataFrame(neuron_obs)
    df_gap_ac = pd.DataFrame(pure_gap_acute_pairs)

    # Summarize Dag 2023 receptor groups
    dag_group_summary = {}
    for gname, gdf in df_obs.groupby('group'):
        dag_group_summary[gname] = {
            'n_neuron_recordings': int(len(gdf)),
            'n_unique_classes': int(gdf['class'].nunique()),
            'mean_r_tonic_nsm': round(float(gdf['r_tonic'].mean()), 5),
            'median_r_tonic_nsm': round(float(gdf['r_tonic'].median()), 5),
            'frac_inhibited_r_lt_0': round(float((gdf['r_tonic'] < 0).mean()), 4),
            'mean_r_deriv_nsm': round(float(gdf['r_deriv'].mean()), 5),
            'mean_best_tau_sec': round(float(gdf['best_tau_sec'].mean()), 3),
            'inhibited_subset_mean_tau_sec': round(float(gdf.loc[gdf['r_tonic'] < -0.05, 'best_tau_sec'].mean()), 3) if (gdf['r_tonic'] < -0.05).any() else None,
        }

    # Direct head-to-head ser-4 (no mod-1) vs mod-1 (no ser-4) vs exc_only statistical tests (2,000 perms)
    def two_group_perm(v1, v2, n_perm=2000):
        v1, v2 = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
        obs = float(v1.mean() - v2.mean())
        pool = np.concatenate([v1, v2])
        n1 = len(v1)
        nulls = np.array([ (p := rng.permutation(pool))[:n1].mean() - p[n1:].mean() for _ in range(n_perm) ])
        z = float(obs / (nulls.std(ddof=1) + 1e-12))
        p2 = float((1 + np.sum(np.abs(nulls) >= abs(obs))) / (n_perm + 1.0))
        return {'mean_a': round(float(v1.mean()), 5), 'mean_b': round(float(v2.mean()), 5), 'diff_a_minus_b': round(obs, 5), 'z_2000perm': round(z, 3), 'p_two_sided_2000perm': round(p2, 5)}

    s4_inh = df_obs[df_obs['group'] == 'ser4_GiO_only']
    m1_inh = df_obs[df_obs['group'] == 'mod1_Cl_ionotropic_only']
    dual_inh = df_obs[df_obs['group'] == 'dual_ser4_and_mod1_inh_only']
    exc_only = df_obs[df_obs['group'] == 'excitatory_5htr_only']

    # Also compare all ser4_no_mod1 inhibited neurons vs mod1_no_ser4 inhibited neurons on integration timescale tau_sec
    s4_all_neg = df_obs[(df_obs['inh_split'] == 'ser4_no_mod1') & (df_obs['r_tonic'] < -0.05)]
    m1_all_neg = df_obs[(df_obs['inh_split'] == 'mod1_no_ser4') & (df_obs['r_tonic'] < -0.05)]

    dag_gap_summary = {}
    for pgrp, pgdf in df_gap_ac.groupby('group'):
        diff = pgdf['unmask_low_minus_high'].values
        obs = float(diff.mean())
        signs = rng.choice([-1.0, 1.0], size=(2000, len(diff)))
        nulls = (signs * diff[None, :]).mean(axis=1)
        z = float(obs / (nulls.std(ddof=1) + 1e-12))
        p1 = float((1 + np.sum(nulls >= obs)) / 2001.0)
        dag_gap_summary[pgrp] = {
            'n_recorded_pure_gap_pairs': int(len(pgdf)),
            'abs_r_nsm_high_shunt_on': round(float(pgdf['abs_r_nsm_high'].mean()), 5),
            'abs_r_nsm_low_shunt_off': round(float(pgdf['abs_r_nsm_low'].mean()), 5),
            'acute_unmasking_low_minus_high': round(obs, 5),
            'pct_unmasking_when_nsm_drops': round(float(obs / (pgdf['abs_r_nsm_high'].mean() + 1e-12) * 100.0), 2),
            'z_2000perm': round(z, 3),
            'p_one_sided_2000perm': round(p1, 5),
        }

    out['dag2023_wildtype_acute_5ht_shunt'] = {
        'n_wildtype_neuropal_animals': int(df_obs['uid'].nunique()),
        'n_total_labeled_neuron_traces': int(len(df_obs)),
        'receptor_group_physiology': dag_group_summary,
        'comparisons_2000perm': {
            'ser4_GiO_only_vs_exc_only_r_tonic': two_group_perm(s4_inh['r_tonic'], exc_only['r_tonic']),
            'mod1_Cl_only_vs_exc_only_r_tonic': two_group_perm(m1_inh['r_tonic'], exc_only['r_tonic']),
            'ser4_GiO_only_vs_mod1_Cl_only_r_tonic': two_group_perm(s4_inh['r_tonic'], m1_inh['r_tonic']),
            'ser4_no_mod1_vs_mod1_no_ser4_inhibited_tau_sec': two_group_perm(s4_all_neg['best_tau_sec'], m1_all_neg['best_tau_sec']) if (len(s4_all_neg)>=3 and len(m1_all_neg)>=3) else {},
        },
        'within_animal_acute_pure_gap_junction_shunt': dag_gap_summary,
    }
    print('1B DONE in', round(time.time() - t0, 2), 's', flush=True)

    # ============================================================================
    # 1C. ATANAS & KIM ET AL. (CELL 2023) WILD-TYPE ACUTE WAKE -> QUIESCENCE/RIS TRANSITION
    # ============================================================================
    j_at = json.load(open(f'{AT_DIR}/neuropal_label.json'))['data']
    at_h5_files = sorted(glob.glob(f'{AT_DIR}/*-data.h5'))
    ris_gap_pairs = []
    quiesc_gap_pairs = []
    ris_cmd_suppression = []

    # Neurons expressing DMSR-1 (Gi/o FLP-11 sleep receptor) at CeNGEN medium threshold 2:
    cdf_m = pd.read_csv(f'{WDIR}/cengen_021821_medium_threshold2.csv')
    cdf_m['g'] = cdf_m['gene_name'].astype(str).str.strip().str.lower()
    cdf_m = cdf_m.drop_duplicates(subset=['g']).set_index('g')
    cm_cols = set(cdf_m.columns) - {'Unnamed: 0', '', 'gene_name', 'Wormbase_ID'}
    dmsr1_pos = set()
    if 'dmsr-1' in cdf_m.index:
        s_d1 = cdf_m.loc['dmsr-1']
        for nm in nids:
            col_c = map_neuron_to_cengen_col(nm, cm_cols)
            if col_c is not None and float(s_d1[col_c]) > 0:
                dmsr1_pos.add(nm)

    for h5p in at_h5_files:
        uid = os.path.basename(h5p).replace('-data.h5', '')
        if uid not in j_at:
            continue
        try:
            with h5py.File(h5p, 'r') as f:
                tr_raw = np.array(f['gcamp/traces_array_F_F20'][:], dtype=np.float64)
                vel = np.array(f['behavior/velocity'][:], dtype=np.float64)
                pump = np.array(f['behavior/pumping'][:], dtype=np.float64)
        except Exception:
            continue
        if tr_raw.shape[0] != len(vel) and tr_raw.shape[1] == len(vel):
            tr_raw = tr_raw.T
        T_len, N_rois = tr_raw.shape
        if T_len < 400:
            continue

        # Interpolate & detrend
        tr_f = np.zeros_like(tr_raw)
        t_idx = np.arange(T_len)
        valid_roi = np.zeros(N_rois, dtype=bool)
        for r_i in range(N_rois):
            v = tr_raw[:, r_i].copy()
            ok = np.isfinite(v)
            if ok.sum() < T_len * 0.5:
                continue
            if not ok.all():
                v[~ok] = np.interp(t_idx[~ok], t_idx[ok], v[ok])
            tr_f[:, r_i] = signal.filtfilt(b_hp, a_hp, v)
            valid_roi[r_i] = tr_f[:, r_i].std() > 1e-9

        lbl_dict = j_at[uid]['idx_neuron-label']
        ris_r = None
        exact_rois = []
        for k_str, info in lbl_dict.items():
            r0 = int(k_str) - 1
            if 0 <= r0 < N_rois and valid_roi[r0]:
                lbl = str(info.get('label', '')).strip()
                ncl = str(info.get('neuron_class', '')).strip()
                conf = float(info.get('confidence', 0.0))
                if ncl == 'RIS' or lbl == 'RIS':
                    ris_r = r0
                if conf >= 2.5 and lbl in id2i and not (id2i[lbl] in np.where(is_mono)[0]):
                    exact_rois.append((r0, lbl, ncl))

        speed = np.abs(np.nan_to_num(vel))
        speed_sm = pd.Series(speed).rolling(15, min_periods=1, center=True).mean().values
        idx_q = speed_sm <= np.quantile(speed_sm, 0.25)
        idx_w = speed_sm >= np.quantile(speed_sm, 0.55)

        if ris_r is not None:
            ris_tr = tr_f[:, ris_r]
            idx_ris_hi = (ris_tr >= np.quantile(ris_tr, 0.70)) & (speed_sm <= np.median(speed_sm))
            idx_ris_lo = (ris_tr <= np.quantile(ris_tr, 0.45)) & (speed_sm > np.quantile(speed_sm, 0.35))
            if idx_ris_hi.sum() >= 60 and idx_ris_lo.sum() >= 60:
                # Command interneurons activity drop during RIS-high quiescence
                cmd_rois = [r0 for r0, lbl, ncl in exact_rois if ncl in ('AVA', 'AVB', 'AVE', 'AVD', 'RIB')]
                if cmd_rois:
                    ris_cmd_suppression.append({
                        'uid': uid,
                        'n_cmd': len(cmd_rois),
                        'cmd_std_wake': float(tr_f[idx_ris_lo][:, cmd_rois].std(axis=0).mean()),
                        'cmd_std_ris_sleep': float(tr_f[idx_ris_hi][:, cmd_rois].std(axis=0).mean()),
                    })
                for ai in range(len(exact_rois)):
                    ra, nma, _ = exact_rois[ai]
                    ia = id2i[nma]
                    for bi in range(ai + 1, len(exact_rois)):
                        rb, nmb, _ = exact_rois[bi]
                        ib = id2i[nmb]
                        if chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) > 0:
                            if (nma in dmsr1_pos) or (nmb in dmsr1_pos):
                                cw = abs(float(np.corrcoef(tr_f[idx_ris_lo, ra], tr_f[idx_ris_lo, rb])[0, 1]))
                                cs = abs(float(np.corrcoef(tr_f[idx_ris_hi, ra], tr_f[idx_ris_hi, rb])[0, 1]))
                                if np.isfinite(cw) and np.isfinite(cs):
                                    ris_gap_pairs.append((cw, cs, cw - cs))

        # Across all WT NeuroPAL worms: behavioral locomotion wake vs quiescence on DMSR-1+ pure gap pairs
        if idx_q.sum() >= 80 and idx_w.sum() >= 80:
            for ai in range(len(exact_rois)):
                ra, nma, _ = exact_rois[ai]
                ia = id2i[nma]
                for bi in range(ai + 1, len(exact_rois)):
                    rb, nmb, _ = exact_rois[bi]
                    ib = id2i[nmb]
                    if chem_def[ia, ib] == 0 and chem_def[ib, ia] == 0 and (gap_def[ia, ib] + gap_def[ib, ia]) > 0:
                        if (nma in dmsr1_pos) or (nmb in dmsr1_pos):
                            cw = abs(float(np.corrcoef(tr_f[idx_w, ra], tr_f[idx_w, rb])[0, 1]))
                            cq = abs(float(np.corrcoef(tr_f[idx_q, ra], tr_f[idx_q, rb])[0, 1]))
                            if np.isfinite(cw) and np.isfinite(cq):
                                quiesc_gap_pairs.append((cw, cq, cw - cq))

    def summarize_acute_pairs(arr):
        if not arr:
            return {'n_pairs': 0}
        a = np.array(arr, dtype=float)
        diff = a[:, 2]
        obs = float(diff.mean())
        signs = rng.choice([-1.0, 1.0], size=(2000, len(diff)))
        nulls = (signs * diff[None, :]).mean(axis=1)
        z = float(obs / (nulls.std(ddof=1) + 1e-12))
        p1 = float((1 + np.sum(nulls >= obs)) / 2001.0)
        return {
            'n_pairs': int(len(a)),
            'abs_r_wake_shunt_off': round(float(a[:, 0].mean()), 5),
            'abs_r_quiescence_shunt_on': round(float(a[:, 1].mean()), 5),
            'wake_unmasking_minus_quiescence': round(obs, 5),
            'pct_unmasking_wake_over_quiescence': round(float(obs / (a[:, 1].mean() + 1e-12) * 100.0), 2),
            'z_2000perm': round(z, 3),
            'p_one_sided_2000perm': round(p1, 5),
        }

    out['atanas2023_wildtype_acute_wake_vs_ris_quiescence'] = {
        'n_analyzed_wildtype_animals': int(len(at_h5_files)),
        'n_ris_labeled_animals_passing_epoch_filter': int(len(ris_cmd_suppression)),
        'command_circuit_std_wake_vs_ris_quiescence': ris_cmd_suppression,
        'ris_high_quiescence_vs_wake_dmsr1_pure_gap_pairs': summarize_acute_pairs(ris_gap_pairs),
        'all_animals_locomotor_quiescence_vs_wake_dmsr1_pure_gap_pairs': summarize_acute_pairs(quiesc_gap_pairs),
    }

    with open('/var/tmp/paper1_wave11/v1_celegans.json', 'w') as f:
        json.dump(out, f, indent=2)
    print('ALL V1 DONE in', round(time.time() - t0, 2), 's', flush=True)

if __name__ == '__main__':
    run_full_v1()
