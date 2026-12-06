import os, time, pickle
import numpy as np, pandas as pd

DATA_DIR = '/var/tmp/microns_2p_lab/data'

def l2_norm_cols(X):
    Xm = X - np.mean(X, axis=0, keepdims=True)
    nrm = np.sqrt(np.sum(Xm * Xm, axis=0, keepdims=True))
    return (Xm / np.maximum(nrm, 1e-12)).astype(np.float32)

def main():
    t0 = time.time()
    with open(os.path.join(DATA_DIR, 'live_2p_oracle_traces.pkl'), 'rb') as f:
        tr = pickle.load(f)
    scans = tr['scans']
    stim_info = tr['stim_info']

    # Pre-find scene-cut frames in each video (frames 20..280, top 5% diff, >=15 frames apart)
    cut_frames = {}
    for v, sdict in stim_info.items():
        fd = sdict['frame_diff']
        cand = np.argsort(fd[20:280])[::-1] + 20
        picked = []
        for c in cand:
            if fd[c] < np.percentile(fd[20:280], 92):
                break
            if all(abs(int(c) - p) >= 15 for p in picked):
                picked.append(int(c))
        cut_frames[v] = sorted(picked)
    print('Detected scene-cut frames per video:', cut_frames, flush=True)

    unit_rows = []
    scan_norm_vecs = {}

    for (sess_id, scan_id), sdata in sorted(scans.items()):
        uids = sdata['unit_ids']
        U = len(uids)
        vids = sorted(sdata['videos'].keys())

        mu_all = [] # 6 arrays of (300, U)
        mu_post = [] # 6 arrays of (290, U) post-burnin
        res_30hz = []
        res_267ms = []
        res_1s = []
        mod_267ms = []
        schoppe_v = []
        fano_v = []

        for v in vids:
            Y = sdata['videos'][v].astype(np.float64) # (R, 300, U)
            M = sdata['modulations'][v].astype(np.float64) # (R, 300, 2)
            R = Y.shape[0]
            mu = Y.mean(axis=0) # (300, U)
            mu_all.append(mu)

            Yp = Y[:, 10:, :] # (R, 290, U)
            Mp = M[:, 10:, :] # (R, 290, 2)
            mup = Yp.mean(axis=0) # (290, U)
            mu_post.append(mup)

            # Schoppe cc_max and trial Fano
            var_m = np.var(mup, axis=0, ddof=1)
            m_var = np.mean(np.var(Yp, axis=1, ddof=1), axis=0)
            sp = (R * var_m - m_var) / np.maximum((R - 1) * var_m, 1e-12)
            schoppe_v.append(np.sqrt(np.clip(sp, 0.0, 1.0)))
            fano_v.append(m_var / np.maximum(np.mean(np.maximum(mup, 0.0), axis=0), 1e-6))

            # Single-trial residuals scaled by sqrt(R/(R-1))
            scale = np.sqrt(R / max(R - 1.0, 1.0))
            D30 = (Yp - mup[None, :, :]) * scale # (R, 290, U)
            res_30hz.append(D30.reshape(-1, U))

            # 267ms bins (36 bins of 8 frames = 288 frames)
            Y267 = Yp[:, :288, :].reshape(R, 36, 8, U).mean(axis=2)
            M267 = Mp[:, :288, :].reshape(R, 36, 8, 2).mean(axis=2)
            D267 = (Y267 - Y267.mean(axis=0, keepdims=True)) * scale
            res_267ms.append(D267.reshape(-1, U))
            mod_267ms.append((M267 - M267.mean(axis=0, keepdims=True)).reshape(-1, 2))

            # ~1s bins (10 bins of 29 frames = 290 frames)
            Y1s = Yp.reshape(R, 10, 29, U).mean(axis=2)
            D1s = (Y1s - Y1s.mean(axis=0, keepdims=True)) * scale
            res_1s.append(D1s.reshape(-1, U))

        # Single-unit temporal sharpness & onset transience metrics
        # 1. Clip onset transience: frames 3..18 (0.1..0.6s) vs sustained 30..300 (1.0..10.0s)
        r_on_clip = np.mean([np.maximum(m[3:18, :], 0.0).mean(axis=0) for m in mu_all], axis=0)
        r_on_fast = np.mean([np.maximum(m[1:12, :], 0.0).mean(axis=0) for m in mu_all], axis=0)
        r_sus_clip = np.mean([np.maximum(m[30:, :], 0.0).mean(axis=0) for m in mu_all], axis=0)
        onset_tsi_clip = (r_on_clip - r_sus_clip) / (r_on_clip + r_sus_clip + 1e-6)
        onset_tsi_fast = (r_on_fast - r_sus_clip) / (r_on_fast + r_sus_clip + 1e-6)

        # 2. Scene-cut onset transience
        cut_evoked, cut_pre = [], []
        for iv, v in enumerate(vids):
            m = np.maximum(mu_all[iv], 0.0)
            for cf in cut_frames[v]:
                cut_evoked.append(m[cf+2:cf+10, :].mean(axis=0))
                cut_pre.append(m[cf-10:cf, :].mean(axis=0))
        r_cut_ev = np.mean(cut_evoked, axis=0)
        r_cut_pr = np.mean(cut_pre, axis=0)
        onset_tsi_scenecut = (r_cut_ev - r_cut_pr) / (r_cut_ev + r_cut_pr + 1e-6)

        # 3. High-frequency derivative sharpness & Vinje-Gallant lifetime sparseness
        mu_cat = np.concatenate(mu_post, axis=0) # (1740, U)
        mu_pos_cat = np.maximum(mu_cat, 0.0)
        # Within-video diffs so video boundaries don't create artificial jumps
        diffs_cat = np.concatenate([np.diff(m, axis=0) for m in mu_post], axis=0)
        temp_sharpness_hf = np.std(diffs_cat, axis=0) / np.maximum(np.std(mu_cat, axis=0), 1e-8)

        T_tot = mu_pos_cat.shape[0]
        m1 = np.mean(mu_pos_cat, axis=0)
        m2 = np.mean(mu_pos_cat * mu_pos_cat, axis=0)
        lifetime_sparseness = (1.0 - (m1 * m1) / np.maximum(m2, 1e-12)) / (1.0 - 1.0 / T_tot)

        # 4. Autocorrelation half-width ACF tau_50 (in ms, lags 0..30 frames = 0..1000 ms)
        max_lag = 30
        acov = np.zeros((max_lag + 1, U), dtype=np.float64)
        for m in mu_post:
            mc = m - np.mean(m, axis=0, keepdims=True)
            acov[0] += np.mean(mc * mc, axis=0)
            for lag in range(1, max_lag + 1):
                acov[lag] += np.mean(mc[:-lag] * mc[lag:], axis=0)
        acf = acov / np.maximum(acov[0:1, :], 1e-12)
        acf_tau50_ms = np.full(U, max_lag * (1000.0 / 30.0), dtype=np.float64)
        for u in range(U):
            below = np.where(acf[1:, u] <= 0.5)[0]
            if len(below) > 0:
                k = int(below[0]) + 1 # first lag <= 0.5
                a_prev = acf[k - 1, u]
                a_cur = acf[k, u]
                frac = (a_prev - 0.5) / max(a_prev - a_cur, 1e-8)
                acf_tau50_ms[u] = ((k - 1) + np.clip(frac, 0.0, 1.0)) * (1000.0 / 30.0)

        schoppe_mean = np.mean(schoppe_v, axis=0)
        fano_mean = np.mean(fano_v, axis=0)
        mean_rate_30hz = m1

        for i in range(U):
            unit_rows.append({
                'session': sess_id,
                'scan_idx': scan_id,
                'unit_id': int(uids[i]),
                'oracle_emp_30hz': float(sdata['oracle_emp'][i]),
                'schoppe_cc_max_30hz': float(schoppe_mean[i]),
                'trial_fano_30hz': float(fano_mean[i]),
                'mean_rate_30hz': float(mean_rate_30hz[i]),
                'onset_tsi_clip': float(onset_tsi_clip[i]),
                'onset_tsi_fast': float(onset_tsi_fast[i]),
                'onset_tsi_scenecut': float(onset_tsi_scenecut[i]),
                'temp_sharpness_hf': float(temp_sharpness_hf[i]),
                'lifetime_sparseness': float(lifetime_sparseness[i]),
                'acf_tau50_ms': float(acf_tau50_ms[i]),
            })

        # Standardized vectors for instant BLAS pairwise signal & noise correlations!
        R30 = np.concatenate(res_30hz, axis=0)
        R267 = np.concatenate(res_267ms, axis=0)
        R1s = np.concatenate(res_1s, axis=0)
        Mcat = np.concatenate(mod_267ms, axis=0) # (N_bins, 2)
        Xmod = np.column_stack([np.ones(len(Mcat)), Mcat[:, 0], Mcat[:, 1], Mcat[:, 0]**2, Mcat[:, 1]**2])
        Qmod, _ = np.linalg.qr(Xmod)
        R267_mod_res = R267 - Qmod @ (Qmod.T @ R267)

        scan_norm_vecs[(sess_id, scan_id)] = {
            'unit_ids': uids,
            'Z_sig_30hz': l2_norm_cols(mu_cat),
            'Z_noise_30hz': l2_norm_cols(R30),
            'Z_noise_267ms': l2_norm_cols(R267),
            'Z_noise_1s': l2_norm_cols(R1s),
            'Z_noise_267ms_mod_resid': l2_norm_cols(R267_mod_res),
        }
        print(f'Processed 2p scan ({sess_id},{scan_id}): U={U}, med_TSI={np.median(onset_tsi_clip):.3f}, med_ACF50={np.median(acf_tau50_ms):.1f}ms ({time.time()-t0:.1f}s)', flush=True)

    df_u = pd.DataFrame(unit_rows)
    df_u.to_parquet(os.path.join(DATA_DIR, 'live_2p_unit_metrics.parquet'), index=False)
    with open(os.path.join(DATA_DIR, 'scan_norm_vecs.pkl'), 'wb') as f:
        pickle.dump(scan_norm_vecs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'STEP 3A COMPLETE: {len(df_u)} unit records saved in {time.time()-t0:.1f}s!', flush=True)

if __name__ == '__main__':
    main()
