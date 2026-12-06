import ctypes, json, math, time
from concurrent.futures import ThreadPoolExecutor
import h5py, remfile
import numpy as np
import pandas as pd
from scipy import signal, stats

t0 = time.time()
rng = np.random.default_rng(20261206)
LAB = '/var/tmp/neuropixels_lab'
S3_BASE = 'https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-coding-neuropixels/ecephys-cache'
_lib = ctypes.CDLL(f'{LAB}/libccg_omp.so')
_lib.compute_ccg_120.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
_lib.stark_abeles_1000_exact_omp.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]

sess_df = pd.read_csv(f'{LAB}/sessions.csv')
units_df = pd.read_csv(f'{LAB}/units.csv', usecols=['id','ecephys_channel_id','quality','firing_rate','duration','presence_ratio'])
chan_df = pd.read_csv(f'{LAB}/channels.csv', usecols=['id','ecephys_probe_id','ecephys_structure_acronym'])
probe_df = pd.read_csv(f'{LAB}/probes.csv', usecols=['id','ecephys_session_id','has_lfp_data'])
m = units_df[units_df['quality']=='good'].merge(chan_df, left_on='ecephys_channel_id', right_on='id', suffixes=('','_ch')).merge(probe_df, left_on='ecephys_probe_id', right_on='id', suffixes=('','_pr'))

# 8 awake mouse V1 (VISp) sessions: 4 Pvalb-IRES-Cre;Ai32 + 4 Sst-IRES-Cre;Ai32!
sessions_8 = [
    (797828357, 805579741, 'Pvalb', 'brain_observatory_1.1'),
    (760345702, 810753199, 'Pvalb', 'brain_observatory_1.1'),
    (840012044, 868297129, 'Pvalb', 'functional_connectivity'),
    (721123822, 760213145, 'Pvalb', 'brain_observatory_1.1'),
    (794812542, 810758781, 'Sst',   'functional_connectivity'),
    (839068429, 868929138, 'Sst',   'functional_connectivity'),
    (762602078, 768909182, 'Sst',   'brain_observatory_1.1'),
    (760693773, 769322827, 'Sst',   'brain_observatory_1.1'),
]

def compute_ppc(phases):
    n = len(phases)
    if n < 35: return np.nan
    z = np.sum(np.exp(1j * phases))
    return float((np.abs(z)**2 - n) / (n * (n - 1.0)))

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    if len(p) == 0: return p
    order = np.argsort(p)
    ranked = np.empty(len(p), dtype=np.float64)
    qm = 1.0
    for rr in range(len(p)-1, -1, -1):
        idx = order[rr]
        qm = min(qm, p[idx] * len(p) / (rr + 1))
        ranked[idx] = qm
    return ranked

def process_one_session(args):
    sid, pid, cre, stype = args
    ts0 = time.time()
    v1_u = m[(m['ecephys_session_id']==sid) & (m['ecephys_probe_id']==pid) & (m['ecephys_structure_acronym']=='VISp') & (m['presence_ratio']>=0.85)]
    if len(v1_u) < 15:
        # Pick probe with max VISp units in that session
        v1_all = m[(m['ecephys_session_id']==sid) & (m['ecephys_structure_acronym']=='VISp') & (m['presence_ratio']>=0.85)]
        pid = int(v1_all['ecephys_probe_id'].value_counts().index[0])
        v1_u = v1_all[v1_all['ecephys_probe_id']==pid]
    v1_set = set(v1_u['id'].astype(int).values)
    uid_dur = v1_u.set_index('id')['duration'].to_dict()

    rf = remfile.File(f'{S3_BASE}/session_{sid}/session_{sid}.nwb')
    f = h5py.File(rf, 'r')
    all_uids = f['units']['id'][:].astype(int)
    st_idx = f['units']['spike_times_index'][:].astype(np.int64)
    match_pos = sorted([i for i, u in enumerate(all_uids) if int(u) in v1_set])
    p_min, p_max = match_pos[0], match_pos[-1]
    base_off = 0 if p_min == 0 else int(st_idx[p_min - 1])
    probe_spk = f['units']['spike_times'][base_off:int(st_idx[p_max])]
    spk_map = {}
    for pos in match_pos:
        u = int(all_uids[pos])
        s0 = (0 if pos == 0 else int(st_idx[pos - 1])) - base_off
        s1 = int(st_idx[pos]) - base_off
        spk_map[u] = probe_spk[s0:s1]
    del probe_spk

    # Optotagging: 10 ms pulses for Pvalb ([0.8ms, 9.5ms]); 10 ms ([1ms, 20ms]) + 1.0 s ([5ms, 255ms]) for Sst (Siegle et al. Nature 2021)
    op = f['processing']['optotagging']['optogenetic_stimulation']
    op_start, op_dur, op_lvl = op['start_time'][:], op['duration'][:], op['level'][:]
    opto_t0 = float(np.min(op_start)) - 5.0
    hi_lvl = np.percentile(op_lvl, 55)
    p_short = op_start[(op_dur <= 0.020) & (op_lvl >= hi_lvl)]
    p_long = op_start[(op_dur >= 0.50) & (op_lvl >= hi_lvl)]

    opto_uids = set()
    for u, spk in spk_map.items():
        so = spk[spk >= opto_t0]
        ok = False
        if cre == 'Pvalb' and len(p_short) >= 10:
            ev = np.array([np.sum((so >= tp + 0.0008) & (so <= tp + 0.0095)) for tp in p_short], dtype=np.float64)
            bs = np.array([np.sum((so >= tp - 0.0097) & (so <= tp - 0.0010)) for tp in p_short], dtype=np.float64)
            if (ev.mean()/0.0087 >= bs.mean()/0.0087 * 2.0 + 8.0) and np.sum((ev-bs)!=0)>=5:
                if stats.wilcoxon(ev - bs, alternative='greater')[1] < 0.002: ok = True
        elif cre == 'Sst':
            if len(p_short) >= 10:
                ev = np.array([np.sum((so >= tp + 0.001) & (so <= tp + 0.020)) for tp in p_short], dtype=np.float64)
                bs = np.array([np.sum((so >= tp - 0.020) & (so <= tp - 0.001)) for tp in p_short], dtype=np.float64)
                if (ev.mean()/0.019 >= bs.mean()/0.019 * 2.0 + 6.0) and np.sum((ev-bs)!=0)>=5:
                    if stats.wilcoxon(ev - bs, alternative='greater')[1] < 0.002: ok = True
            if (not ok) and len(p_long) >= 10:
                ev = np.array([np.sum((so >= tp + 0.005) & (so <= tp + 0.255)) for tp in p_long], dtype=np.float64)
                bs = np.array([np.sum((so >= tp - 0.255) & (so <= tp - 0.005)) for tp in p_long], dtype=np.float64)
                if (ev.mean()/0.250 >= bs.mean()/0.250 * 2.2 + 8.0) and np.sum((ev-bs)!=0)>=5:
                    if stats.wilcoxon(ev - bs, alternative='greater')[1] < 0.001: ok = True
        if ok: opto_uids.add(u)

    rs_uids = [u for u in spk_map if u not in opto_uids and uid_dur.get(u, 0.5) >= 0.45]
    fs_uids = [u for u in spk_map if u not in opto_uids and uid_dur.get(u, 0.5) < 0.40]

    # Flash latencies
    fl_lats = {'Pvalb_opto': [], 'Sst_opto': [], 'FS_putative': [], 'RS_putative': []}
    if 'flashes_presentations' in f['intervals']:
        fl_st = f['intervals']['flashes_presentations']['start_time'][:]
        fl_st = fl_st[fl_st < opto_t0]
        b_fl = np.linspace(-0.050, 0.100, 151)
        for u, spk in spk_map.items():
            sp = spk[spk < opto_t0]
            psth = np.zeros(150)
            for tf in fl_st:
                i0, i1 = np.searchsorted(sp, [tf-0.050, tf+0.100])
                if i1 > i0: psth += np.histogram(sp[i0:i1]-tf, bins=b_fl)[0]
            bs_m, bs_s = psth[:50].mean(), psth[:50].std() + 1e-6
            resp = psth[50:]
            if (np.max(resp[:85]) - bs_m) / bs_s >= 3.5:
                lat = float(np.argmax(resp[:85] >= bs_m + 0.5*(np.max(resp[:85])-bs_m))) + 0.5
                if u in opto_uids: fl_lats[f'{cre}_opto'].append(lat)
                elif u in rs_uids: fl_lats['RS_putative'].append(lat)
                elif u in fs_uids: fl_lats['FS_putative'].append(lat)

    # CCG candidate screening
    inh_pool = [(u, f'{cre}_opto') for u in opto_uids] + ([(u, 'PV_FS') for u in fs_uids] if cre == 'Pvalb' else [])
    pre_clean = {u: np.ascontiguousarray(spk_map[u][spk_map[u] < opto_t0], dtype=np.float64) for u in set([x[0] for x in inh_pool] + rs_uids)}
    rs_act = [u for u in rs_uids if len(pre_clean[u]) >= 3000]
    box20 = np.ones(20, dtype=np.float64) / 20.0
    cands = []
    for iu, kind in inh_pool:
        sp_i = pre_clean[iu]
        if len(sp_i) < 1500: continue
        for ru in rs_act:
            sp_r = pre_clean[ru]
            ccg = np.zeros(120, dtype=np.int64)
            _lib.compute_ccg_120(sp_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(sp_i), sp_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(sp_r), ccg.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
            if ccg.sum() < 300: continue
            exp_c = np.convolve(ccg.astype(np.float64), box20, mode='same')
            zb = (ccg[63:84] - exp_c[63:84]) / np.sqrt(np.maximum(exp_c[63:84], 4.0))
            if float(np.min(zb)) <= -2.8:
                cands.append((kind, sid, iu, ru, ccg, sp_i, sp_r))

    # LFP Beta vs Gamma PPC & RS-RS noise correlation (on brain_observatory_1.1 sessions or drifting_gratings_75_repeats)
    ppc_rows, rsc_row = [], None
    dg_key = 'drifting_gratings_presentations' if 'drifting_gratings_presentations' in f['intervals'] else ('drifting_gratings_75_repeats_presentations' if 'drifting_gratings_75_repeats_presentations' in f['intervals'] else None)
    if dg_key and 'spontaneous_presentations' in f['intervals']:
        sp_st, sp_en = f['intervals']['spontaneous_presentations']['start_time'][:], f['intervals']['spontaneous_presentations']['stop_time'][:]
        vsp = np.where((sp_en < opto_t0) & ((sp_en - sp_st) >= 60.0))[0]
        dg_st, dg_en = f['intervals'][dg_key]['start_time'][:], f['intervals'][dg_key]['stop_time'][:]
        vdg = dg_st < opto_t0
        dg_st, dg_en = dg_st[vdg], dg_en[vdg]
        if len(vsp) and len(dg_st):
            sp_t0, sp_t1 = float(sp_st[vsp[0]]), float(min(sp_en[vsp[0]], sp_st[vsp[0]] + 150.0))
            dg_t0, dg_t1 = float(dg_st[0]), float(min(dg_st[0] + 180.0, opto_t0))
            dsub = (dg_st >= dg_t0) & (dg_en <= dg_t1)
            dg_ints = np.column_stack([dg_st[dsub] + 0.25, dg_en[dsub]])
            rf_lfp = remfile.File(f'{S3_BASE}/session_{sid}/probe_{pid}_lfp.nwb')
            flfp = h5py.File(rf_lfp, 'r')
            lgrp = flfp['acquisition'][f'probe_{pid}_lfp_data']
            leids = flfp['general']['extracellular_ephys']['electrodes']['id'][:].astype(int)
            v1_cids = set(chan_df[(chan_df['ecephys_probe_id']==pid) & (chan_df['ecephys_structure_acronym']=='VISp')]['id'].astype(int).values)
            v1_cols = [ci for ci, eid in enumerate(leids) if int(eid) in v1_cids]
            mid_col = int(v1_cols[len(v1_cols)//2])
            ts_ds = lgrp['timestamps']
            n_lfp = ts_ds.shape[0]
            ts_h = ts_ds[:2000]
            fs_lfp = float(1.0 / np.median(np.diff(ts_h)))
            t0_lfp = float(ts_h[0])
            def get_seg(ta, tb):
                i0 = max(0, min(n_lfp-100, int((ta - t0_lfp)*fs_lfp)))
                i1 = max(i0+100, min(n_lfp, int((tb - t0_lfp)*fs_lfp)))
                return ts_ds[i0:i1], lgrp['data'][i0:i1, mid_col].astype(np.float64)
            def bph(sig, flo, fhi):
                sos = signal.butter(4, [flo/(0.5*fs_lfp), fhi/(0.5*fs_lfp)], btype='bandpass', output='sos')
                return np.angle(signal.hilbert(signal.sosfiltfilt(sos, sig)))
            ts_sp, sig_sp = get_seg(sp_t0, sp_t1)
            ph_sp_b, ph_sp_g = bph(sig_sp, 15.0, 25.0), bph(sig_sp, 35.0, 65.0)
            ts_dg, sig_dg = get_seg(dg_t0, dg_t1)
            ph_dg_b, ph_dg_g = bph(sig_dg, 15.0, 25.0), bph(sig_dg, 35.0, 65.0)
            for u, spk in spk_map.items():
                ucls = f'{cre}_opto' if u in opto_uids else ('RS' if u in rs_uids else ('FS' if u in fs_uids else 'other'))
                if ucls == 'other': continue
                s_sp = spk[(spk >= sp_t0+0.5) & (spk <= sp_t1-0.5)]
                s_dg_l = [spk[(spk >= a) & (spk <= b)] for a, b in dg_ints if b > a]
                s_dg = np.concatenate(s_dg_l) if s_dg_l else np.array([])
                if len(s_sp) >= 35 and len(s_dg) >= 35:
                    isp = np.clip(np.searchsorted(ts_sp, s_sp), 0, len(ph_sp_b)-1)
                    idg = np.clip(np.searchsorted(ts_dg, s_dg), 0, len(ph_dg_b)-1)
                    ppc_rows.append({'session_id': sid, 'uid': u, 'cell_class': ucls,
                        'ppc_beta_spont': compute_ppc(ph_sp_b[isp]), 'ppc_beta_vis': compute_ppc(ph_dg_b[idg]),
                        'ppc_gamma_spont': compute_ppc(ph_sp_g[isp]), 'ppc_gamma_vis': compute_ppc(ph_dg_g[idg])})
            rs_top = rs_act[:45]
            if len(rs_top) >= 10:
                sp_bins = np.arange(sp_t0, sp_t1, 0.100)
                msp = np.array([np.histogram(spk_map[u], bins=sp_bins)[0] for u in rs_top], dtype=np.float64)
                mdg = np.array([np.concatenate([np.histogram(spk_map[u], bins=np.arange(a, b, 0.100))[0] for a, b in dg_ints if b-a >= 0.4]) for u in rs_top], dtype=np.float64)
                vr = (msp.std(axis=1)>0) & (mdg.std(axis=1)>0)
                if vr.sum() >= 8:
                    csp, cdg = np.corrcoef(msp[vr]), np.corrcoef(mdg[vr])
                    tri = np.triu_indices(csp.shape[0], k=1)
                    rsc_row = {'session_id': sid, 'n_pairs': int(len(tri[0])), 'rsc_spont': round(float(np.nanmean(csp[tri])), 5), 'rsc_vis': round(float(np.nanmean(cdg[tri])), 5)}

    meta = {'session_id': sid, 'cre': cre, 'n_v1': len(spk_map), 'n_opto': len(opto_uids), 'n_rs': len(rs_uids), 'n_fs': len(fs_uids), 'n_cands': len(cands), 'sec': round(time.time()-ts0, 1)}
    print('DONE SESSION:', meta, flush=True)
    return meta, fl_lats, cands, ppc_rows, rsc_row

with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(process_one_session, sessions_8))

opto_summary, all_cands, all_ppc, all_rsc = [], [], [], []
fl_all = {'Pvalb_opto': [], 'Sst_opto': [], 'FS_putative': [], 'RS_putative': []}
for meta, fl_l, cands, ppc_r, rsc_r in results:
    opto_summary.append(meta)
    for k in fl_all: fl_all[k].extend(fl_l[k])
    all_cands.extend(cands)
    all_ppc.extend(ppc_r)
    if rsc_r: all_rsc.append(rsc_r)

tj0 = time.time()
print(f'Running OpenMP 4-thread exact O(1) 1,000 Stark & Abeles jitters on {len(all_cands)} candidates...', flush=True)
bins_ccg = np.linspace(-0.015, 0.015, 121)
centers_ms = 0.5 * (bins_ccg[:-1] + bins_ccg[1:]) * 1000.0
cand_meta, p_by_kind = [], {}
for idx_c, (kind, sid, iu, ru, ccg_obs, sp_i, sp_r) in enumerate(all_cands):
    null_c = np.zeros((1000, 21), dtype=np.float64)
    _lib.stark_abeles_1000_exact_omp(sp_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(sp_i), sp_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(sp_r), 1000, int(sid + iu*31 + ru), null_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    mu, sd = null_c.mean(axis=0), null_c.std(axis=0, ddof=1) + 1.0
    z_obs = (ccg_obs[63:84] - mu) / sd
    z_nmin = np.min((null_c - mu[None,:]) / sd[None,:], axis=1)
    omin = float(np.min(z_obs))
    pm = float((1 + np.sum(z_nmin <= omin)) / 1001.0)
    tb = int(np.argmin(z_obs))
    lat = float(centers_ms[63 + tb])
    dep = mu - ccg_obs[63:84]
    fwhm = float(np.sum(dep >= 0.5 * dep[tb]) * 0.25)
    cand_meta.append({'kind': kind, 'session_id': sid, 'pre_uid': iu, 'post_uid': ru, 'z_mc_1000': round(omin, 2), 'p_mc': round(pm, 5), 'trough_latency_ms': round(lat, 3), 'fwhm_window_ms': round(fwhm, 3)})
    p_by_kind.setdefault(kind, []).append((idx_c, pm))
print(f'Finished all 1,000-jitter runs in {time.time()-tj0:.2f}s!', flush=True)

# Apply BH-FDR within each cell-type family AND globally!
p_glob = bh_fdr([d['p_mc'] for d in cand_meta])
for d, qg in zip(cand_meta, p_glob): d['q_fdr_global'] = round(float(qg), 5)
for kind, pairs in p_by_kind.items():
    qf = bh_fdr([x[1] for x in pairs])
    for (ic, _), qv in zip(pairs, qf): cand_meta[ic]['q_fdr_family'] = round(float(qv), 5)

val_pairs = [d for d in cand_meta if d['q_fdr_family'] < 0.05]
ccg_df = pd.DataFrame(val_pairs)
ccg_sum = {}
if len(ccg_df):
    for k, g in ccg_df.groupby('kind'):
        ccg_sum[k] = {
            'n_q05_pairs': int(len(g)),
            'median_trough_latency_ms': round(float(g['trough_latency_ms'].median()), 3),
            'iqr_latency_ms': round(float(np.percentile(g['trough_latency_ms'],75)-np.percentile(g['trough_latency_ms'],25)), 3),
            'median_fwhm_ms': round(float(g['fwhm_window_ms'].median()), 3),
            'mean_fwhm_ms': round(float(g['fwhm_window_ms'].mean()), 3),
            'mean_z': round(float(g['z_mc_1000'].mean()), 2),
        }
    if 'Pvalb_opto' in ccg_sum and 'Sst_opto' in ccg_sum:
        gp = ccg_df[ccg_df['kind']=='Pvalb_opto']
        gs = ccg_df[ccg_df['kind']=='Sst_opto']
        ccg_sum['mannwhitney_Pvalb_vs_Sst'] = {
            'p_latency_Pvalb_faster': float(stats.mannwhitneyu(gp['trough_latency_ms'], gs['trough_latency_ms'], alternative='less')[1]),
            'p_fwhm_Pvalb_narrower': float(stats.mannwhitneyu(gp['fwhm_window_ms'], gs['fwhm_window_ms'], alternative='less')[1]),
        }

ppc_df = pd.DataFrame(all_ppc).dropna()
ppc_summary = {}
for cls in sorted(ppc_df['cell_class'].unique()):
    g = ppc_df[ppc_df['cell_class'] == cls]
    dbeta = (g['ppc_beta_vis'] - g['ppc_beta_spont']).values
    dgam = (g['ppc_gamma_vis'] - g['ppc_gamma_spont']).values
    dint = dgam - dbeta
    def perm1000(arr):
        obs = float(arr.mean())
        ns = np.array([float((arr * rng.choice([-1.0, 1.0], size=len(arr))).mean()) for _ in range(1000)])
        z = float(obs / (ns.std(ddof=1) + 1e-12))
        p = float((1 + np.sum(np.abs(ns) >= abs(obs))) / 1001.0)
        return obs, z, p
    mb, zb, pb = perm1000(dbeta)
    mg, zg, pg = perm1000(dgam)
    mi, zi, pi = perm1000(dint)
    ppc_summary[cls] = {
        'n_units': int(len(g)),
        'beta_spont_mean': round(float(g['ppc_beta_spont'].mean()), 6),
        'beta_vis_mean': round(float(g['ppc_beta_vis'].mean()), 6),
        'delta_beta': round(mb, 6), 'z_beta_1000perm': round(zb, 2), 'p_beta': round(pb, 5),
        'gamma_spont_mean': round(float(g['ppc_gamma_spont'].mean()), 6),
        'gamma_vis_mean': round(float(g['ppc_gamma_vis'].mean()), 6),
        'delta_gamma': round(mg, 6), 'z_gamma_1000perm': round(zg, 2), 'p_gamma': round(pg, 5),
        'gamma_minus_beta_interaction_z': round(zi, 2), 'p_interaction': round(pi, 5),
    }

fl_sum = {k: {'n': len(v), 'median_ms': round(float(np.median(v)), 2) if v else None, 'mean_ms': round(float(np.mean(v)), 2) if v else None} for k, v in fl_all.items()}
if fl_all['Pvalb_opto'] and fl_all['Sst_opto']:
    fl_sum['p_Pvalb_faster_than_Sst'] = float(stats.mannwhitneyu(fl_all['Pvalb_opto'], fl_all['Sst_opto'], alternative='less')[1])

out = {
    'elapsed_s': round(time.time()-t0, 2),
    'sessions': opto_summary,
    'flash_latency_ms': fl_sum,
    'ccg_total_candidates': len(all_cands),
    'ccg_validated_q05_summary': ccg_sum,
    'ppc_15_25_beta_vs_35_65_gamma': ppc_summary,
    'rs_rs_noise_correlation_100ms': all_rsc,
}
with open(f'{LAB}/ref2_neuropixels_8mice_turbo.json', 'w') as fp:
    json.dump(out, fp, indent=2)
print('ALL TURBO 8-MICE COMPLETE:', json.dumps(out, indent=2), flush=True)
