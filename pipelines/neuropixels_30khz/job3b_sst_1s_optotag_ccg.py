import ctypes, json, time
import h5py, remfile
import numpy as np
import pandas as pd
from scipy import stats

t0 = time.time()
LAB = '/var/tmp/neuropixels_lab'
S3_BASE = 'https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-coding-neuropixels/ecephys-cache'
_lib = ctypes.CDLL(f'{LAB}/libccg2.so')
_lib.compute_ccg_120.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
_lib.stark_abeles_1000_jitters.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double)]

units_df = pd.read_csv(f'{LAB}/units.csv', usecols=['id','ecephys_channel_id','quality','duration','presence_ratio'])
chan_df = pd.read_csv(f'{LAB}/channels.csv', usecols=['id','ecephys_probe_id','ecephys_structure_acronym'])
m = units_df[units_df['quality']=='good'].merge(chan_df, left_on='ecephys_channel_id', right_on='id', suffixes=('','_ch'))

# 4 rich Sst-IRES-Cre;Ai32 VISp sessions
sst_runs = [(794812542, 810758781), (760693773, 769322827), (839068429, 868929138), (762602078, 768909182)]
flash_sst, ccg_cands, sess_info = [], [], []
bins_ccg = np.linspace(-0.015, 0.015, 121)
centers_ms = 0.5 * (bins_ccg[:-1] + bins_ccg[1:]) * 1000.0
box20 = np.ones(20, dtype=np.float64) / 20.0

for sid, pid in sst_runs:
    v1_u = m[(m['ecephys_probe_id']==pid) & (m['ecephys_structure_acronym']=='VISp') & (m['presence_ratio']>=0.85)]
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

    op = f['processing']['optotagging']['optogenetic_stimulation']
    op_start, op_dur, op_lvl = op['start_time'][:], op['duration'][:], op['level'][:]
    opto_t0 = float(np.min(op_start)) - 5.0
    # Siegle et al. Nature 2021 Sst-IRES-Cre optotagging: 10ms pulses ([1ms, 20ms]) OR 1.0s pulses ([5ms, 250ms]) at high light level!
    hi_lvl = np.percentile(op_lvl, 60)
    p_short = op_start[(op_dur <= 0.02) & (op_lvl >= hi_lvl)]
    p_long = op_start[(op_dur >= 0.50) & (op_lvl >= hi_lvl)]

    sst_opto = set()
    for u, spk in spk_map.items():
        so = spk[spk >= opto_t0]
        # Check short pulse [1ms, 20ms] vs [-20ms, -1ms]
        ok = False
        if len(p_short) >= 10:
            ev = np.array([np.sum((so >= tp + 0.001) & (so <= tp + 0.020)) for tp in p_short], dtype=np.float64)
            bs = np.array([np.sum((so >= tp - 0.020) & (so <= tp - 0.001)) for tp in p_short], dtype=np.float64)
            if (ev.mean()/0.019 >= bs.mean()/0.019 * 2.0 + 6.0) and np.sum((ev-bs)!=0)>=5:
                if stats.wilcoxon(ev - bs, alternative='greater')[1] < 0.002:
                    ok = True
        if (not ok) and len(p_long) >= 10:
            ev = np.array([np.sum((so >= tp + 0.005) & (so <= tp + 0.255)) for tp in p_long], dtype=np.float64)
            bs = np.array([np.sum((so >= tp - 0.255) & (so <= tp - 0.005)) for tp in p_long], dtype=np.float64)
            if (ev.mean()/0.250 >= bs.mean()/0.250 * 2.2 + 8.0) and np.sum((ev-bs)!=0)>=5:
                if stats.wilcoxon(ev - bs, alternative='greater')[1] < 0.001:
                    ok = True
        if ok:
            sst_opto.add(u)

    rs_uids = [u for u in spk_map if u not in sst_opto and uid_dur.get(u, 0.5) >= 0.45]
    sess_info.append({'session_id': sid, 'n_v1': len(spk_map), 'n_sst_opto': len(sst_opto), 'n_rs': len(rs_uids)})
    print(f'Sst session {sid}: V1={len(spk_map)}, Sst_opto={len(sst_opto)}, RS={len(rs_uids)}', flush=True)

    if 'flashes_presentations' in f['intervals']:
        fl_st = f['intervals']['flashes_presentations']['start_time'][:]
        fl_st = fl_st[fl_st < opto_t0]
        b_fl = np.linspace(-0.050, 0.100, 151)
        for u in sst_opto:
            sp = spk_map[u][spk_map[u] < opto_t0]
            psth = np.zeros(150)
            for tf in fl_st:
                i0, i1 = np.searchsorted(sp, [tf-0.050, tf+0.100])
                if i1 > i0: psth += np.histogram(sp[i0:i1]-tf, bins=b_fl)[0]
            bs_m, bs_s = psth[:50].mean(), psth[:50].std() + 1e-6
            resp = psth[50:]
            if (np.max(resp[:85]) - bs_m) / bs_s >= 3.5:
                flash_sst.append(float(np.argmax(resp[:85] >= bs_m + 0.5*(np.max(resp[:85])-bs_m))) + 0.5)

    pre_clean = {u: np.ascontiguousarray(spk_map[u][spk_map[u] < opto_t0], dtype=np.float64) for u in list(sst_opto) + rs_uids}
    rs_act = [u for u in rs_uids if len(pre_clean[u]) >= 3000]
    for iu in sst_opto:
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
                ccg_cands.append((sid, iu, ru, ccg, sp_i, sp_r))

print(f'Validating {len(ccg_cands)} Sst_opto->RS candidates with 1,000 Stark & Abeles jitters...', flush=True)
val_rows, p_raw = [], []
for sid, iu, ru, ccg_obs, sp_i, sp_r in ccg_cands:
    null_c = np.zeros((1000, 21), dtype=np.float64)
    _lib.stark_abeles_1000_jitters(sp_i.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(sp_i), sp_r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(sp_r), 1000, int(sid+iu+ru), null_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    mu, sd = null_c.mean(axis=0), null_c.std(axis=0, ddof=1) + 1.0
    z_obs = (ccg_obs[63:84] - mu) / sd
    z_nmin = np.min((null_c - mu[None,:]) / sd[None,:], axis=1)
    omin = float(np.min(z_obs))
    pm = float((1 + np.sum(z_nmin <= omin)) / 1001.0)
    tb = int(np.argmin(z_obs))
    lat = float(centers_ms[63 + tb])
    dep = mu - ccg_obs[63:84]
    fwhm = float(np.sum(dep >= 0.5 * dep[tb]) * 0.25)
    p_raw.append(pm)
    val_rows.append({'session_id': sid, 'pre_uid': iu, 'post_uid': ru, 'z_mc_1000': round(omin, 2), 'p_mc': round(pm, 5), 'trough_latency_ms': round(lat, 3), 'fwhm_window_ms': round(fwhm, 3)})

# BH-FDR
if p_raw:
    p_arr = np.array(p_raw)
    ord_i = np.argsort(p_arr)
    qm = 1.0
    q_arr = np.empty_like(p_arr)
    for rr in range(len(p_arr)-1, -1, -1):
        idx = ord_i[rr]
        qm = min(qm, p_arr[idx]*len(p_arr)/(rr+1))
        q_arr[idx] = qm
    for r_d, qv in zip(val_rows, q_arr):
        r_d['q_fdr'] = round(float(qv), 5)

sig_sst = [r for r in val_rows if r.get('q_fdr', 1.0) < 0.05]
out3b = {
    'elapsed_s': round(time.time()-t0, 2),
    'sst_sessions': sess_info,
    'sst_flash_latencies_ms': {'n': len(flash_sst), 'median_ms': round(float(np.median(flash_sst)), 2) if flash_sst else None, 'values': flash_sst},
    'n_candidates': len(ccg_cands),
    'n_q05_validated': len(sig_sst),
    'median_trough_latency_ms': round(float(np.median([x['trough_latency_ms'] for x in sig_sst])), 3) if sig_sst else None,
    'median_fwhm_ms': round(float(np.median([x['fwhm_window_ms'] for x in sig_sst])), 3) if sig_sst else None,
    'validated_pairs': sig_sst,
    'all_candidates': val_rows[:20],
}
with open(f'{LAB}/ref2_sst_1s_optotag_results.json', 'w') as fp:
    json.dump(out3b, fp, indent=2)
print('DONE JOB3B:', json.dumps(out3b, indent=2), flush=True)
