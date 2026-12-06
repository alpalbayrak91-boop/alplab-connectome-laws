import os, io, time, pickle, requests, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from scipy import stats
from requests.adapters import HTTPAdapter
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = '/var/tmp/microns_2p_lab/data'
UA = {'User-Agent': 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'}

def make_sess(pool=64):
    s = requests.Session()
    s.headers.update(UA)
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool, max_retries=4)
    s.mount('https://', ad)
    return s

def compute_oracle_loo(arr_list):
    # arr_list: list of 6 video arrays, each shape (R_v, T, U)
    # Leave-one-repeat-out correlation concatenated across the 6 videos (or per-video mean), matching MICrONS oracle definition
    U = arr_list[0].shape[2]
    per_vid_corrs = []
    for A in arr_list:
        R, T, _ = A.shape
        sum_all = A.sum(axis=0) # (T, U)
        corrs_r = np.zeros((R, U), dtype=np.float64)
        for r in range(R):
            x = A[r] # (T, U)
            y = (sum_all - x) / max(R - 1, 1) # mean of other R-1 repeats
            xm = x - x.mean(axis=0, keepdims=True)
            ym = y - y.mean(axis=0, keepdims=True)
            num = (xm * ym).sum(axis=0)
            den = np.sqrt((xm * xm).sum(axis=0) * (ym * ym).sum(axis=0)) + 1e-12
            corrs_r[r] = num / den
        per_vid_corrs.append(corrs_r.mean(axis=0))
    return np.mean(per_vid_corrs, axis=0)

def main():
    t0 = time.time()
    sess = make_sess(64)
    dt_perf = pd.read_csv(os.path.join(DATA_DIR, 'dt_v2_perf_units.csv'))
    nd = pd.read_pickle(os.path.join(DATA_DIR, 'node_data_v1.pkl'))
    cm = pd.read_parquet(os.path.join(DATA_DIR, 'coregistration_manual_v4_v1412.parquet'))
    ca = pd.read_parquet(os.path.join(DATA_DIR, 'coregistration_auto_phase3_fwd_apl_vess_combined_v2_v1412.parquet'))

    # Keep ALL coregistered units in Ding (12,894), Manual v4 (19,181), AND Auto v2 with residual <= 10 um!
    needed = set()
    for s, sc, u in zip(nd['scan_session'].astype(int), nd['scan_idx'].astype(int), nd['unit_id'].astype(int)):
        needed.add((s, sc, u))
    for s, sc, u in zip(cm['session'].astype(int), cm['scan_idx'].astype(int), cm['unit_id'].astype(int)):
        needed.add((s, sc, u))
    ca_good = ca[ca['residual'] <= 10.0]
    for s, sc, u in zip(ca_good['session'].astype(int), ca_good['scan_idx'].astype(int), ca_good['unit_id'].astype(int)):
        needed.add((s, sc, u))
    print(f'Total unique needed functional units: {len(needed)}', flush=True)

    r_list = sess.get('https://bossdb-open-data.s3.amazonaws.com/?list-type=2&prefix=iarpa_microns/minnie/functional_data/foundation_model/train_digital_twin/microns_scans/evaluation_data/&delimiter=/', timeout=30)
    root = ET.fromstring(r_list.text)
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    scan_dirs = sorted([cp.text for cp in root.findall('s3:CommonPrefixes/s3:Prefix', ns)])

    scans_out = {}
    stim_info = {}
    for sdir in scan_dirs:
        tag = sdir.strip('/').split('/')[-1]
        _, sess_id, scan_id = tag.split('_')
        sess_id, scan_id = int(sess_id), int(scan_id)
        sub_dt = dt_perf[(dt_perf['session'] == sess_id) & (dt_perf['scan_idx'] == scan_id)].reset_index(drop=True)
        mask = np.array([(sess_id, scan_id, int(uid)) in needed for uid in sub_dt['unit_id'].values])
        keep_idx = np.where(mask)[0]
        keep_uids = sub_dt['unit_id'].values[keep_idx].astype(np.int32)
        keep_cc_max = sub_dt['cc_max'].values[keep_idx].astype(np.float32)

        rk = sess.get(f'https://bossdb-open-data.s3.amazonaws.com/?list-type=2&prefix={sdir}&max-keys=1000', timeout=30)
        rroot = ET.fromstring(rk.text)
        all_keys = [ct.find('s3:Key', ns).text for ct in rroot.findall('s3:Contents', ns)]
        unit_keys = sorted([k for k in all_keys if '/units/video' in k and k.endswith('.npy')])
        mod_keys = sorted([k for k in all_keys if '/modulations/video' in k and k.endswith('.npy')])
        stim_keys = sorted([k for k in all_keys if '/stimuli/video' in k and k.endswith('repeat0.npy')])

        def fetch_npy(k):
            rr = sess.get('https://bossdb-open-data.s3.amazonaws.com/' + k, timeout=60)
            rr.raise_for_status()
            return k, np.load(io.BytesIO(rr.content))

        with ThreadPoolExecutor(max_workers=32) as ex:
            u_res = dict(ex.map(fetch_npy, unit_keys))
            m_res = dict(ex.map(fetch_npy, mod_keys))
            if not stim_info and stim_keys:
                s_res = dict(ex.map(fetch_npy, stim_keys))
                for sk, sarr in s_res.items():
                    vid = sk.split('/stimuli/')[1].split('/')[0]
                    sf = sarr.astype(np.float32)
                    frame_diff = np.mean(np.abs(np.diff(sf, axis=0)), axis=(1,2,3))
                    frame_lum = np.mean(sf, axis=(1,2,3))
                    frame_contrast = np.std(sf, axis=(1,2,3))
                    stim_info[vid] = {'frame_diff': frame_diff, 'frame_lum': frame_lum, 'frame_contrast': frame_contrast}

        vids = sorted(list({k.split('/units/')[1].split('/')[0] for k in unit_keys}))
        vid_dict, mod_dict = {}, {}
        for v in vids:
            v_uk = sorted([k for k in unit_keys if f'/units/{v}/' in k], key=lambda x: int(x.split('repeat')[1].split('.')[0]))
            v_mk = sorted([k for k in mod_keys if f'/modulations/{v}/' in k], key=lambda x: int(x.split('repeat')[1].split('.')[0]))
            vid_dict[v] = np.stack([u_res[k][:, keep_idx] for k in v_uk], axis=0).astype(np.float32)
            mod_dict[v] = np.stack([m_res[k] for k in v_mk], axis=0).astype(np.float32)

        oracle_emp = compute_oracle_loo([vid_dict[v] for v in vids])
        r_check, _ = stats.pearsonr(oracle_emp[np.isfinite(keep_cc_max)], keep_cc_max[np.isfinite(keep_cc_max)])
        scans_out[(sess_id, scan_id)] = {
            'unit_ids': keep_uids,
            'cc_max_dt': keep_cc_max,
            'oracle_emp': oracle_emp.astype(np.float32),
            'videos': vid_dict,
            'modulations': mod_dict,
        }
        print(f'Scan ({sess_id},{scan_id}): kept={len(keep_uids)}/{len(sub_dt)}, mod_shape={mod_dict[vids[0]].shape}, r(oracle_emp, cc_max)={r_check:.4f} ({time.time()-t0:.1f}s)', flush=True)

    out_pkl = os.path.join(DATA_DIR, 'live_2p_oracle_traces.pkl')
    with open(out_pkl, 'wb') as f:
        pickle.dump({'scans': scans_out, 'stim_info': stim_info}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'SAVED {out_pkl}: {os.path.getsize(out_pkl)/1e6:.1f} MB in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
