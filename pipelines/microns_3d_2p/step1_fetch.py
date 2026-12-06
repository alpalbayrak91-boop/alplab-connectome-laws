import os, io, time, h5py, requests, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from requests.adapters import HTTPAdapter
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = '/var/tmp/microns_2p_lab/data'
os.makedirs(DATA_DIR, exist_ok=True)
UA = {'User-Agent': 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'}

def make_sess(pool=64):
    s = requests.Session()
    s.headers.update(UA)
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool, max_retries=4)
    s.mount('https://', ad)
    s.mount('http://', ad)
    return s

def load_mat_table(sess, ver, table, merged=True):
    suf = '_merged' if merged else ''
    base = f'https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/{ver}/{table}{suf}'
    rh = sess.get(base + '_header.csv', timeout=30)
    rd = sess.get(base + '.csv.gz', timeout=90)
    rh.raise_for_status()
    rd.raise_for_status()
    cols = pd.read_csv(io.BytesIO(rh.content), header=None, names=['col', 'type'])['col'].tolist()
    return pd.read_csv(io.BytesIO(rd.content), compression='gzip', header=None, names=cols, low_memory=False)

def main():
    t0 = time.time()
    sess = make_sess(64)

    # 1. List v1412 tables to find exact myelination & mtype & proofreading table names
    gr = sess.get('https://storage.googleapis.com/storage/v1/b/mat_dbs/o?prefix=public/minnie65_phase3_v1/v1412/&maxResults=500', timeout=30).json()
    v1412_names = [it['name'].split('/')[-1] for it in gr.get('items', []) if it['name'].endswith('.csv.gz')]
    print('v1412 tables count:', len(v1412_names), flush=True)
    for nm in sorted(v1412_names):
        if any(k in nm for k in ['myel', 'proof', 'mtype', 'coreg', 'nuc', 'cell']):
            print('  tbl:', nm, flush=True)

    # 2. Download GCS v1412 & v661 tables
    mat_jobs = [
        ('v1412', 'proofreading_status_and_strategy'),
        ('v1412', 'aibs_metamodel_mtypes_v661_v2'),
        ('v1412', 'nucleus_detection_v0'),
        ('v661', 'nucleus_detection_v0'),
        ('v1412', 'coregistration_manual_v4'),
        ('v1412', 'coregistration_auto_phase3_fwd_apl_vess_combined_v2'),
        ('v1412', 'functional_properties_v3_bcm'),
    ]
    if 'vortex_manual_myelination_v0_merged.csv.gz' in v1412_names:
        mat_jobs.append(('v1412', 'vortex_manual_myelination_v0'))
    for ver, tbl in mat_jobs:
        outp = os.path.join(DATA_DIR, f'{tbl}_{ver}.parquet')
        if not os.path.exists(outp):
            df = load_mat_table(sess, ver, tbl)
            df.to_parquet(outp, index=False)
            print(f'Saved {outp}: {df.shape} ({time.time()-t0:.1f}s)', flush=True)

    # 3. Download BossDB Ding et al. 2025 + Digital Twin v2 + Zenodo 16744240
    direct_files = [
        ('https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/functional_connectomics/node_and_edge_properties/v1/node_data_v1.pkl', 'node_data_v1.pkl'),
        ('https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/functional_connectomics/node_and_edge_properties/v1/edge_data_v1.pkl', 'edge_data_v1.pkl'),
        ('https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/digital_twin_properties/v2/ori_dir_tuning/units.csv', 'dt_v2_ori_dir_units.csv'),
        ('https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/digital_twin_properties/v2/performance/units.csv', 'dt_v2_perf_units.csv'),
        ('https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/functional_data/digital_twin_properties/v2/anatomy/units.csv', 'dt_v2_anat_units.csv'),
        ('https://zenodo.org/api/records/16744240/files/microns_mm3_connectome_v1412.h5/content', 'microns_mm3_connectome_v1412.h5'),
    ]
    for url, fn in direct_files:
        dst = os.path.join(DATA_DIR, fn)
        if not os.path.exists(dst):
            t1 = time.time()
            with sess.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(dst + '.part', 'wb') as f:
                    for ch in r.iter_content(chunk_size=8*1024*1024):
                        if ch:
                            f.write(ch)
            os.rename(dst + '.part', dst)
            print(f'Downloaded {fn}: {os.path.getsize(dst)/1e6:.1f} MB in {time.time()-t1:.1f}s', flush=True)

    print(f'STEP 1 PART A COMPLETE in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
