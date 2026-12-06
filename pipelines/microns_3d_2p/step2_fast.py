import os, io, time, math, pickle, h5py, orjson, requests, xml.etree.ElementTree as ET
import numpy as np, pandas as pd
from requests.adapters import HTTPAdapter
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree

DATA_DIR = '/var/tmp/microns_2p_lab/data'
UA = {'User-Agent': 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'}

def make_sess(pool=96):
    s = requests.Session()
    s.headers.update(UA)
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool, max_retries=4)
    s.mount('https://', ad)
    s.mount('http://', ad)
    return s

def parse_swc_fast(swc_root_id, text, keep_tree=True):
    # Strip comment lines only if '#' in text
    if '#' in text:
        text = '\n'.join(ln for ln in text.splitlines() if ln and not ln.lstrip().startswith('#'))
    arr = np.fromstring(text, dtype=np.float64, sep=' ')
    if arr.size < 7 or (arr.size % 7) != 0:
        return None
    arr = arr.reshape(-1, 7)
    n = arr.shape[0]
    ids = arr[:, 0].astype(np.int32)
    ntype = arr[:, 1].astype(np.int8)
    pos_um = arr[:, 2:5].astype(np.float32)
    rad_um = np.maximum(arr[:, 5].astype(np.float32), 0.05)
    raw_parent = arr[:, 6].astype(np.int32)

    # Fast 0..n-1 index check (MICrONS SWCs are 0..n-1 contiguous!)
    if ids[0] == 0 and ids[-1] == n - 1 and np.all(ids == np.arange(n, dtype=np.int32)):
        parent = np.where((raw_parent >= 0) & (raw_parent < n) & (raw_parent != np.arange(n)), raw_parent, -1).astype(np.int32)
    else:
        id_map = {int(ids[i]): i for i in range(n)}
        parent = np.array([id_map.get(int(rp), -1) if int(rp) != int(ids[i]) else -1 for i, rp in enumerate(raw_parent)], dtype=np.int32)

    p_safe = np.maximum(parent, 0)
    diff = pos_um - pos_um[p_safe]
    seg_ds = np.sqrt(np.einsum('ij,ij->i', diff, diff)).astype(np.float64)
    seg_r = np.maximum(0.5 * (rad_um + rad_um[p_safe]), 0.05).astype(np.float64)
    seg_inv_sr = seg_ds / np.sqrt(seg_r)
    seg_r_w = seg_ds * seg_r

    # In topological SWCs (parent[i] < i), single forward pass without building Python child lists!
    plen = np.zeros(n, dtype=np.float64)
    inv_sr = np.zeros(n, dtype=np.float64)
    rad_sum = np.zeros(n, dtype=np.float64)
    if np.all(parent < np.arange(n)):
        # Fast C-like loop or topological segments
        p_list = parent.tolist()
        ds_list = seg_ds.tolist()
        isr_list = seg_inv_sr.tolist()
        rw_list = seg_r_w.tolist()
        pl_l = [0.0] * n
        is_l = [0.0] * n
        rs_l = [0.0] * n
        for i in range(n):
            p = p_list[i]
            if p >= 0:
                pl_l[i] = pl_l[p] + ds_list[i]
                is_l[i] = is_l[p] + isr_list[i]
                rs_l[i] = rs_l[p] + rw_list[i]
        plen = np.array(pl_l, dtype=np.float32)
        inv_sr = np.array(is_l, dtype=np.float32)
        rad_sum = np.array(rs_l, dtype=np.float64)
    else:
        children = [[] for _ in range(n)]
        roots = []
        p_list = parent.tolist()
        for i, p in enumerate(p_list):
            if p < 0:
                roots.append(i)
            else:
                children[p].append(i)
        ds_l, isr_l, rw_l = seg_ds.tolist(), seg_inv_sr.tolist(), seg_r_w.tolist()
        pl_l = [math.nan] * n
        is_l = [math.nan] * n
        rs_l = [0.0] * n
        for r in roots:
            pl_l[r] = 0.0
            is_l[r] = 0.0
            q = [r]
            hd = 0
            while hd < len(q):
                u = q[hd]; hd += 1
                lu, iu, rsu = pl_l[u], is_l[u], rs_l[u]
                for v in children[u]:
                    if math.isnan(pl_l[v]):
                        pl_l[v] = lu + ds_l[v]
                        is_l[v] = iu + isr_l[v]
                        rs_l[v] = rsu + rw_l[v]
                        q.append(v)
        plen = np.array(pl_l, dtype=np.float32)
        inv_sr = np.array(is_l, dtype=np.float32)
        rad_sum = np.array(rs_l, dtype=np.float64)

    mrad = np.where(plen > 1e-4, rad_sum / np.maximum(plen, 1e-4), rad_um).astype(np.float32)
    soma_cands = np.where(ntype == 1)[0]
    root_idx = int(soma_cands[0]) if len(soma_cands) > 0 else 0
    out = {
        'swc_root_id': int(swc_root_id),
        'soma_um': pos_um[root_idx].copy(),
        'ntype': ntype,
        'pos_um': pos_um,
        'rad_um': rad_um,
        'plen': plen,
        'inv_sr': inv_sr,
        'mrad': mrad,
    }
    if keep_tree:
        out['parent'] = parent
    return out

def main():
    t0 = time.time()
    sess = make_sess(96)
    h5_path = os.path.join(DATA_DIR, 'microns_mm3_connectome_v1412.h5')
    vp = pd.read_hdf(h5_path, key='connectivity/full/vertex_properties')
    ef = pd.read_hdf(h5_path, key='connectivity/full/edge_indices')
    with h5py.File(h5_path, 'r') as hf:
        all_id_sz = hf['connectivity/full/edges/block0_values'][:]

    nuc1412 = pd.read_parquet(os.path.join(DATA_DIR, 'nucleus_detection_v0_v1412.parquet'))
    nuc661 = pd.read_parquet(os.path.join(DATA_DIR, 'nucleus_detection_v0_v661.parquet'))
    pr_strat = pd.read_parquet(os.path.join(DATA_DIR, 'proofreading_status_and_strategy_v1412.parquet'))
    myel = pd.read_parquet(os.path.join(DATA_DIR, 'vortex_manual_myelination_v0_v1412.parquet'))
    cm = pd.read_parquet(os.path.join(DATA_DIR, 'coregistration_manual_v4_v1412.parquet'))
    nd = pd.read_pickle(os.path.join(DATA_DIR, 'node_data_v1.pkl'))

    nuc_valid = nuc1412[nuc1412['pt_root_id'] > 0]
    rc = nuc_valid['pt_root_id'].value_counts()
    ss_roots = set(rc[rc == 1].index)
    root_to_nuc = dict(zip(nuc_valid[nuc_valid['pt_root_id'].isin(ss_roots)]['pt_root_id'], nuc_valid[nuc_valid['pt_root_id'].isin(ss_roots)]['id']))
    nuc_to_r661 = dict(zip(nuc661['id'].astype(int), nuc661['pt_root_id'].astype(int)))

    vp = vp.copy()
    vp['orig_vp_idx'] = vp.index.astype(int)
    vp['nuc_id'] = vp['pt_root_id'].map(root_to_nuc).fillna(-1).astype(int)
    vp['r661'] = vp['nuc_id'].map(nuc_to_r661).fillna(0).astype(int)

    strat_dedup = pr_strat.drop_duplicates('pt_root_id').set_index('pt_root_id')
    vp['strategy_axon'] = vp['pt_root_id'].map(strat_dedup['strategy_axon']).fillna('none').astype(str)
    vp['strategy_dendrite'] = vp['pt_root_id'].map(strat_dedup['strategy_dendrite']).fillna('none').astype(str)

    myel_grp = myel.groupby('valid_id')['tag'].agg(n_pts='count', pos_pts=lambda s: int((s == 't').sum()))
    vp['myelin_n_pts'] = vp['pt_root_id'].map(myel_grp['n_pts']).fillna(0).astype(int)
    vp['myelin_pos_pts'] = vp['pt_root_id'].map(myel_grp['pos_pts']).fillna(0).astype(int)
    vp['is_myelinated_em'] = vp['myelin_pos_pts'] > 0

    vp['is_pr_1871'] = (vp['status_axon'] == 't') & (vp['status_dendrite'] == 't')
    coreg_nucs = set(cm['target_id'].astype(int)).union(set(nd['nucleus_id'].astype(int)))
    vp['is_coreg_manual_or_ding'] = vp['nuc_id'].isin(coreg_nucs)

    max_orig = int(vp['orig_vp_idx'].max()) + 1
    is_pr_arr = np.zeros(max_orig, dtype=bool)
    pr_orig_ids = vp.loc[vp['is_pr_1871'], 'orig_vp_idx'].values
    is_pr_arr[pr_orig_ids] = True

    cand_v_mask = vp['is_pr_1871'] | ((vp['synapse_class'] == 'EXC') & vp['is_coreg_manual_or_ding'] & (vp['r661'] > 0))
    is_cand_v = np.zeros(max_orig, dtype=bool)
    is_cand_v[vp.loc[cand_v_mask, 'orig_vp_idx'].values] = True

    erows = ef['row'].values.astype(np.int64)
    ecols = ef['col'].values.astype(np.int64)
    keep_e = is_pr_arr[erows] & is_cand_v[ecols] & (erows != ecols)
    sel_pos = np.where(keep_e)[0]
    sub_rows = erows[sel_pos]
    sub_cols = ecols[sel_pos]
    sub_id_sz = all_id_sz[sel_pos]

    active_orig = np.union1d(pr_orig_ids, np.unique(sub_cols))
    nodes_df = vp.loc[active_orig].sort_values(['is_pr_1871', 'orig_vp_idx'], ascending=[False, True]).reset_index(drop=True)
    nodes_df['node_idx'] = np.arange(len(nodes_df), dtype=np.int32)
    orig_to_node = np.full(max_orig, -1, dtype=np.int32)
    orig_to_node[nodes_df['orig_vp_idx'].values] = nodes_df['node_idx'].values

    syn_df = pd.DataFrame({
        'syn_id': sub_id_sz[:, 0].astype(np.int64),
        'syn_size': sub_id_sz[:, 1].astype(np.int32),
        'u_idx': orig_to_node[sub_rows],
        'v_idx': orig_to_node[sub_cols],
        'v_in_pr1871': is_pr_arr[sub_cols],
    })
    print(f'[1/4] Nodes={len(nodes_df)} (pr={nodes_df["is_pr_1871"].sum()}), synapses={len(syn_df)} ({time.time()-t0:.1f}s)', flush=True)

    # Use GCS JSON API for fast pagination of microns-static-links!
    swc_keys = []
    page_tok = None
    while True:
        prms = {'prefix': 'skel/swc/proofread/', 'maxResults': 1000}
        if page_tok:
            prms['pageToken'] = page_tok
        rj = sess.get('https://storage.googleapis.com/storage/v1/b/microns-static-links/o', params=prms, timeout=30).json()
        for it in rj.get('items', []):
            if it['name'].endswith('.swc'):
                swc_keys.append(it['name'])
        page_tok = rj.get('nextPageToken')
        if not page_tok:
            break
    print(f'  Found {len(swc_keys)} v1300 proofread SWCs ({time.time()-t0:.1f}s)', flush=True)

    def dl_v1300(key):
        rid = int(key.split('/')[-1].replace('.swc', ''))
        rr = sess.get(f'https://storage.googleapis.com/microns-static-links/{key}', timeout=30)
        return parse_swc_fast(rid, rr.text, keep_tree=True) if rr.status_code == 200 else None

    swc_map = {}
    unmatched = []
    pr_sub = nodes_df[nodes_df['is_pr_1871']]
    root_to_nidx = dict(zip(pr_sub['pt_root_id'].values, pr_sub['node_idx'].values))
    with ThreadPoolExecutor(max_workers=64) as ex:
        for res in ex.map(dl_v1300, swc_keys):
            if res is not None:
                rid = res['swc_root_id']
                if rid in root_to_nidx:
                    swc_map[int(root_to_nidx[rid])] = res
                else:
                    unmatched.append(res)

    rem_pr = [int(i) for i in pr_sub['node_idx'].values if int(i) not in swc_map]
    if rem_pr and unmatched:
        rem_xyz = nodes_df.loc[rem_pr, ['x_nm', 'y_nm', 'z_nm']].values * 0.001
        tr_kd = cKDTree(rem_xyz)
        for s in unmatched:
            d, idx = tr_kd.query(s['soma_um'])
            if d < 5.0:
                cand = rem_pr[int(idx)]
                if cand not in swc_map:
                    swc_map[cand] = s
    print(f'  Matched v1300 SWCs: {len(swc_map)}/1871 ({time.time()-t0:.1f}s)', flush=True)

    need_v661 = [(int(i), int(nodes_df.loc[i, 'r661']), int(nodes_df.loc[i, 'nuc_id']), bool(nodes_df.loc[i, 'is_pr_1871'])) for i in nodes_df['node_idx'].values if int(i) not in swc_map and int(nodes_df.loc[i, 'r661']) > 0]
    def dl_v661(item):
        nidx, r6, nid, ktr = item
        url = f'https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/minnie65/skeletons/v661/skeletons/{r6}_{nid}.swc'
        rr = sess.get(url, timeout=30)
        if rr.status_code != 200:
            return (nidx, None)
        return (nidx, parse_swc_fast(r6, rr.text, keep_tree=ktr))

    with ThreadPoolExecutor(max_workers=96) as ex:
        for j, (nidx, res) in enumerate(ex.map(dl_v661, need_v661), 1):
            if res is not None:
                swc_map[nidx] = res
            if j % 2500 == 0 or j == len(need_v661):
                print(f'  v661 SWC progress: {j}/{len(need_v661)} | total_swc={len(swc_map)} ({time.time()-t0:.1f}s)', flush=True)

    target_sids = set(syn_df['syn_id'].values.tolist())
    r_ax = sess.get('https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/minnie65/skeletons/v661/meta/ax_proof_v661_sids.csv', timeout=30)
    ax_sids = set(pd.read_csv(io.BytesIO(r_ax.content))['id'].astype(int).tolist())
    mesh_nucs = ax_sids.union(set(pr_sub['nuc_id'].astype(int).tolist()))
    mesh_tasks = [(nid, int(nuc_to_r661[nid])) for nid in mesh_nucs if int(nuc_to_r661.get(nid, 0)) > 0]
    print(f'[2/4] Streaming {len(mesh_tasks)} meshwork .h5 files...', flush=True)

    def fetch_mesh(item):
        nid, r6 = item
        url = f'https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/minnie65/skeletons/v661/meshworks/{r6}_{nid}.h5'
        try:
            rr = sess.get(url, timeout=45)
            if rr.status_code != 200:
                return []
            out_c = []
            with h5py.File(io.BytesIO(rr.content), 'r') as hf:
                for grp in ('annotations/pre_syn/data', 'annotations/post_syn/data'):
                    if grp in hf:
                        raw = bytes(hf[grp][()])
                        if len(raw) > 4:
                            dq = orjson.loads(raw)
                            ids_d = dq.get('id', {})
                            if ids_d:
                                p1_d = dq['pre_pt_position']
                                p2_d = dq['post_pt_position']
                                pc_d = dq['ctr_pt_position']
                                for k, sid_v in ids_d.items():
                                    sid_i = int(sid_v)
                                    if sid_i in target_sids:
                                        p1, p2, pc = p1_d[k], p2_d[k], pc_d[k]
                                        out_c.append((sid_i, p1[0]*0.004, p1[1]*0.004, p1[2]*0.040, p2[0]*0.004, p2[1]*0.004, p2[2]*0.040, pc[0]*0.004, pc[1]*0.004, pc[2]*0.040))
            return out_c
        except Exception:
            return []

    syn_coords = {}
    with ThreadPoolExecutor(max_workers=64) as ex:
        for j, clist in enumerate(ex.map(fetch_mesh, mesh_tasks), 1):
            for c in clist:
                syn_coords[c[0]] = c[1:]
            if j % 400 == 0 or j == len(mesh_tasks):
                print(f'  Meshwork progress: {j}/{len(mesh_tasks)} | matched_syn={len(syn_coords)}/{len(target_sids)} ({time.time()-t0:.1f}s)', flush=True)

    print('[3/4] Snapping synapses onto 3D skeletons...', flush=True)
    ax_trees, de_trees = {}, {}
    for nidx, sp in swc_map.items():
        nt = sp['ntype']
        pos = sp['pos_um']
        if nidx < len(pr_sub):
            ai = np.where(nt == 2)[0]
            if len(ai) > 0:
                ax_trees[nidx] = (cKDTree(pos[ai]), ai)
        di = np.where(nt != 2)[0]
        if len(di) > 0:
            de_trees[nidx] = (cKDTree(pos[di]), di)

    nsyn = len(syn_df)
    has_3d = np.zeros(nsyn, dtype=bool)
    pre_pts = np.full((nsyn, 3), np.nan, dtype=np.float32)
    post_pts = np.full((nsyn, 3), np.nan, dtype=np.float32)
    ctr_pts = np.full((nsyn, 3), np.nan, dtype=np.float32)
    sids_v = syn_df['syn_id'].values
    for i in range(nsyn):
        sc = syn_coords.get(int(sids_v[i]))
        if sc is not None:
            has_3d[i] = True
            pre_pts[i] = sc[0:3]
            post_pts[i] = sc[3:6]
            ctr_pts[i] = sc[6:9]

    L_ax = np.full(nsyn, np.nan, dtype=np.float32)
    I_ax = np.full(nsyn, np.nan, dtype=np.float32)
    r_loc_ax = np.full(nsyn, np.nan, dtype=np.float32)
    r_path_ax = np.full(nsyn, np.nan, dtype=np.float32)
    snap_ax = np.full(nsyn, np.nan, dtype=np.float32)
    u_sidx = np.full(nsyn, -1, dtype=np.int32)

    L_de = np.full(nsyn, np.nan, dtype=np.float32)
    I_de = np.full(nsyn, np.nan, dtype=np.float32)
    r_loc_de = np.full(nsyn, np.nan, dtype=np.float32)
    r_path_de = np.full(nsyn, np.nan, dtype=np.float32)
    snap_de = np.full(nsyn, np.nan, dtype=np.float32)
    v_sidx = np.full(nsyn, -1, dtype=np.int32)
    v_comp = np.full(nsyn, -1, dtype=np.int8)

    u_arr = syn_df['u_idx'].values
    v_arr = syn_df['v_idx'].values
    for uid, idxs in pd.Series(np.arange(nsyn)).groupby(u_arr):
        iv = idxs.values
        m = has_3d[iv]
        if not m.any() or int(uid) not in ax_trees:
            continue
        vi = iv[m]
        tr, mp = ax_trees[int(uid)]
        dists, locs = tr.query(pre_pts[vi])
        sn = mp[locs]
        sp = swc_map[int(uid)]
        snap_ax[vi] = dists.astype(np.float32)
        u_sidx[vi] = sn
        L_ax[vi] = sp['plen'][sn]
        I_ax[vi] = sp['inv_sr'][sn]
        r_loc_ax[vi] = sp['rad_um'][sn]
        r_path_ax[vi] = sp['mrad'][sn]

    for vid, idxs in pd.Series(np.arange(nsyn)).groupby(v_arr):
        iv = idxs.values
        m = has_3d[iv]
        if not m.any() or int(vid) not in de_trees:
            continue
        vi = iv[m]
        tr, mp = de_trees[int(vid)]
        dists, locs = tr.query(post_pts[vi])
        sn = mp[locs]
        sp = swc_map[int(vid)]
        snap_de[vi] = dists.astype(np.float32)
        v_sidx[vi] = sn
        L_de[vi] = sp['plen'][sn]
        I_de[vi] = sp['inv_sr'][sn]
        r_loc_de[vi] = sp['rad_um'][sn]
        r_path_de[vi] = sp['mrad'][sn]
        v_comp[vi] = sp['ntype'][sn]

    soma_xyz = nodes_df[['x_nm', 'y_nm', 'z_nm']].values * 0.001
    syn_df['d_soma_um'] = np.linalg.norm(soma_xyz[u_arr] - soma_xyz[v_arr], axis=1).astype(np.float32)
    syn_df['d_euclid_pre_um'] = np.linalg.norm(ctr_pts - soma_xyz[u_arr], axis=1).astype(np.float32)
    syn_df['d_euclid_post_um'] = np.linalg.norm(ctr_pts - soma_xyz[v_arr], axis=1).astype(np.float32)
    syn_df['has_3d'] = has_3d
    syn_df['cx_um'] = ctr_pts[:, 0]
    syn_df['cy_um'] = ctr_pts[:, 1]
    syn_df['cz_um'] = ctr_pts[:, 2]
    syn_df['u_sidx'] = u_sidx
    syn_df['v_sidx'] = v_sidx
    syn_df['snap_axon_um'] = snap_ax
    syn_df['snap_dend_um'] = snap_de
    syn_df['L_axon_um'] = L_ax
    syn_df['I_axon'] = I_ax
    syn_df['r_local_axon_um'] = r_loc_ax
    syn_df['r_path_axon_um'] = r_path_ax
    syn_df['L_dend_um'] = L_de
    syn_df['I_dend'] = I_de
    syn_df['r_local_dend_um'] = r_loc_de
    syn_df['r_path_dend_um'] = r_path_de
    syn_df['v_comp'] = v_comp

    nodes_df.to_parquet(os.path.join(DATA_DIR, 'nodes_v_all.parquet'), index=False)
    syn_df.to_parquet(os.path.join(DATA_DIR, 'synapses_3d_all.parquet'), index=False)
    pr_trees_only = {k: {'parent': v['parent'], 'plen': v['plen']} for k, v in swc_map.items() if 'parent' in v}
    with open(os.path.join(DATA_DIR, 'swc_trees_pr1871.pkl'), 'wb') as f:
        pickle.dump(pr_trees_only, f, protocol=pickle.HIGHEST_PROTOCOL)

    clean_all = has_3d & (snap_ax <= 5.0) & (snap_de <= 5.0) & np.isfinite(L_ax) & np.isfinite(L_de)
    clean_pr = clean_all & syn_df['v_in_pr1871'].values
    print(f'[4/4] STEP 2 FAST COMPLETE in {time.time()-t0:.1f}s!', flush=True)
    print(f'  Clean <=5um synapses in Cohort I (pr_1871 -> pr_1871): {clean_pr.sum()}/{syn_df["v_in_pr1871"].sum()}', flush=True)
    print(f'  Clean <=5um synapses in Cohort II (pr_1871 -> V_all): {clean_all.sum()}/{nsyn}', flush=True)

if __name__ == '__main__':
    main()
