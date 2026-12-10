"""Step 1: pull the ellipsoid-body (EB) sub-network out of four public Drosophila connectomes.

For each dataset we keep every connection whose presynaptic OR postsynaptic neuron belongs to the
set S of ring neurons (ER*, ExR*) and EB columnar neurons (EL, EPG, EPGt, PEG, PEN_a, PEN_b).
Because all rows touching S are kept, the total input and total output of every neuron in S can be
recomputed exactly from the extract. Raw tables are streamed batch by batch; nothing is thresholded.

Usage: python -I extract.py <dataset> <out_dir>      dataset in {flywire, malecns, banc, hemibrain}
"""
import re, sys, json, os
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.ipc as ipc, pyarrow.compute as pc

FW_EDGES = '/var/tmp/dimorphic_aday2/proofread_connections_783.feather'
FW_ANNOT = '/var/tmp/dimorphic_aday2/annotations_783.tsv'
MC_EDGES = '/var/tmp/frontier_pilot_wave10_data/mcns_v09_weights.feather'
MC_ANNOT = '/var/tmp/frontier_pilot_wave10_data/mcns_v09_annot.feather'
MC_NT = '/var/tmp/frontier_pilot_wave10_data/mcns_v09_nt.feather'
BA_EDGES = '/var/tmp/frontier_pilot_wave10_data/banc_888_edgelist.feather'
BA_META = '/var/tmp/frontier_pilot_wave10_data/banc_888_meta.feather'
HB_DIR = '/var/tmp/paper1_v3_data/hemibrain/exported-traced-adjacencies-v1.2'

COLUMNAR = ['EL', 'EPG', 'EPGt', 'PEG', 'PEN_a', 'PEN_b']


def coarse(t):
    """Harmonise type names across datasets (ER3a_a -> ER3a, 'ER3a_a,ER3a_d' -> ER3a, ExR2_1 -> ExR2, PEN_a(PEN1) -> PEN_a)."""
    if not isinstance(t, str) or not t:
        return ''
    t = t.split(',')[0].strip()
    m = re.match(r'^(ER\d[a-z]?)(_[a-z])?$', t)
    if m:
        return m.group(1)
    m = re.match(r'^(ExR\d)(_\d)?$', t)
    if m:
        return m.group(1)
    m = re.match(r'^(PEN_[ab])\(PEN\d\)$', t)
    if m:
        return m.group(1)
    return t


def in_S(c):
    return bool(re.match(r'^(ER\d[a-z]?|ExR\d)$', c)) or c in COLUMNAR


def nodes_flywire():
    a = pd.read_csv(FW_ANNOT, sep='\t', low_memory=False,
                    usecols=['root_id', 'cell_type', 'hemibrain_type', 'side', 'top_nt', 'known_nt', 'known_nt_source', 'super_class'])
    a = a.drop_duplicates('root_id')
    raw = a.cell_type.where(a.cell_type.notna(), a.hemibrain_type)
    return pd.DataFrame({'id': a.root_id.astype('int64'), 'type_raw': raw.fillna(''), 'alt_type': a.hemibrain_type.fillna(''),
                         'side': a.side.fillna('').str[:1].str.upper(), 'nt_pred': a.top_nt.fillna(''),
                         'nt_known': a.known_nt.fillna(''), 'nt_known_source': a.known_nt_source.fillna('')})


def nodes_malecns():
    a = pa.ipc.open_file(pa.memory_map(MC_ANNOT)).read_all().select(['bodyId', 'type', 'flywireType', 'hemibrainType', 'somaSide', 'rootSide']).to_pandas()
    nt = pa.ipc.open_file(pa.memory_map(MC_NT)).read_all().select(['body', 'predicted_nt', 'consensus_nt', 'ground_truth']).to_pandas()
    a['bodyId'] = a.bodyId.astype('int64')
    a = a.merge(nt, left_on='bodyId', right_on='body', how='left').drop_duplicates('bodyId')
    side = a.somaSide.where(a.somaSide.notna(), a.rootSide).fillna('')
    return pd.DataFrame({'id': a.bodyId, 'type_raw': a.type.fillna(''), 'alt_type': a.flywireType.fillna(''), 'side': side.str[:1].str.upper(),
                         'nt_pred': a.predicted_nt.fillna(''), 'nt_known': a.ground_truth.fillna(''), 'nt_known_source': a.consensus_nt.fillna('')})


def nodes_banc():
    b = pa.ipc.open_file(pa.memory_map(BA_META)).read_all().select(
        ['banc_888_id', 'cell_type', 'fafb_cell_type', 'side', 'neurotransmitter_predicted', 'neurotransmitter_verified']).to_pandas()
    b = b.drop_duplicates('banc_888_id')
    return pd.DataFrame({'id': b.banc_888_id.astype('int64'), 'type_raw': b.cell_type.fillna(''), 'alt_type': b.fafb_cell_type.fillna(''),
                         'side': b.side.fillna('').str[:1].str.upper(), 'nt_pred': b.neurotransmitter_predicted.fillna(''),
                         'nt_known': b.neurotransmitter_verified.fillna(''), 'nt_known_source': ''})


def nodes_hemibrain():
    n = pd.read_csv(os.path.join(HB_DIR, 'traced-neurons.csv'))
    side = n.instance.fillna('').str.extract(r'_([LR])(?:\d*|_.*)?$')[0].fillna('')
    return pd.DataFrame({'id': n.bodyId.astype('int64'), 'type_raw': n.type.fillna(''), 'alt_type': '', 'side': side,
                         'nt_pred': '', 'nt_known': '', 'nt_known_source': ''})


def stream_feather(path, pre, post, w, S_ids, roi=None, cast_int=False):
    rd = ipc.open_file(pa.memory_map(path))
    vs = pa.array(S_ids.astype(str)) if cast_int else pa.array(S_ids)
    cols = [pre, post, w] + ([roi] if roi else [])
    out = []; nrow = 0; nsyn = 0; wmin = None
    for i in range(rd.num_record_batches):
        b = rd.get_batch(i).select(cols)
        nrow += b.num_rows
        nsyn += pc.sum(b.column(w)).as_py() or 0
        m = pc.min(b.column(w)).as_py()
        wmin = m if wmin is None else min(wmin, m)
        mask = pc.or_(pc.is_in(b.column(pre), value_set=vs), pc.is_in(b.column(post), value_set=vs))
        f = b.filter(mask)
        if f.num_rows:
            d = f.to_pandas()
            if cast_int:
                d[pre] = d[pre].astype('int64'); d[post] = d[post].astype('int64')
            out.append(d)
    d = pd.concat(out, ignore_index=True)
    d = d.rename(columns={pre: 'pre', post: 'post', w: 'w', **({roi: 'roi'} if roi else {})})
    return d, {'rows_streamed': int(nrow), 'synapses_streamed': int(nsyn), 'min_row_weight': int(wmin)}


def main(ds, out_dir):
    nodes = {'flywire': nodes_flywire, 'malecns': nodes_malecns, 'banc': nodes_banc, 'hemibrain': nodes_hemibrain}[ds]()
    nodes['type'] = nodes.type_raw.map(coarse)
    nodes['alt'] = nodes.alt_type.map(coarse)
    S = nodes[nodes.type.map(in_S)]
    S_ids = S.id.to_numpy()
    if ds == 'flywire':
        e, info = stream_feather(FW_EDGES, 'pre_pt_root_id', 'post_pt_root_id', 'syn_count', S_ids, roi='neuropil')
    elif ds == 'malecns':
        e, info = stream_feather(MC_EDGES, 'body_pre', 'body_post', 'weight', S_ids)
    elif ds == 'banc':
        e, info = stream_feather(BA_EDGES, 'pre', 'post', 'count', S_ids, cast_int=True)
    else:
        tot = pd.read_csv(os.path.join(HB_DIR, 'traced-total-connections.csv')).rename(columns={'bodyId_pre': 'pre', 'bodyId_post': 'post', 'weight': 'w'})
        info = {'rows_streamed': int(len(tot)), 'synapses_streamed': int(tot.w.sum()), 'min_row_weight': int(tot.w.min())}
        keep = tot.pre.isin(S_ids) | tot.post.isin(S_ids)
        e = tot[keep].copy(); e['roi'] = '*'
        del tot
        r = pd.read_csv(os.path.join(HB_DIR, 'traced-roi-connections.csv')).rename(columns={'bodyId_pre': 'pre', 'bodyId_post': 'post', 'weight': 'w'})
        r = r[(r.roi == 'EB') & (r.pre.isin(S_ids) | r.post.isin(S_ids))]
        e = pd.concat([e, r], ignore_index=True)   # roi '*' = all synapses of the pair; roi 'EB' = the subset inside EB
    e = e[e.pre != e.post]                       # drop autapses
    if 'roi' not in e.columns:
        e['roi'] = '*'
    e = e.groupby(['pre', 'post', 'roi'], as_index=False).w.sum()
    used = np.union1d(e.pre.unique(), e.post.unique())
    nodes = nodes[nodes.id.isin(used) | nodes.id.isin(S_ids)].reset_index(drop=True)
    info.update({'dataset': ds, 'n_S': int(len(S)), 'rows_kept': int(len(e)), 'synapses_kept': int(e.w.sum())})
    e.to_parquet(os.path.join(out_dir, f'edges_{ds}.parquet'), index=False)
    nodes.to_parquet(os.path.join(out_dir, f'nodes_{ds}.parquet'), index=False)
    json.dump(info, open(os.path.join(out_dir, f'extract_{ds}.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
