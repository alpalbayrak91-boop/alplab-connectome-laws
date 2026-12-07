import pyarrow as pa, pyarrow.ipc as ipc, pyarrow.compute as pc, json
D='/var/tmp/frontier_pilot_wave10_data/'
out={}
for ds, fn, c in [('banc','banc_888_edgelist.feather','count'),('mcns','mcns_v09_weights.feather','weight')]:
    tot=0; tot5=0; n5=0
    with pa.memory_map(D+fn) as s:
        r=ipc.open_file(s)
        for b in range(r.num_record_batches):
            w=pc.cast(r.get_batch(b).column(c), pa.int64())
            tot+=pc.sum(w).as_py() or 0; m=pc.greater_equal(w,5); w5=pc.filter(w,m); tot5+=pc.sum(w5).as_py() or 0; n5+=len(w5)
    out[ds]={'total_synapses':tot,'synapses_in_edges_ge5':tot5,'edges_ge5':n5}
json.dump(out,open('synapse_totals.json','w'),indent=1); print(out)
