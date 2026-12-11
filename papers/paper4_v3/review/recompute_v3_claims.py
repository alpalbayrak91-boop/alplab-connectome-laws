#!/usr/bin/env python3
"""Referee re-derivation of the new quantitative claims of Paper 4 v3.

Written from scratch for the review (no imports from the analysis pipelines).
Implementation style deliberately differs from the pipeline: all path sums are done
with pandas group-by/merge on edge tables instead of sparse-matrix products.

Inputs
  --extracted DIR   intermediate parquet tables written by the extraction step
                    (nodes with per-compartment input totals; compartment edges among
                    the relevant classes).  Raw split tables are no longer on disk, so
                    claims based on them are checked against this intermediate layer.
  --banc-split-v2 F raw BANC v888 compartment edge list built from the v2 synapse set
                    (Harvard Dataverse doi:10.7910/DVN/7WTH1N), downloaded for the review.
  --raw DIR         raw unsplit tables used by version 2 (BANC v888 simple v2 edge list,
                    BANC metadata, MaleCNS annotation / NT / weights tables).
Outputs: JSON with every recomputed quantity (path given by --out).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
from scipy import stats

AXON, DEND, PDEND, PNEUR, SOMA, UNK = 0, 1, 2, 3, 4, 5
LABEL_CODE = {"axon": AXON, "dendrite": DEND, "primary_dendrite": PDEND, "primary.dendrite": PDEND,
              "primary_neurite": PNEUR, "primary.neurite": PNEUR, "soma": SOMA, "unknown": UNK}


def clean(arr, extra=()):
    s = pd.Series(arr).astype(object).where(pd.notna(arr), "").astype(str).str.strip()
    bad = {"", "nan", "None", "NA", "<NA>"} | set(extra)
    return np.where(s.isin(bad), "", s.to_numpy())


# ----------------------------------------------------------------------------- edge tables
def weights(edges, den, th):
    """Aggregate (u,v) counts, keep pairs with summed count >= th, divide by den[v]."""
    g = edges.groupby(["u", "v"], sort=False)["w"].sum().reset_index()
    g = g[g["w"] >= th].copy()
    g["a"] = g["w"].to_numpy(dtype=float) / np.maximum(den[g["v"].to_numpy()], 1)
    return g[["u", "v", "a"]]


def relay_drive(W1, src_mask, relay_mask):
    e = W1[src_mask[W1["u"].to_numpy()] & relay_mask[W1["v"].to_numpy()]]
    return e.groupby("v")["a"].sum()          # Series indexed by relay neuron


def two_hop(W1, W2, src_mask, gaba_mask, ach_mask, tgt_mask):
    """Per-target two-hop GABA share s2, one-hop baseline s1 (GABA share of direct relay input)."""
    relay = gaba_mask | ach_mask
    r = relay_drive(W1, src_mask, relay)
    e2 = W2[relay[W2["u"].to_numpy()] & tgt_mask[W2["v"].to_numpy()]].copy()
    e2["isg"] = gaba_mask[e2["u"].to_numpy()]
    e2["flux"] = e2["a"].to_numpy() * r.reindex(e2["u"].to_numpy()).fillna(0.0).to_numpy()
    agg = e2.groupby(["v", "isg"]).agg(flux=("flux", "sum"), base=("a", "sum")).unstack("isg", fill_value=0.0)
    fg = agg[("flux", True)] if ("flux", True) in agg else 0.0
    fa = agg[("flux", False)] if ("flux", False) in agg else 0.0
    bg = agg[("base", True)] if ("base", True) in agg else 0.0
    ba = agg[("base", False)] if ("base", False) in agg else 0.0
    df = pd.DataFrame({"fg": fg, "fa": fa, "bg": bg, "ba": ba}).fillna(0.0)
    df = df[(df.fg + df.fa > 0) & (df.bg + df.ba > 0)].copy()
    df["s2"] = df.fg / (df.fg + df.fa)
    df["s1"] = df.bg / (df.bg + df.ba)
    df["ex"] = df.s2 - df.s1
    return df


def by_group(df, labels, min_n=1):
    t = pd.DataFrame({"g": labels[df.index.to_numpy()], "s2": df.s2.to_numpy(), "s1": df.s1.to_numpy(), "ex": df.ex.to_numpy()})
    t = t[t.g != ""]
    n = t.groupby("g").size()
    keep = n[n >= min_n].index
    return t[t.g.isin(keep)].groupby("g")[["s2", "s1", "ex"]].mean()


def wil(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    return float(stats.wilcoxon(x).pvalue) if len(x) >= 5 else 1.0


def boot_ci(x, seed=11, B=4000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summ(ct):
    x = ct["ex"].to_numpy()
    return {"n_types": int(len(x)), "s2": float(ct.s2.mean()), "s1": float(ct.s1.mean()), "ex": float(x.mean()),
            "ex_median": float(np.median(x)), "ci95": boot_ci(x), "p_wilcoxon": wil(x), "frac_pos": float(np.mean(x > 0))}


def mwu_greater(a, b):
    return float(stats.mannwhitneyu(a, b, alternative="greater").pvalue)


# ----------------------------------------------------------------------------- dataset model
class DS:
    def __init__(self, name, cls, nt, gt, ct, hl, edges, tot_in, in_dend, in_axon):
        self.name, self.cls, self.nt, self.gt, self.ct, self.hl = name, cls, nt, gt, ct, hl
        self.E = edges                       # u, v, cp, cq, w
        self.tot_in, self.in_dend, self.in_axon = tot_in, in_dend, in_axon
        self.m = {k: (cls == k) for k in ["DN", "AN", "MN", "SA", "INT", "VSENS"]}
        self.dn_ach = self.m["DN"] & (nt == "acetylcholine")
        self.g_int = self.m["INT"] & (nt == "gaba")
        self.a_int = self.m["INT"] & (nt == "acetylcholine")

    def W(self, kind, th=5):
        E = self.E
        if kind == "all":
            return weights(E, self.tot_in, th)
        if kind == "axdend":
            return weights(E[(E.cp == AXON) & E.cq.isin([DEND, PDEND])], self.in_dend, th)
        if kind == "axax":
            return weights(E[(E.cp == AXON) & (E.cq == AXON)], self.in_axon, th)
        raise ValueError(kind)


def compartment_budget(d):
    E = d.E
    out = {}
    for t in ["AN", "MN", "VSENS"]:
        e = E[d.g_int[E.u.to_numpy()] & (E.cp == AXON) & d.m[t][E.v.to_numpy()]]
        tot = int(e.w.sum()); den = int(e.w[e.cq.isin([DEND, PDEND])].sum()); ax = int(e.w[e.cq == AXON].sum())
        out[t] = {"total": tot, "dendritic": den, "axonal": ax, "dend_frac_polarized": den / max(den + ax, 1),
                  "dend_frac_all": den / max(tot, 1), "axon_frac_all": ax / max(tot, 1)}
    return out


def analyse(d, with_extras=True):
    R = {"name": d.name, "counts": {k: int(v.sum()) for k, v in d.m.items()},
         "n_dn_ach": int(d.dn_ach.sum()), "n_int_gaba": int(d.g_int.sum()), "n_int_ach": int(d.a_int.sum())}
    R["compartment_budget"] = compartment_budget(d)
    W = {k: d.W(k, 5) for k in ["all", "axdend", "axax"]}
    an, mn = d.m["AN"], d.m["MN"]
    res = {}
    res["unsplit_sum_AN"] = two_hop(W["all"], W["all"], d.dn_ach, d.g_int, d.a_int, an)
    res["unsplit_sum_MN"] = two_hop(W["all"], W["all"], d.dn_ach, d.g_int, d.a_int, mn)
    res["axdend_AN"] = two_hop(W["all"], W["axdend"], d.dn_ach, d.g_int, d.a_int, an)
    res["axdend_MN"] = two_hop(W["all"], W["axdend"], d.dn_ach, d.g_int, d.a_int, mn)
    res["axax_AN"] = two_hop(W["all"], W["axax"], d.dn_ach, d.g_int, d.a_int, an)
    ct = {k: by_group(v, d.ct) for k, v in res.items()}
    R["celltype"] = {k: summ(v) for k, v in ct.items()}
    R["pooled_unsplit_sum"] = {t: float(res[f"unsplit_sum_{t}"].fg.sum() / (res[f"unsplit_sum_{t}"].fg + res[f"unsplit_sum_{t}"].fa).sum()) for t in ["AN", "MN"]}
    R["neuron_mean_ex_unsplit_sum"] = {t: float(res[f"unsplit_sum_{t}"].ex.mean()) for t in ["AN", "MN"]}
    R["AN_gt_MN_p"] = {"unsplit_sum_th5": mwu_greater(ct["unsplit_sum_AN"].ex, ct["unsplit_sum_MN"].ex),
                       "axdend_th5": mwu_greater(ct["axdend_AN"].ex, ct["axdend_MN"].ex)}
    shared = ct["axdend_AN"].index.intersection(ct["axax_AN"].index)
    dd = ct["axdend_AN"].loc[shared, "ex"].to_numpy(); aa = ct["axax_AN"].loc[shared, "ex"].to_numpy()
    R["dual_innervated"] = {"n": int(len(shared)), "dend_ex": float(dd.mean()), "axon_ex": float(aa.mean()),
                            "dend_s1": float(ct["axdend_AN"].loc[shared, "s1"].mean()), "axon_s1": float(ct["axax_AN"].loc[shared, "s1"].mean()),
                            "p_paired": wil(dd - aa)}
    # threshold 10 on the compartment matrices (step 1 and step 2 both at 10, as in the pipeline)
    W10a, W10d = d.W("all", 10), d.W("axdend", 10)
    a10 = by_group(two_hop(W10a, W10d, d.dn_ach, d.g_int, d.a_int, an), d.ct)
    m10 = by_group(two_hop(W10a, W10d, d.dn_ach, d.g_int, d.a_int, mn), d.ct)
    u10a = by_group(two_hop(W10a, W10a, d.dn_ach, d.g_int, d.a_int, an), d.ct)
    u10m = by_group(two_hop(W10a, W10a, d.dn_ach, d.g_int, d.a_int, mn), d.ct)
    R["th10"] = {"axdend_AN": summ(a10), "axdend_MN": summ(m10), "unsplit_sum_AN": summ(u10a), "unsplit_sum_MN": summ(u10m),
                 "AN_gt_MN_p_axdend": mwu_greater(a10.ex, m10.ex), "AN_gt_MN_p_unsplit_sum": mwu_greater(u10a.ex, u10m.ex)}
    R["_ct"] = ct
    if not with_extras:
        return R
    # hemilineage clades (unsplit-sum, th 5), clades with >= 3 analysed neurons
    hl_an = by_group(res["unsplit_sum_AN"], d.hl, min_n=3)
    hl_mn = by_group(res["unsplit_sum_MN"], d.hl, min_n=3)
    R["hemilineage"] = {"AN": summ(hl_an), "MN": summ(hl_mn), "AN_gt_MN_p": mwu_greater(hl_an.ex, hl_mn.ex),
                        "AN_cells_with_hl": int((d.hl[res["unsplit_sum_AN"].index.to_numpy()] != "").sum()),
                        "AN_cells_analysed": int(len(res["unsplit_sum_AN"])),
                        "per_clade": {k: float(v) for k, v in hl_an.ex.items()},
                        "per_clade_n": {k: int(v) for k, v in pd.Series(d.hl[res["unsplit_sum_AN"].index.to_numpy()]).value_counts().items() if k in hl_an.index}}
    # "ground-truth" (literature / lineage-assigned) neurotransmitter relays
    g_gt = d.m["INT"] & (d.gt == "gaba"); a_gt = d.m["INT"] & (d.gt == "acetylcholine")
    int_with_gt = d.m["INT"] & (d.gt != "")
    agree = (d.gt[int_with_gt] == d.nt[int_with_gt])
    R["ground_truth"] = {"n_int": int(d.m["INT"].sum()), "n_int_with_label": int(int_with_gt.sum()),
                         "frac_int_with_label": float(int_with_gt.sum() / d.m["INT"].sum()),
                         "n_gaba": int(g_gt.sum()), "n_ach": int(a_gt.sum()),
                         "frac_label_equals_prediction": float(agree.mean()),
                         "n_gaba_gt_pred_not_gaba": int((g_gt & (d.nt != "gaba")).sum()),
                         "n_ach_gt_pred_not_ach": int((a_gt & (d.nt != "acetylcholine")).sum()),
                         "n_pred_gaba_or_ach_without_label": int(((d.g_int | d.a_int) & ~int_with_gt).sum())}
    ctg = by_group(two_hop(W["all"], W["all"], d.dn_ach, g_gt, a_gt, an), d.ct)
    ctgm = by_group(two_hop(W["all"], W["all"], d.dn_ach, g_gt, a_gt, mn), d.ct)
    R["ground_truth"]["AN"] = summ(ctg); R["ground_truth"]["MN"] = summ(ctgm)
    # three-hop signed motifs (unsplit-sum, th 5)
    R["three_hop"] = {t: three_hop(d, W["all"], d.m[t], ct[f"unsplit_sum_{t}"]) for t in ["AN", "MN"]}
    R["_res"] = res
    return R


def three_hop(d, A, tgt_mask, ct2):
    relay = d.g_int | d.a_int
    isg = d.g_int
    r = relay_drive(A, d.dn_ach, relay)                         # DN_ACh -> INT1
    ii = A[relay[A.u.to_numpy()] & relay[A.v.to_numpy()]].copy()   # INT1 -> INT2
    ii["g1"] = isg[ii.u.to_numpy()]; ii["g2"] = isg[ii.v.to_numpy()]
    ii["x"] = ii.a.to_numpy() * r.reindex(ii.u.to_numpy()).fillna(0.0).to_numpy()
    ii["xb"] = ii.a.to_numpy()                                    # uniform first-hop drive (baseline)
    x = ii.groupby(["v", "g1"])[["x", "xb"]].sum().reset_index()   # per INT2, by INT1 sign
    last = A[relay[A.u.to_numpy()] & tgt_mask[A.v.to_numpy()]][["u", "v", "a"]].rename(columns={"u": "j", "v": "t"})
    m = last.merge(x.rename(columns={"v": "j"}), on="j")
    m["g2"] = isg[m.j.to_numpy()]
    m["F"] = m.a * m.x; m["Fb"] = m.a * m.xb
    m["motif"] = np.where(m.g1, "G", "C") + np.where(m.g2, "G", "C")
    F = m.pivot_table(index="t", columns="motif", values="F", aggfunc="sum", fill_value=0.0)
    Fb = m.pivot_table(index="t", columns="motif", values="Fb", aggfunc="sum", fill_value=0.0)
    for k in ["CC", "CG", "GC", "GG"]:
        F[k] = F.get(k, 0.0); Fb[k] = Fb.get(k, 0.0)
    tot = F[["CC", "CG", "GC", "GG"]].sum(1); btot = Fb[["CC", "CG", "GC", "GG"]].sum(1)
    ok = (tot > 0) & (btot > 0)
    F, Fb, tot, btot = F[ok], Fb[ok], tot[ok], btot[ok]
    e_net = (F.CG + F.GC) / tot - (Fb.CG + Fb.GC) / btot
    e_last = (F.CG + F.GG) / tot - (Fb.CG + Fb.GG) / btot
    t = pd.DataFrame({"g": d.ct[F.index.to_numpy()], "e_net": e_net.to_numpy(), "e_last": e_last.to_numpy()})
    t = t[t.g != ""].groupby("g").mean()
    S = F[["CC", "CG", "GC", "GG"]].sum(0); S = S / S.sum()
    shared = ct2.index.intersection(t.index)
    return {"pooled_motif_share": {k: float(v) for k, v in S.items()}, "n_types": int(len(t)),
            "e_net_mean": float(t.e_net.mean()), "e_net_p": wil(t.e_net), "e_net_ci95": boot_ci(t.e_net.to_numpy()),
            "e_lasthop_gaba_mean": float(t.e_last.mean()), "e_lasthop_gaba_p": wil(t.e_last),
            "e_lasthop_gaba_ci95": boot_ci(t.e_last.to_numpy()),
            "two_hop_ex_on_shared": float(ct2.loc[shared, "ex"].mean()), "n_shared": int(len(shared))}


# ----------------------------------------------------------------------------- loaders
def load_extracted(xdir):
    out = {}
    bn = pd.read_parquet(xdir / "banc_nodes.parquet")
    be = pd.read_parquet(xdir / "banc_compartment_edges.parquet").rename(columns={"pre_comp": "cp", "post_comp": "cq", "count": "w"})
    out["BANC_split_v3"] = (banc_classes(bn), bn, be)
    mn = pd.read_parquet(xdir / "mcns_nodes.parquet")
    me = pd.read_parquet(xdir / "mcns_compartment_edges.parquet").rename(columns={"pre_comp": "cp", "post_comp": "cq", "count": "w"})
    out["MaleCNS"] = (mcns_classes(mn), mn, me)
    return out


def banc_classes(nodes):
    sc = clean(nodes["super_class"].to_numpy()); reg = clean(nodes["region"].to_numpy())
    cls = np.full(len(nodes), "OTHER", dtype=object)
    for k, v in {"descending": "DN", "ascending": "AN", "motor": "MN", "sensory_ascending": "SA",
                 "ventral_nerve_cord_intrinsic": "INT"}.items():
        cls[sc == k] = v
    cls[(sc == "sensory") & (reg == "ventral_nerve_cord")] = "VSENS"
    return cls


def mcns_classes(nodes, unified=False):
    if unified:
        sc = clean(nodes["super_class"].to_numpy()); reg = clean(nodes["region"].to_numpy())
        cls = np.full(len(nodes), "OTHER", dtype=object)
        for k, v in {"descending": "DN", "ascending": "AN", "motor": "MN", "sensory_ascending": "SA",
                     "ventral_nerve_cord_intrinsic": "INT"}.items():
            cls[sc == k] = v
        cls[(sc == "sensory") & (reg == "ventral_nerve_cord")] = "VSENS"
        return cls
    sc = clean(nodes["superclass"].to_numpy())
    cls = np.full(len(nodes), "OTHER", dtype=object)
    for k, v in {"descending_neuron": "DN", "ascending_neuron": "AN", "vnc_motor": "MN", "sensory_ascending": "SA",
                 "vnc_intrinsic": "INT", "vnc_sensory": "VSENS"}.items():
        cls[sc == k] = v
    return cls


def make_ds(name, cls, nodes, edges, which):
    if which == "banc":
        nt = clean(nodes["neurotransmitter_predicted"].to_numpy()); nt = np.char.lower(nt.astype(str))
        gt = clean(nodes["neurotransmitter_verified"].to_numpy()); gt = np.char.lower(gt.astype(str))
        ct = clean(nodes["cell_type"].to_numpy()); hl = clean(nodes["hemilineage"].to_numpy(), ("unknown", "0"))
    else:
        cons = nodes["consensus_nt"].where(nodes["consensus_nt"].notna(), nodes["neurotransmitter_predicted"])
        nt = np.char.lower(clean(cons.to_numpy()).astype(str))
        gt = np.char.lower(clean(nodes["ground_truth"].to_numpy()).astype(str))
        ctv = nodes["type"].where(nodes["type"].notna(), nodes["cell_type"]); ct = clean(ctv.to_numpy())
        hlv = nodes["trumanHl"].where(nodes["trumanHl"].notna(), nodes["hemilineage"]); hl = clean(hlv.to_numpy(), ("unknown", "0"))
    tot_in = nodes["tot_in"].to_numpy(np.int64)
    in_dend = (nodes["in_dendrite"] + nodes["in_primary_dendrite"]).to_numpy(np.int64)
    in_axon = nodes["in_axon"].to_numpy(np.int64)
    return DS(name, cls, nt, gt, ct, hl, edges, tot_in, in_dend, in_axon)


def load_banc_split_v2(path, nodes, cls):
    """Raw BANC split v2 -> (edges among relevant classes, tot_in, in_dend, in_axon) computed here."""
    ids = nodes["node_id"].to_numpy(np.int64); order = np.argsort(ids); sid = ids[order]; N = len(ids)
    src_ok = np.isin(cls, ["DN", "SA", "VSENS", "INT"]); tgt_ok = np.isin(cls, ["INT", "AN", "MN", "VSENS"])
    tot = np.zeros(N); ind = np.zeros(N); inax = np.zeros(N); keep = []
    pair_sum_check = []
    rdr = ipc.open_file(pa.memory_map(str(path)))
    for b in range(rdr.num_record_batches):
        bt = rdr.get_batch(b)
        pre = pc.cast(bt.column("pre"), pa.int64()).to_numpy(zero_copy_only=False)
        post = pc.cast(bt.column("post"), pa.int64()).to_numpy(zero_copy_only=False)
        w = bt.column("count").to_numpy(zero_copy_only=False).astype(np.int64)
        pl = pd.Series(bt.column("pre_label").to_pylist()).map(LABEL_CODE).fillna(UNK).astype(np.int8).to_numpy()
        ql = pd.Series(bt.column("post_label").to_pylist()).map(LABEL_CODE).fillna(UNK).astype(np.int8).to_numpy()
        ip = np.searchsorted(sid, pre); iq = np.searchsorted(sid, post)
        ok = (ip < N) & (iq < N)
        ok &= (sid[np.minimum(ip, N - 1)] == pre) & (sid[np.minimum(iq, N - 1)] == post) & (pre != post)
        u = order[ip[ok]]; v = order[iq[ok]]; w = w[ok]; pl = pl[ok]; ql = ql[ok]
        tot += np.bincount(v, weights=w, minlength=N)
        ind += np.bincount(v[(ql == DEND) | (ql == PDEND)], weights=w[(ql == DEND) | (ql == PDEND)], minlength=N)
        inax += np.bincount(v[ql == AXON], weights=w[ql == AXON], minlength=N)
        r = src_ok[u] & tgt_ok[v]
        keep.append(pd.DataFrame({"u": u[r].astype(np.int32), "v": v[r].astype(np.int32), "cp": pl[r], "cq": ql[r], "w": w[r].astype(np.int32)}))
    E = pd.concat(keep, ignore_index=True)
    return E, tot, ind, inax


def banc_simple_v2_pairs(path, nodes, cls):
    """Raw BANC simple v2 (the table used by version 2) restricted to relevant class pairs, plus tot_in."""
    ids = nodes["node_id"].to_numpy(np.int64); order = np.argsort(ids); sid = ids[order]; N = len(ids)
    src_ok = np.isin(cls, ["DN", "SA", "VSENS", "INT"]); tgt_ok = np.isin(cls, ["INT", "AN", "MN", "VSENS"])
    tot = np.zeros(N); keep = []
    rdr = ipc.open_file(pa.memory_map(str(path)))
    for b in range(rdr.num_record_batches):
        bt = rdr.get_batch(b)
        pre = pc.cast(bt.column("pre"), pa.int64()).to_numpy(zero_copy_only=False)
        post = pc.cast(bt.column("post"), pa.int64()).to_numpy(zero_copy_only=False)
        w = bt.column("count").to_numpy(zero_copy_only=False).astype(np.int64)
        ip = np.searchsorted(sid, pre); iq = np.searchsorted(sid, post)
        ok = (ip < N) & (iq < N)
        ok &= (sid[np.minimum(ip, N - 1)] == pre) & (sid[np.minimum(iq, N - 1)] == post) & (pre != post)
        u = order[ip[ok]]; v = order[iq[ok]]; w = w[ok]
        tot += np.bincount(v, weights=w, minlength=N)
        r = src_ok[u] & tgt_ok[v]
        keep.append(pd.DataFrame({"u": u[r], "v": v[r], "w": w[r]}))
    return pd.concat(keep, ignore_index=True), tot


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", type=Path, default=Path("/var/tmp/paper7_neck_compartment_cache/extracted"))
    ap.add_argument("--banc-split-v2", type=Path, default=Path("/var/tmp/p4v3_review_dl/banc_888_edgelist_split_v2.feather"))
    ap.add_argument("--raw", type=Path, default=Path("/var/tmp/frontier_pilot_wave10_data"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    OUT = {}

    X = load_extracted(args.extracted)
    # ---------------- MaleCNS (intermediate layer) ----------------
    cls, nodes, edges = X["MaleCNS"]
    dm = make_ds("MaleCNS", cls, nodes, edges, "mcns")
    Rm = analyse(dm)
    # ---------------- BANC, v3 synapse snapshot (intermediate layer) ----------------
    clsb, bnodes, bedges = X["BANC_split_v3"]
    db3 = make_ds("BANC_v3syn", clsb, bnodes, bedges, "banc")
    Rb3 = analyse(db3)

    # ---------------- homologous AN types (MaleCNS unified ontology vs BANC) ----------------
    clsu = mcns_classes(nodes, unified=True)
    dmu = make_ds("MaleCNS_unified", clsu, nodes, edges, "mcns")
    Wm = dmu.W("all", 5)
    cm = by_group(two_hop(Wm, Wm, dmu.dn_ach, dmu.g_int, dmu.a_int, dmu.m["AN"]), dmu.ct)
    b_res = Rb3["_res"]["unsplit_sum_AN"]
    b_mct = clean(bnodes["malecns_cell_type"].to_numpy())
    cb = by_group(b_res, b_mct)
    shared = cm.index.intersection(cb.index)
    hom = {"n_shared": int(len(shared))}
    for k in ["s2", "s1", "ex"]:
        r = stats.spearmanr(cm.loc[shared, k], cb.loc[shared, k])
        hom[f"rho_{k}"] = float(r.statistic); hom[f"p_{k}"] = float(r.pvalue)
    # partial check: excess correlation after removing baseline differences is the replication-relevant one
    sub = pd.DataFrame({"banc_ct": clean(bnodes["cell_type"].to_numpy()), "mct": b_mct})
    sub = sub[np.isin(clsb, ["AN"]) & (sub.mct != "") & (sub.banc_ct != "")]
    per_m = sub.groupby("mct")["banc_ct"].nunique()
    per_b = sub.groupby("banc_ct")["mct"].nunique()
    hom["malecns_types_with_gt1_banc_type"] = int((per_m.loc[per_m.index.intersection(shared)] > 1).sum())
    hom["banc_types_with_gt1_malecns_type"] = int((per_b > 1).sum())
    hom["pairs"] = {"mcns_ex": cm.loc[shared, "ex"].tolist(), "banc_ex": cb.loc[shared, "ex"].tolist(),
                    "mcns_s2": cm.loc[shared, "s2"].tolist(), "banc_s2": cb.loc[shared, "s2"].tolist()}
    hom["unified_AN_count"] = int(dmu.m["AN"].sum())
    hom["unified_axdend_AN"] = summ(by_group(two_hop(Wm, dmu.W("axdend", 5), dmu.dn_ach, dmu.g_int, dmu.a_int, dmu.m["AN"]), dmu.ct))
    hom["unified_unsplit_sum_AN"] = summ(cm)
    OUT["homologs"] = hom

    # ---------------- BANC, v2 synapse snapshot from the raw split v2 table ----------------
    if args.banc_split_v2.exists():
        E2, tot2, ind2, inax2 = load_banc_split_v2(args.banc_split_v2, bnodes, clsb)
        n2 = bnodes.copy()
        n2["tot_in"] = tot2.astype(np.int64)
        n2["in_dendrite"] = ind2.astype(np.int64); n2["in_primary_dendrite"] = 0; n2["in_axon"] = inax2.astype(np.int64)
        db2 = make_ds("BANC_v2syn", clsb, n2, E2, "banc")
        Rb2 = analyse(db2, with_extras=False)
        # cross-check: split v2 summed per pair vs the simple v2 table used by version 2
        P2 = E2.groupby(["u", "v"])["w"].sum()
        S2, tot_simple = banc_simple_v2_pairs(args.raw / "banc_888_edgelist.feather", bnodes, clsb)
        S2 = S2.groupby(["u", "v"])["w"].sum()
        j = pd.concat([P2.rename("split"), S2.rename("simple")], axis=1).fillna(0)
        rel_t = np.isin(clsb, ["AN", "MN", "INT"])
        Rb2["crosscheck_vs_simple_v2"] = {
            "pairs_split": int(len(P2)), "pairs_simple": int(len(S2)),
            "frac_pairs_equal": float((j.split == j.simple).mean()),
            "synapses_split": int(P2.sum()), "synapses_simple": int(S2.sum()),
            "tot_in_equal_frac_AN_MN_INT": float(np.mean(np.isclose(tot2[rel_t], tot_simple[rel_t]))),
            "max_abs_tot_in_diff_AN_MN_INT": float(np.max(np.abs(tot2[rel_t] - tot_simple[rel_t])))}
        # and v3 split (intermediate) vs v2 split: how different are the synapse snapshots?
        P3 = bedges.groupby(["u", "v"])["w"].sum()
        jj = pd.concat([P2.rename("v2"), P3.rename("v3")], axis=1).fillna(0)
        Rb2["snapshot_v3_vs_v2"] = {"synapses_v2": int(P2.sum()), "synapses_v3": int(P3.sum()),
                                    "pairs_ge5_v2": int((jj.v2 >= 5).sum()), "pairs_ge5_v3": int((jj.v3 >= 5).sum()),
                                    "pairs_ge5_both": int(((jj.v2 >= 5) & (jj.v3 >= 5)).sum())}
        OUT["BANC_v2syn"] = Rb2

    OUT["MaleCNS"] = Rm
    OUT["BANC_v3syn"] = Rb3
    args.out.write_text(json.dumps(strip(OUT), indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
