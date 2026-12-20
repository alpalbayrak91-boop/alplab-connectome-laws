#!/usr/bin/env python3
"""Consistency check for the paper (version 4): recompute the main numbers and compare with numbers.tex.

What is checked, and against what:
  1. Four-connectome counts and EL/EPG share ratios, recomputed from the v3 extracts
     (pipelines/paper1_controls_v3/extracts).
  2. Hemibrain membrane-contact shares and contact voxels per synapse, recomputed from the stored
     EL/EPG rows of the hemibrain v1.2 contact-size table (/var/tmp/paper1_3d_overlap_cache) and
     the v3 hemibrain edges (roi '*' rows only: these already contain all synapses of a pair).
  3. FlyWire skeleton cable overlap for ER5 and ER3m at 4 and 2 um voxels, recomputed from the
     stored skeleton and synaptic-link extracts with a different subdivision step (0.25 um instead
     of 0.1 um), so these are compared with a tolerance.
  4. Synapse-position (PSD kernel) numbers and the cross-brain rank correlations, checked for
     consistency against the pipeline JSON (not recomputed here; the hemibrain 4-um value was
     recomputed separately with an exact kernel sum in review/r3_psd_kernel.py).
Exit status 0 only if every check passes.
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RING = ["ER1", "ER2", "ER3a", "ER3d", "ER3m", "ER3p", "ER3w", "ER4d", "ER4m", "ER5", "ER6"]
COL = ["EL", "EPG", "EPGt", "PEG", "PEN_a", "PEN_b"]


def macros(path):
    txt = path.read_text(encoding="utf-8")
    out = {m.group(1): m.group(2) for m in re.finditer(r"\\expandafter\\def\\csname n@([^\\]+)\\endcsname\{(.*?)\}\n", txt)}
    return out


def clean(s):
    return str(s).replace("{,}", ",")


def default_cache_dir():
    env = os.environ.get("PAPER1_3D_CACHE_DIR")
    if env:
        return Path(env)
    repo_cache = REPO / "data" / "paper1_3d_overlap_cache"
    if repo_cache.is_dir():
        return repo_cache
    return Path("/var/tmp/paper1_3d_overlap_cache")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    ap.add_argument("--extracts-dir", type=Path, default=REPO / "pipelines" / "paper1_controls_v3" / "extracts")
    ap.add_argument("--skip-3d-cache", action="store_true", help="Skip sections 2-3 if 3D cache files are not present locally")
    ap.add_argument("--out", type=Path, default=None, help="Optional output path for verification report (defaults to verification.txt on full run; preserved under --skip-3d-cache unless --out is set)")
    args = ap.parse_args()
    M = macros(HERE / "numbers.tex")
    if (HERE / "numbers_v4_1.tex").is_file():
        M.update(macros(HERE / "numbers_v4_1.tex"))
    results = []

    def exact(key, value):
        results.append((key, clean(value), clean(M[key]), clean(value) == clean(M[key])))

    def close(key, value, rel=0.03, fmt="{:.2f}"):
        m = float(clean(M[key]).replace(",", ""))
        results.append((key, fmt.format(value), M[key], abs(value - m) <= rel * abs(m) + 1e-9))

    # 1. four connectomes
    for ds, a in (("hemibrain", "hb"), ("flywire", "fw"), ("malecns", "mc"), ("banc", "ba")):
        nd = pd.read_parquet(args.extracts_dir / f"nodes_{ds}.parquet")
        ed = pd.read_parquet(args.extracts_dir / f"edges_{ds}.parquet")
        if ds == "hemibrain":
            ed = ed[ed.roi == "*"]   # hemibrain: '*' = all synapses of a pair, 'EB' = subset; other tables are split by neuropil
        ed = ed[ed.pre != ed.post]
        t = dict(zip(nd.id, nd.type))
        er5 = {i for i, x in t.items() if x == "ER5"}
        el = [i for i, x in t.items() if x == "EL"]
        epg = [i for i, x in t.items() if x == "EPG"]
        tot = ed.groupby("post").w.sum()
        e5 = ed[ed.pre.isin(er5)].groupby("post").w.sum()
        sh = lambda g: np.array([e5.get(v, 0) / tot[v] for v in g])
        exact(f"{a}.nER", len(er5)); exact(f"{a}.nEL", len(el)); exact(f"{a}.nEPG", len(epg))
        exact(f"{a}.shratio", f"{sh(el).mean() / sh(epg).mean():.1f}")
        exact(f"{a}.synEL", f"{int(e5.reindex(el).fillna(0).sum()):,}")
        exact(f"{a}.synEPG", f"{int(e5.reindex(epg).fillna(0).sum()):,}")

    # 2. membrane contact (hemibrain)
    if args.skip_3d_cache:
        print("INFO: skipping sections 2-3 (--skip-3d-cache)")
    else:
        nh = pd.read_parquet(args.extracts_dir / "nodes_hemibrain.parquet")
        t = dict(zip(nh.id.astype(np.int64), nh.type))
        er5 = {i for i, x in t.items() if x == "ER5"}
        el = sorted(i for i, x in t.items() if x == "EL"); epg = sorted(i for i, x in t.items() if x == "EPG")
        cs = pd.read_parquet(args.cache_dir / "hemibrain_el_epg_contact_sizes.parquet")
        a_, b_, c_ = cs.body_a.to_numpy(np.int64), cs.body_b.to_numpy(np.int64), cs.contact_voxels.to_numpy(np.int64)
        d = pd.DataFrame({"u": np.r_[a_, b_], "v": np.r_[b_, a_], "c": np.r_[c_, c_]})
        d = d[(d.u != d.v) & d.v.isin(set(el) | set(epg))]
        tot = d.groupby("v").c.sum(); e5c = d[d.u.isin(er5)].groupby("v").c.sum()
        s_el = np.array([e5c.get(v, 0) / tot[v] for v in el]); s_ep = np.array([e5c.get(v, 0) / tot[v] for v in epg])
        exact("g.memEL", f"{100 * s_el.mean():.1f}"); exact("g.memEPG", f"{100 * s_ep.mean():.2f}")
        exact("g.memratio", f"{s_el.mean() / s_ep.mean():.1f}")
        exact("g.memminEL", f"{100 * s_el.min():.1f}"); exact("g.memmaxEPG", f"{100 * s_ep.max():.1f}")
        eh = pd.read_parquet(args.extracts_dir / "edges_hemibrain.parquet")
        eh = eh[eh.roi == "*"]
        syn = {(int(p), int(q)): int(w) for p, q, w in eh[["pre", "post", "w"]].itertuples(index=False)}
        pc = d[d.u.isin(er5)].groupby(["u", "v"]).c.sum().to_dict()
        def vps(group, both=False):
            r, C, S = [], 0, 0
            for u in er5:
                for v in group:
                    s = syn.get((u, v), 0) + (syn.get((v, u), 0) if both else 0); c = pc.get((u, v), 0)
                    C += c; S += s
                    if s > 0 and c > 0:
                        r.append(c / s)
            return r, C / S
        r_el, p_el = vps(el); r_ep, p_ep = vps(epg)
        exact("g.vpsEL", f"{np.median(r_el):,.0f}"); exact("g.vpsEPG", f"{np.median(r_ep):,.0f}")
        exact("g.npairEL", len(r_el)); exact("g.npairEPG", len(r_ep))
        exact("g.vpspool", f"{p_el / p_ep:.1f}")
        _, b_el = vps(el, True); _, b_ep = vps(epg, True)
        exact("g.vpsboth", f"{b_el / b_ep:.1f}")
        ss = lambda g: np.array([sum(syn.get((u, v), 0) for u in er5) / eh[eh.post == v].w.sum() for v in g])
        exact("g.memsyn", f"{ss(el).mean() / ss(epg).mean():.1f}")

        # 3. cable overlap (FlyWire), different subdivision step
        con = pd.read_parquet(args.cache_dir / "flywire_eb_connectors.parquet")
        pre = con[con.relation_id == 0].drop_duplicates(["connector_id", "root_id"])
        post = con[con.relation_id == 1][["connector_id", "root_id", "type"]]
        lk = pre.merge(post, on="connector_id", suffixes=("_pre", "_post"))
        lk = lk[lk.root_id_pre != lk.root_id_post].drop_duplicates(["connector_id", "root_id_pre", "root_id_post"])
        anc = lk[lk.type_pre.isin(RING) & lk.type_post.isin(COL)][["x_um", "y_um", "z_um"]].to_numpy()
        lo = np.percentile(anc, 0.5, axis=0) - 3; hi = np.percentile(anc, 99.5, axis=0) + 3
        inb = lambda P: np.all((P >= lo) & (P <= hi), axis=1)
        lk = lk[inb(lk[["x_um", "y_um", "z_um"]].to_numpy())]
        nf = pd.read_parquet(args.extracts_dir / "nodes_flywire.parquet")
        fel = sorted(nf[nf.type == "EL"].id.astype(np.int64)); fep = sorted(nf[nf.type == "EPG"].id.astype(np.int64))
        tin = lk.groupby("root_id_post").size()
        sg = pd.read_parquet(args.cache_dir / "flywire_eb_segments.parquet", columns=["root_id", "type", "x1_um", "y1_um", "z1_um", "x2_um", "y2_um", "z2_um"])
        sg = sg[sg.type.isin(["ER5", "ER3m", "EL", "EPG"])]
        A = sg[["x1_um", "y1_um", "z1_um"]].to_numpy(); B = sg[["x2_um", "y2_um", "z2_um"]].to_numpy()
        keep = inb(A) | inb(B); A, B = A[keep], B[keep]; R_ = sg.root_id.to_numpy()[keep]; T_ = sg.type.to_numpy()[keep]
        L = np.linalg.norm(B - A, axis=1); n = np.maximum(1, np.ceil(L / 0.25).astype(int))
        ix = np.repeat(np.arange(L.size), n); j = np.arange(ix.size) - np.repeat(np.cumsum(n) - n, n)
        P = A[ix] + ((j + 0.5) / n[ix])[:, None] * (B[ix] - A[ix]); W = (L / n)[ix]; R_ = R_[ix]; T_ = T_[ix]
        k = inb(P); P, W, R_, T_ = P[k], W[k], R_[k], T_[k]
        exact("g.cabERfive", f"{W[T_ == 'ER5'].sum():,.0f}")
        for src, tag in (("ER5", "five"), ("ER3m", "threem")):
            w = lk[lk.type_pre == src].groupby("root_id_post").size()
            wE = np.array([w.get(v, 0) for v in fel], float); wP = np.array([w.get(v, 0) for v in fep], float)
            tE = np.array([tin.get(v, 0) for v in fel], float); tP = np.array([tin.get(v, 0) for v in fep], float)
            Robs = (wE.sum() / tE.sum()) / (wP.sum() / tP.sum())
            m3 = []
            for vs in (8.0, 4.0, 2.0, 1.0):
                q = np.floor((P - lo) / vs).astype(np.int64); dims = q.max(0) + 1
                f = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
                ls = np.bincount(f[T_ == src], weights=W[T_ == src], minlength=int(f.max()) + 1)
                O = {v: float(np.sum(W[R_ == v] * ls[f[R_ == v]])) for v in fel + fep}
                Lv = {v: float(W[R_ == v].sum()) for v in fel + fep}
                res = (wE.sum() / sum(O[v] for v in fel)) / (wP.sum() / sum(O[v] for v in fep))
                t_ = f"{vs:.0f}"
                m3.append(res)
                close(f"g.cab{tag}res{t_}", res, rel=0.03, fmt="{:.3f}")
                close(f"g.cab{tag}geom{t_}", Robs / res, rel=0.03)
                if src == "ER5":
                    ex = np.mean([O[v] / Lv[v] for v in fel]) / np.mean([O[v] / Lv[v] for v in fep])
                    close(f"g.cabfiveexp{t_}", ex, rel=0.03)
                    close(f"g.cabfivegf{t_}", math.log(Robs / res) / math.log(Robs), rel=0.03)
            if src == "ER3m":
                exact("g.threemfoldmin", f"{1 / max(m3):.0f}"); exact("g.threemfoldmax", f"{1 / min(m3):.0f}")
                exact("g.threemsynEL", int(wE.sum())); exact("g.threemsynEPG", f"{int(wP.sum()):,}")


    # 4. synapse-position model and rank correlations vs pipeline JSON
    R6 = json.load(open(REPO / "pipelines" / "paper6_eb_3d_overlap_v1" / "study71_eb_3d_overlap_results.json"))
    for h, a in ((R6["H2_hemibrain_3d_synapse_position_opportunity"], "hb"), (R6["H3_flywire_3d_connector_position_opportunity"], "fw")):
        for sk, tag in (("8.0", "eight"), ("4.0", "four"), ("2.0", "two"), ("vox4", "vox")):
            sc = h["scales"][sk]
            exact(f"g.{a}sp{tag}", f"{sc['pooled_R_spatial_opportunity']:.2f}")
            exact(f"g.{a}res{tag}", f"{sc['pooled_R_observed_EB'] / sc['pooled_R_spatial_opportunity']:.2f}")
    k3 = json.load(open(HERE / "review" / "r3_psd_kernel_from_log.json"))["ER5"]
    close("g.hbspfour", k3["sigma4"]["R_spatial"], rel=0.01)   # exact k-d-tree kernel sum vs pipeline grid
    close("g.hbsptwo", k3["sigma2"]["R_spatial"], rel=0.01)
    exact("g.hbspone", f"{k3['sigma1']['R_spatial']:.2f}"); exact("g.hbresone", f"{k3['sigma1']['residual']:.2f}")
    tb = R6["H5_cross_brain_11_ring_classes_3d_residual_replication"]["per_ring_class_4um_table"]
    lg = lambda key: [math.log2(r[key]) for r in tb]
    exact("g.rhores", f"{stats.spearmanr(lg('hemibrain_R_residual_4um'), lg('flywire_R_residual_4um')).statistic:.2f}")
    exact("g.rhoobs", f"{stats.spearmanr(lg('hemibrain_R_obs_EB'), lg('flywire_R_obs_EB')).statistic:.2f}")


    # 5. version 4.1 additions: EPG zero counts, brain-level GM/t3/sign-flip, two-way dyadic CIs
    v41_path = HERE / "v4_1_stats.json"
    if v41_path.is_file():
        v41 = json.loads(v41_path.read_text(encoding="utf-8"))
        log_r = []
        for ds, ab in (("hemibrain", "hb"), ("flywire", "fw"), ("malecns", "mc"), ("banc", "ba")):
            nd = pd.read_parquet(args.extracts_dir / f"nodes_{ds}.parquet")
            ed = pd.read_parquet(args.extracts_dir / f"edges_{ds}.parquet")
            if ds == "hemibrain":
                ed = ed[ed.roi == "*"]
            ed = ed[ed.pre != ed.post]
            er5 = set(nd.loc[nd.type == "ER5", "id"].tolist())
            el = nd.loc[nd.type == "EL", "id"].tolist()
            epg = nd.loc[nd.type == "EPG", "id"].tolist()
            tot = ed.groupby("post").w.sum()
            e5 = ed[ed.pre.isin(er5)].groupby("post").w.sum()
            epg_zero = sum(1 for v in epg if e5.get(v, 0) == 0)
            el_zero = sum(1 for v in el if e5.get(v, 0) == 0)
            exact(f"{ab}.epgzero", epg_zero)
            exact(f"{ab}.elzero", el_zero)
            sh_el = np.array([e5.get(v, 0) / tot[v] for v in el])
            sh_epg = np.array([e5.get(v, 0) / tot[v] for v in epg])
            log_r.append(math.log(sh_el.mean() / sh_epg.mean()))
            # Verify v4_1_stats.json two-way CI matches numbers_v4_1.tex macros
            pds = v41["per_connectome"][ds]
            exact(f"{ab}.twolo", f"{pds['ci_twoway_95'][0]:.1f}")
            exact(f"{ab}.twohi", f"{pds['ci_twoway_95'][1]:.1f}")
        lr = np.array(log_r, dtype=np.float64)
        gm = math.exp(lr.mean())
        sd_log = float(lr.std(ddof=1))
        se_log = sd_log / math.sqrt(lr.size)
        tc = float(stats.t.ppf(0.975, df=lr.size - 1))
        exact("v41.gm", f"{gm:.2f}")
        exact("v41.sdlog", f"{sd_log:.2f}")
        exact("v41.tcilo", f"{math.exp(lr.mean() - tc * se_log):.1f}")
        exact("v41.tcihi", f"{math.exp(lr.mean() + tc * se_log):.1f}")
        t3 = float(lr.mean() / se_log)
        exact("v41.tthree", f"{t3:.2f}")
        exact("v41.ptthree", f"{2.0 * stats.t.sf(abs(t3), df=lr.size - 1):.2e}")
        exact("v41.signflip", f"{1.0 / (2 ** lr.size):.4f}")

    bad = [r for r in results if not r[3]]
    for key, got, want, ok in results:
        print(("PASS " if ok else "FAIL ") + f"{key}: recomputed={got} manuscript={want}")
    summary = "\n".join(("PASS " if ok else "FAIL ") + f"{key}: recomputed={got} manuscript={want}" for key, got, want, ok in results) + f"\n{len(results) - len(bad)}/{len(results)} checks passed\n"
    if args.out is not None:
        args.out.write_text(summary, encoding="utf-8")
    elif args.skip_3d_cache:
        print("INFO: preserving committed verification.txt (--skip-3d-cache partial run; pass --out PATH to write partial log)")
    else:
        (HERE / "verification.txt").write_text(summary, encoding="utf-8")
    print(f"{len(results) - len(bad)}/{len(results)} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
