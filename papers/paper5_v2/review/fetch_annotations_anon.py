#!/usr/bin/env python3
"""Fetch neuron annotations for the Winding et al. (2023) skeleton set from the public
VFB L1EM CATMAID server, anonymously (no token; only the server's CSRF cookie).

Written for the referee check of Paper 5; independent of the pipeline's fetch script.
Output: /var/tmp/paper5_review_cache/annotations.json
"""
import json, sys, time
from pathlib import Path
import requests

BASE = "https://l1em.catmaid.virtualflybrain.org"
OUT = Path("/var/tmp/paper5_review_cache/annotations.json")

s = requests.Session()
s.headers["User-Agent"] = "paper-review-script/1.0"
s.get(BASE + "/", timeout=60)
tok = s.cookies.get("csrftoken") or next((v for k, v in s.cookies.items() if k.startswith("csrftoken")), None)
s.headers.update({"Referer": BASE + "/", "X-CSRFToken": tok})

r = s.post(BASE + "/1/annotations/query-targets", data={"annotated_with": "22372397"}, timeout=120)
r.raise_for_status()
ents = [e for e in r.json()["entities"] if e.get("type") == "neuron" and e.get("skeleton_ids")]
skids = sorted({int(e["skeleton_ids"][0]) for e in ents})
names = {int(e["skeleton_ids"][0]): e["name"] for e in ents}
nid = {int(e["skeleton_ids"][0]): int(e["id"]) for e in ents}
print("skeletons:", len(skids), flush=True)

ann_names = {}
sk_ann = {}
for i in range(0, len(skids), 300):
    chunk = skids[i:i + 300]
    data = {f"skeleton_ids[{j}]": sk for j, sk in enumerate(chunk)}
    for attempt in range(4):
        try:
            ra = s.post(BASE + "/1/skeleton/annotationlist", data=data, timeout=120)
            ra.raise_for_status()
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    d = ra.json()
    ann_names.update({int(k): v for k, v in d["annotations"].items()})
    for sk, obj in d["skeletons"].items():
        sk_ann[int(sk)] = sorted({int(a["id"]) for a in obj["annotations"]})
out = {"skeleton_ids": skids, "names": {str(k): v for k, v in names.items()},
       "neuron_ids": {str(k): v for k, v in nid.items()},
       "annotation_names": {str(k): v for k, v in ann_names.items()},
       "skeleton_annotations": {str(k): v for k, v in sk_ann.items()},
       "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
OUT.write_text(json.dumps(out))
print("annotations fetched for", len(sk_ann), "skeletons;", len(ann_names), "distinct annotations")
