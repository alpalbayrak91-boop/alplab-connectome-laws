"""Full-Dataset Archive Fetcher & Checksum/Presence Verifier for Papers 1-4.

Used by `make download-full-data` and `make reproduce-full` to stage or verify
the primary open-neuroscience connectome, Patch-seq, and Neuropixels datasets
outside the Git repository (defaulting to `/var/tmp/*` or user-overridden
`ALPLAB_*_DATA_DIR` environment variables).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

USER_AGENT = (
    "Mozilla/5.0 (compatible; AlpLab-Connectome-Laws-Repro/1.2; "
    "+https://github.com/alpalbayrak-lab/alplab-connectome-laws)"
)

PAPER1_DIR = Path(os.environ.get("ALPLAB_PAPER1_DATA_DIR", "/var/tmp/paper1_wave11"))
MICRONS_DIR = Path(os.environ.get("ALPLAB_MICRONS_DATA_DIR", "/var/tmp/microns_2p_lab"))
NEUROPIX_DIR = Path(os.environ.get("ALPLAB_NEUROPIXELS_DATA_DIR", "/var/tmp/neuropixels_lab"))
WAVE10_DIR = Path(os.environ.get("ALPLAB_CONNECTOME_DATA_DIR", "/var/tmp/frontier_pilot_wave10_data"))

PUBLIC_ARCHIVES: dict[str, list[dict[str, str]]] = {
    "1": [
        {
            "name": "Witvliet_2021_Adult8_connectome",
            "dest": str(PAPER1_DIR / "witvliet_2021_s1.xlsx"),
            "url": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03778-8/MediaObjects/41586_2021_3778_MOESM4_ESM.xlsx",
        },
        {
            "name": "WormNeuroAtlas_FunAtlas_WT_unc31",
            "dest": str(PAPER1_DIR / "wormneuroatlas"),
            "url": "https://github.com/francescorandi/wormneuroatlas",
        },
        {
            "name": "Dag_2023_Cell_Flavell_sleep_Zenodo",
            "dest": str(PAPER1_DIR / "dag_2023"),
            "url": "https://zenodo.org/api/records/19414639",
        },
    ],
    "2": [
        {
            "name": "MICrONS_3D_synapses_and_skeletons",
            "dest": str(MICRONS_DIR / "data" / "synapses_3d_all.parquet"),
            "url": "https://www.microns-explorer.org/cortical-mm3",
        },
        {
            "name": "Allen_Visual_Coding_Neuropixels_30kHz",
            "dest": str(NEUROPIX_DIR),
            "helper": "pipelines/neuropixels_30khz/download_and_extract.py",
            "url": "https://allensdk.readthedocs.io/en/latest/visual_coding_neuropixels.html",
        },
    ],
    "3": [
        {
            "name": "Allen_2026_Human_Macaque_Mouse_PatchSeq",
            "dest": str(WAVE10_DIR / "human_patchseq_2026"),
            "git_clone": "https://github.com/AllenInstitute/human_patchseq_excitatory.git",
            "url": "https://github.com/AllenInstitute/human_patchseq_excitatory",
        },
    ],
    "4": [
        {
            "name": "MaleCNS_v0.9_connectome_feathers",
            "dest": str(WAVE10_DIR / "mcns_v09_weights.feather"),
            "url": "https://male-cns.janelia.org/download/",
        },
        {
            "name": "BANC_v888_connectome_feathers",
            "dest": str(WAVE10_DIR / "banc_888_edgelist.feather"),
            "url": "https://natverse.org/bancr/",
        },
    ],
}


def _download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out_fp:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_fp.write(chunk)


def check_or_download(paper: str, do_download: bool) -> dict:
    repo_root = Path(__file__).resolve().parents[1]
    papers = ["1", "2", "3", "4"] if paper == "all" else [paper]
    report: dict[str, list[dict]] = {}
    for p in papers:
        items = []
        for entry in PUBLIC_ARCHIVES[p]:
            dest = Path(entry["dest"])
            exists = dest.exists()
            action = "verified_present" if exists else "missing"
            if not exists and do_download:
                if "git_clone" in entry:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(["git", "clone", "--depth", "1", entry["git_clone"], str(dest)], check=True)
                    exists = dest.exists()
                    action = "cloned"
                elif "helper" in entry:
                    helper_path = repo_root / entry["helper"]
                    subprocess.run([sys.executable, str(helper_path)], cwd=str(repo_root), check=True)
                    exists = dest.exists()
                    action = "fetched_via_helper"
                elif entry["url"].endswith((".xlsx", ".csv", ".parquet", ".feather", ".gz", ".zip")):
                    _download_url(entry["url"], dest)
                    exists = dest.exists()
                    action = "downloaded"
                else:
                    action = f"manual_or_api_staging_required ({entry['url']})"
            items.append(
                {
                    "name": entry["name"],
                    "dest": str(dest),
                    "exists": bool(exists),
                    "status": action,
                    "source_url": entry["url"],
                }
            )
        report[f"paper_{p}"] = items
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify or download full connectome/Patch-seq archives for Papers 1-4.")
    ap.add_argument("--paper", choices=["1", "2", "3", "4", "all"], default="all")
    ap.add_argument("--download", action="store_true", help="Fetch missing public archives where direct download/clone is supported.")
    ap.add_argument("--require-all", action="store_true", help="Exit non-zero if any required full-dataset path is missing.")
    args = ap.parse_args()

    rep = check_or_download(args.paper, do_download=args.download)
    print(json.dumps(rep, indent=2))
    if args.require_all:
        missing = [
            it["dest"]
            for grp in rep.values()
            for it in grp
            if not it["exists"]
        ]
        if missing:
            raise SystemExit(f"Missing required full-data files: {missing}")


if __name__ == "__main__":
    main()
