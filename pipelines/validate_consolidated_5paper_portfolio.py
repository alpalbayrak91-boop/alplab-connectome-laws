#!/usr/bin/env python3
"""Offline deterministic pre-flight validator and archive packager for the Consolidated 5-Paper v3.0.0 Portfolio.

Replaces 9-paper fragmentation with 4 major Zenodo version upgrades (paper1_v4, paper2_v4, paper3_v4, paper4_v3)
plus 1 standalone cross-phylum whole-brain deposit (paper5_v2), enforcing zero-shared-code independent verifier
parity, zero ASCII-36 (KURAL-3), zero resurrected falsified claims, valid PDF page/font descriptors,
and SHA-256 cryptographic integrity.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
import zipfile
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from alplab_connectome_laws.falsifications_ledger import scan_text_for_resurrected_claims

CONSOLIDATED_PORTFOLIO = [
    {
        "paper": 1,
        "dir": "paper1_v4",
        "verifier": "verify_paper1_v4.py",
        "zenodo_doi": "10.5281/zenodo.25047107",
        "relation": "isNewVersionOf",
        "license": "cc-by-4.0",
        "pages": 13,
        "macro_checks": 51,
    },
    {
        "paper": 2,
        "dir": "paper2_v4",
        "verifier": "verify_paper2_v4.py",
        "zenodo_doi": "10.5281/zenodo.25047234",
        "relation": "isNewVersionOf",
        "license": "cc-by-4.0",
        "pages": 10,
        "macro_checks": 87,
    },
    {
        "paper": 3,
        "dir": "paper3_v4",
        "verifier": "verify_paper3_v4.py",
        "zenodo_doi": "10.5281/zenodo.24984722",
        "relation": "isNewVersionOf",
        "license": "cc-by-4.0",
        "pages": 9,
        "macro_checks": 50,
    },
    {
        "paper": 4,
        "dir": "paper4_v3",
        "verifier": "verify_paper4_v3.py",
        "zenodo_doi": "10.5281/zenodo.24954412",
        "relation": "isNewVersionOf",
        "license": "cc-by-4.0",
        "pages": 9,
        "macro_checks": 43,
    },
    {
        "paper": 5,
        "dir": "paper5_v2",
        "verifier": "verify_paper5_v2.py",
        "zenodo_doi": "10.5281/zenodo.25047234",
        "relation": "continues",
        "license": "cc-by-sa-4.0",
        "pages": 8,
        "macro_checks": 39,
    },
]

FORBIDDEN_DATA_EXTS = {".csv", ".tsv", ".feather", ".parquet", ".xls", ".xlsx", ".h5", ".nwb", ".npz"}


def count_pdf_pages_and_fonts(pdf_bytes: bytes) -> tuple[int, int]:
    if not pdf_bytes.startswith(b"%PDF-") or b"%%EOF" not in pdf_bytes[-2048:]:
        raise ValueError("Invalid PDF header or EOF trailer")
    chunks = [pdf_bytes]
    pos = 0
    crlf = bytes([13, 10])
    lf = bytes([10])
    cr = bytes([13])
    while True:
        i = pdf_bytes.find(b"stream", pos)
        if i < 0:
            break
        j = pdf_bytes.find(b"endstream", i + 6)
        if j < 0:
            break
        raw = pdf_bytes[i + 6:j]
        if raw.startswith(crlf):
            raw = raw[2:]
        elif raw.startswith(lf) or raw.startswith(cr):
            raw = raw[1:]
        if raw.endswith(crlf):
            raw = raw[:-2]
        elif raw.endswith(lf) or raw.endswith(cr):
            raw = raw[:-1]
        try:
            chunks.append(zlib.decompress(raw))
        except Exception:
            pass
        pos = j + 9
    blob = lf.join(chunks)
    ws = b"[" + bytes([9, 10, 12, 13, 32]) + b"]*"
    pat_page = re.compile(b"/Type" + ws + b"/Page(?![A-Za-z])")
    pat_font = re.compile(b"/FontDescriptor(?![A-Za-z])")
    return len(pat_page.findall(blob)), len(pat_font.findall(blob))


def parse_all_macros(path: Path) -> dict[str, str]:
    out = {}
    txt = path.read_text(encoding="utf-8")
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*?)\}", txt):
        out[m.group(1)] = m.group(2)
    for m in re.finditer(r"\\expandafter\\def\\csname n@([^\\]+)\\endcsname\{(.*?)\}", txt):
        out[m.group(1)] = m.group(2)
    return out


def build_deterministic_zip(pdir: Path, files: list[str], out_zip: Path) -> str:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in sorted(files + ["SHA256SUMS.txt"]):
            zi = zipfile.ZipInfo(filename=f"{pdir.name}/{fname}", date_time=(2026, 12, 11, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, (pdir / fname).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return hashlib.sha256(out_zip.read_bytes()).hexdigest()


def validate_consolidated_portfolio(repo_root: Path = REPO, stage_dir: Path | None = None) -> dict:
    rows = []
    for spec in CONSOLIDATED_PORTFOLIO:
        dname = spec["dir"]
        pdir = repo_root / "papers" / dname
        if not pdir.is_dir():
            raise FileNotFoundError(f"Missing bundle directory {pdir}")

        actual_files = sorted(f.name for f in pdir.iterdir() if f.is_file() and f.name != "SHA256SUMS.txt")
        for fn in actual_files:
            if Path(fn).suffix.lower() in FORBIDDEN_DATA_EXTS:
                raise ValueError(f"Forbidden raw/derived data file {fn} in {pdir}")

        sha_map = {}
        for ln in (pdir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            dig, rname = s.split(None, 1)
            sha_map[rname.lstrip("*")] = dig
        if sorted(sha_map.keys()) != actual_files:
            raise ValueError(f"SHA256SUMS file-list mismatch in {dname}")
        for fn, exp_sha in sha_map.items():
            got_sha = hashlib.sha256((pdir / fn).read_bytes()).hexdigest()
            if got_sha != exp_sha:
                raise ValueError(f"SHA-256 mismatch on {dname}/{fn}: {got_sha} != {exp_sha}")

        pdf_path = pdir / f"{dname}.pdf"
        pdf_bytes = pdf_path.read_bytes()
        if len(pdf_bytes) >= 20 * 1024 * 1024:
            raise ValueError(f"PDF exceeds 20 MB limit: {pdf_path}")
        n_pages, n_fonts = count_pdf_pages_and_fonts(pdf_bytes)
        if n_pages != spec["pages"]:
            raise ValueError(f"Unexpected page count in {dname}.pdf: {n_pages} != {spec['pages']}")
        if n_fonts < 2:
            raise ValueError(f"Missing embedded font descriptors in {dname}.pdf: {n_fonts}")

        for fn in actual_files + ["SHA256SUMS.txt"]:
            if fn.endswith(".pdf"):
                continue
            txt = (pdir / fn).read_text(encoding="utf-8")
            if chr(36) in txt:
                raise ValueError(f"KURAL-3 violation: ASCII-36 found in {dname}/{fn}")
            if fn.endswith((".tex", ".md", ".json")):
                hits = scan_text_for_resurrected_claims(txt)
                if hits:
                    raise ValueError(f"Resurrected falsified claim(s) {hits} in {dname}/{fn}")
            if fn.endswith(".tex"):
                # Ensure zero \nho corruption or robotic (H1)..(H5) headings
                if re.search(r"(?<!\\r)ho=", txt):
                    raise ValueError(f"Corrupted rho token in {dname}/{fn}")
                if re.search(r"\\(?:sub)?section\{[^}]*\(H[1-5]", txt):
                    raise ValueError(f"Robotic hypothesis tag in heading of {dname}/{fn}")

        macros = parse_all_macros(pdir / "numbers.tex")
        vlog = (pdir / "verification.txt").read_text(encoding="utf-8")
        if "0 DISCREPANCIES" not in vlog:
            raise ValueError(f"Missing 0 DISCREPANCIES seal in {dname}/verification.txt")
        pass_lines = [ln for ln in vlog.splitlines() if ln.startswith("PASS ")]
        if len(pass_lines) != spec["macro_checks"]:
            raise ValueError(f"Expected {spec['macro_checks']} PASS checks in {dname}, got {len(pass_lines)}")
        for ln in pass_lines:
            mname, rest = ln[5:].split(": independent=", 1)
            got, exp = rest.split(" == numbers.tex=", 1)
            if got != exp or macros.get(mname) != exp:
                raise ValueError(f"Verifier parity mismatch in {dname} macro {mname}")

        vtree = ast.parse((pdir / spec["verifier"]).read_text(encoding="utf-8"))
        for node in ast.walk(vtree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.startswith(("pipelines", "alplab_connectome_laws", "urllib", "requests", "http")):
                        raise ValueError(f"Disallowed import {al.name} in {spec['verifier']}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith(("pipelines", "alplab_connectome_laws", "urllib", "requests", "http")):
                    raise ValueError(f"Disallowed import {mod} in {spec['verifier']}")

        zmeta = json.loads((pdir / "zenodo_metadata.json").read_text(encoding="utf-8"))["metadata"]
        if zmeta.get("license") != spec["license"]:
            raise ValueError(f"License mismatch in {dname}: {zmeta.get('license')} != {spec['license']}")
        if zmeta.get("creators", [{}])[0].get("orcid") != "0009-0008-9737-4477":
            raise ValueError(f"Missing author ORCID in {dname}/zenodo_metadata.json")
        rels = [r["identifier"] for r in zmeta.get("related_identifiers", []) if r.get("relation") == spec["relation"]]
        if rels != [spec["zenodo_doi"]]:
            raise ValueError(f"Zenodo relation mismatch in {dname}: {rels} != {[spec['zenodo_doi']]}")

        zip_sha = None
        if stage_dir is not None:
            zpath = stage_dir / f"alplab_{dname}_zenodo_deposit.zip"
            zip_sha = build_deterministic_zip(pdir, actual_files, zpath)

        rows.append({
            "paper": spec["paper"],
            "bundle": dname,
            "relation": spec["relation"],
            "target_zenodo_doi": spec["zenodo_doi"],
            "license": spec["license"],
            "files_verified": len(actual_files),
            "pdf_pages": n_pages,
            "pdf_bytes": len(pdf_bytes),
            "pdf_sha256": sha_map[f"{dname}.pdf"],
            "pdf_font_descriptors": n_fonts,
            "independent_verifier_checks": len(pass_lines),
            "staged_zip_sha256": zip_sha,
        })

    return {
        "portfolio_version": "3.0.0",
        "mode": "offline_dry_run",
        "live_upload_executed": False,
        "consolidated_manuscripts": len(rows),
        "total_files_verified": sum(r["files_verified"] for r in rows),
        "total_independent_macro_checks": sum(r["independent_verifier_checks"] for r in rows),
        "bundles": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", type=Path, default=None)
    args = ap.parse_args()
    report = validate_consolidated_portfolio(REPO, stage_dir=args.stage_dir)
    out = json.dumps(report, indent=2)
    assert chr(36) not in out
    print(out)


if __name__ == "__main__":
    main()
