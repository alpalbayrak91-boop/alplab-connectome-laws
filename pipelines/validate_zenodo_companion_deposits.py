#!/usr/bin/env python3
"""Offline deterministic --dry-run Zenodo pre-flight validator and archive packager for Papers #5-#9.

Enforces publication-safety gates across papers/paper{5..9}_v1/ with zero network imports
(strictly offline pre-flight & deterministic ZIP staging prior to COI=0 human/peer sign-off).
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

BUNDLES = [
    {"paper": 5, "dir": "paper5_v1", "parent_doi": "10.5281/zenodo.25047234", "pages": 8, "macro_checks": 39},
    {"paper": 6, "dir": "paper6_v1", "parent_doi": "10.5281/zenodo.25047107", "pages": 8, "macro_checks": 35},
    {"paper": 7, "dir": "paper7_v1", "parent_doi": "10.5281/zenodo.24954412", "pages": 8, "macro_checks": 39},
    {"paper": 8, "dir": "paper8_v1", "parent_doi": "10.5281/zenodo.24984722", "pages": 7, "macro_checks": 36},
    {"paper": 9, "dir": "paper9_v1", "parent_doi": "10.5281/zenodo.25047234", "pages": 9, "macro_checks": 79},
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


def parse_numbers_tex(path: Path) -> dict[str, str]:
    out = {}
    pfx = chr(92) + "newcommand{" + chr(92)
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith(pfx) and s.endswith("}") and "}{" in s:
            k, v = s[len(pfx):-1].split("}{", 1)
            out[k] = v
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


def validate_all(repo_root: Path = REPO, stage_dir: Path | None = None) -> dict:
    summary_rows = []
    for spec in BUNDLES:
        idx = spec["paper"]
        dname = spec["dir"]
        pdir = repo_root / "papers" / dname
        if not pdir.is_dir():
            raise FileNotFoundError(f"Missing bundle directory {pdir}")

        actual_files = sorted(f.name for f in pdir.iterdir() if f.is_file() and f.name not in ("SHA256SUMS.txt", "SUPERSEDED.md"))
        for fn in actual_files:
            ext = Path(fn).suffix.lower()
            if ext in FORBIDDEN_DATA_EXTS:
                raise ValueError(f"Forbidden raw/derived tabular data file {fn} in {pdir}")

        sha_map = {}
        for ln in (pdir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            dig, rname = s.split(None, 1)
            rname = rname.lstrip("*")
            sha_map[rname] = dig
        if sorted(sha_map.keys()) != actual_files or len(actual_files) != 14:
            raise ValueError(f"File-list mismatch in {dname}: expected 14 exact files, got {len(actual_files)}")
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

        tex_txt = (pdir / f"{dname}.tex").read_text(encoding="utf-8")
        if (chr(92) + "input{numbers.tex}") not in tex_txt:
            raise ValueError(f"{dname}.tex does not import numbers.tex")
        macros = parse_numbers_tex(pdir / "numbers.tex")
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

        vtree = ast.parse((pdir / f"verify_paper{idx}.py").read_text(encoding="utf-8"))
        for node in ast.walk(vtree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.startswith(("pipelines", "alplab_connectome_laws", "urllib", "requests", "http")):
                        raise ValueError(f"Disallowed import {al.name} in verify_paper{idx}.py")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith(("pipelines", "alplab_connectome_laws", "urllib", "requests", "http")):
                    raise ValueError(f"Disallowed import {mod} in verify_paper{idx}.py")

        zmeta = json.loads((pdir / "zenodo_metadata.json").read_text(encoding="utf-8"))["metadata"]
        if zmeta.get("upload_type") != "publication" or zmeta.get("publication_type") != "preprint":
            raise ValueError(f"Invalid Zenodo upload/publication type in {dname}")
        if zmeta.get("license") != "cc-by-4.0" or zmeta.get("access_right") != "open":
            raise ValueError(f"Invalid Zenodo license/access_right in {dname}")
        creators = zmeta.get("creators", [])
        if not creators or creators[0].get("orcid") != "0009-0008-9737-4477":
            raise ValueError(f"Missing author ORCID in {dname}/zenodo_metadata.json")
        cont = [r["identifier"] for r in zmeta.get("related_identifiers", []) if r.get("relation") == "continues"]
        if cont != [spec["parent_doi"]]:
            raise ValueError(f"Companion DOI mismatch in {dname}: {cont} != {[spec['parent_doi']]}")
        notes = zmeta.get("notes", "")
        if "not yet peer-reviewed" not in notes or "AI disclosure" not in notes:
            raise ValueError(f"Missing mandatory disclosures in {dname}/zenodo_metadata.json notes")

        zip_sha = None
        if stage_dir is not None:
            zpath = stage_dir / f"alplab_{dname}_zenodo_deposit.zip"
            zip_sha = build_deterministic_zip(pdir, actual_files, zpath)

        summary_rows.append({
            "paper": idx,
            "bundle": dname,
            "continues_zenodo_doi": spec["parent_doi"],
            "files_verified": len(actual_files),
            "pdf_pages": n_pages,
            "pdf_bytes": len(pdf_bytes),
            "pdf_sha256": sha_map[f"{dname}.pdf"],
            "pdf_font_descriptors": n_fonts,
            "independent_verifier_checks": len(pass_lines),
            "staged_zip_sha256": zip_sha,
        })

    return {
        "mode": "offline_dry_run",
        "live_upload_executed": False,
        "bundles_validated": len(summary_rows),
        "total_files_verified": sum(r["files_verified"] for r in summary_rows),
        "total_independent_macro_checks": sum(r["independent_verifier_checks"] for r in summary_rows),
        "bundles": summary_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline --dry-run Zenodo pre-flight validator for Papers #5-#9")
    ap.add_argument("--dry-run", action="store_true", default=True, help="Run offline pre-flight checks only (always active)")
    ap.add_argument("--stage-dir", type=Path, default=None, help="Optional local directory for deterministic deposit .zip staging")
    args = ap.parse_args()
    report = validate_all(REPO, stage_dir=args.stage_dir)
    out = json.dumps(report, indent=2)
    assert chr(36) not in out
    print(out)


if __name__ == "__main__":
    main()
