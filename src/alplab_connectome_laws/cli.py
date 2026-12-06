"""Dogfooded CLI Guard & Reproducibility Verifier for AlpLab Neuroscience Papers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .falsifications_ledger import FALSIFIED_HYPOTHESES_LEDGER, scan_text_for_resurrected_claims
from .paper1_bilinear_gpcr import (
    THREE_PHYLUM_PAPER1_REGISTRY,
    opponent_channel_net_drive,
    ris_autocrine_steady_state_flp11_um,
    sweep_drosophila_cx_write_protect_1250_grid,
    sweep_mammalian_nrem_two_compartment_grid,
)
from .paper2_cortical_delay import (
    PAPER2_MICRONS_AND_NEUROPIXELS_REGISTRY,
    calcium_lowpass_power_transfer,
    multi_bouton_centroid_variance_us2,
)


def run_all_invariant_checks() -> dict:
    cx_audit = sweep_drosophila_cx_write_protect_1250_grid()
    mam_audit = sweep_mammalian_nrem_two_compartment_grid()
    att_50hz = 1.0 / calcium_lowpass_power_transfer(50.0, 218.0)
    u_ris = ris_autocrine_steady_state_flp11_um(1.5, 2.0)
    val_flip = (opponent_channel_net_drive(0.0) < 0.0) and (opponent_channel_net_drive(2.0) > 0.0)
    pv_vs_dtc_var_ratio = multi_bouton_centroid_variance_us2(166.4, 150.0, 6) / multi_bouton_centroid_variance_us2(67.8, 150.0, 6)

    ok = (
        cx_audit.two_cell_feasible == 0
        and cx_audit.full_architecture_feasible > cx_audit.ionotropic_only_feasible
        and cx_audit.hill1_linear_feasible > 0
        and mam_audit["somatic_pv_pass"] == 0
        and mam_audit["wired_dtc_only_pass"] == 0
        and mam_audit["dual_wireless_apical_pass"] >= 200 and mam_audit["dual_wireless_hill1_pass"] >= 65
        and att_50hz > 4680.0
        and abs(u_ris - 0.5) < 1e-4
        and val_flip
        and pv_vs_dtc_var_ratio > 3.7
    )
    return {
        "all_invariants_passed": ok,
        "falsified_hypotheses_guarded": len(FALSIFIED_HYPOTHESES_LEDGER),
        "paper1_drosophila_1250_grid": cx_audit.__dict__,
        "paper1_mammalian_225_grid": mam_audit,
        "paper2_gcamp6s_50hz_power_attenuation_fold": round(att_50hz, 2),
        "paper2_pv_vs_dtc_k6_centroid_var_ratio": round(pv_vs_dtc_var_ratio, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AlpLab Connectome Laws Verifier & Falsification Guard")
    parser.add_argument("--verify-all", action="store_true", help="Run deterministic invariant & grid audits")
    parser.add_argument("--list-falsified", action="store_true", help="List all 8 falsified hypotheses")
    parser.add_argument("--scan-file", type=str, default="", help="Scan a draft file for resurrected false claims")
    parser.add_argument("--scan-text", type=str, default="", help="Scan inline text for resurrected false claims")
    args = parser.parse_args(argv)

    if args.list_falsified:
        print(json.dumps([r.__dict__ for r in FALSIFIED_HYPOTHESES_LEDGER], indent=2))
        return 0
    if args.scan_file:
        txt = Path(args.scan_file).read_text(encoding="utf-8")
        hits = scan_text_for_resurrected_claims(txt)
        print(json.dumps({"file": args.scan_file, "violations": hits}, indent=2))
        return 1 if hits else 0
    if args.scan_text:
        hits = scan_text_for_resurrected_claims(args.scan_text)
        print(json.dumps({"violations": hits}, indent=2))
        return 1 if hits else 0

    rep = run_all_invariant_checks()
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_invariants_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
