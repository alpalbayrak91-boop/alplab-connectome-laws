# Reproducible build, test, formal algebraic check, and full-data recomputation targets
PYTHON ?= python3
LEAN ?= /home/alp/.elan/bin/lean
THREAD_ENV = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

ALPLAB_PAPER1_DATA_DIR ?= /var/tmp/paper1_wave11
ALPLAB_MICRONS_DATA_DIR ?= /var/tmp/microns_2p_lab
ALPLAB_NEUROPIXELS_DATA_DIR ?= /var/tmp/neuropixels_lab
ALPLAB_CONNECTOME_DATA_DIR ?= /var/tmp/frontier_pilot_wave10_data

.PHONY: test test-e2e-subsamples verify-lean check-full-data download-full-data \
	reproduce-paper1 reproduce-paper2 reproduce-paper3 reproduce-paper4 reproduce-paper1-v2 reproduce-paper2-v2 reproduce-paper3-v2 reproduce-paper4-v2 reproduce-full figures papers papers-v2 papers-published reproduce-paper5 paper5-v1 reproduce-paper6 paper6-v1 reproduce-paper7 paper7-v1 reproduce-paper8 paper8-v1 reproduce-paper9 paper9-v1 papers-companion verify-zenodo-dryrun papers-consolidated-v3 verify-consolidated-v3

test:
	$(THREAD_ENV) PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

test-e2e-subsamples:
	$(THREAD_ENV) PYTHONPATH=src $(PYTHON) -m unittest tests/test_end_to_end_subsamples.py -v

verify-lean:
	$(LEAN) --trust=0 -DwarningAsError=true formal/BilinearConnectomeGateSoundness.lean
	$(LEAN) --trust=0 -DwarningAsError=true formal/MicronsDelayClampAndCalciumFilterSoundness.lean
	$(LEAN) --trust=0 -DwarningAsError=true formal/InductiveAllometricResonanceAndBottleneckSoundness.lean
	$(LEAN) --trust=0 -DwarningAsError=true formal/CompanionQuartetAlgebraicSoundness.lean
	$(LEAN) --trust=0 -DwarningAsError=true formal/Paper9LcaTrunkAndGeodesicSoundness.lean

check-full-data:
	$(PYTHON) pipelines/download_all_full_data.py --paper all --require-all

download-full-data:
	$(PYTHON) pipelines/download_all_full_data.py --paper all --download --require-all

reproduce-paper1:
	$(PYTHON) pipelines/download_all_full_data.py --paper 1 --download
	$(THREAD_ENV) ALPLAB_PAPER1_DATA_DIR=$(ALPLAB_PAPER1_DATA_DIR) $(PYTHON) pipelines/wave11_results/run_v1_celegans.py
	$(THREAD_ENV) ALPLAB_PAPER1_DATA_DIR=$(ALPLAB_PAPER1_DATA_DIR) $(PYTHON) pipelines/wave11_results/run_referee2_controls.py

reproduce-paper2:
	$(PYTHON) pipelines/download_all_full_data.py --paper 2 --download
	$(THREAD_ENV) $(PYTHON) pipelines/microns_3d_2p/run_p2_microns_presyn_collapse.py --full-data-dir $(ALPLAB_MICRONS_DATA_DIR)/data --output pipelines/microns_3d_2p/microns_presyn_cell_and_cdfs.json
	$(THREAD_ENV) $(PYTHON) pipelines/neuropixels_30khz/analyze_ccg_30khz.py

reproduce-paper3:
	$(PYTHON) pipelines/download_all_full_data.py --paper 3 --download
	$(THREAD_ENV) ALPLAB_CONNECTOME_DATA_DIR=$(ALPLAB_CONNECTOME_DATA_DIR) $(PYTHON) pipelines/wave11_results/run_kural9_fast.py p3

reproduce-paper4:
	$(PYTHON) pipelines/download_all_full_data.py --paper 4 --download
	$(THREAD_ENV) ALPLAB_CONNECTOME_DATA_DIR=$(ALPLAB_CONNECTOME_DATA_DIR) $(PYTHON) pipelines/wave11_results/run_p4_instant.py both

reproduce-full: download-full-data reproduce-paper1 reproduce-paper2 reproduce-paper3 reproduce-paper4

papers:
	cd papers && for f in paper1_bilinear_gpcr_sleep_write_protection paper2_cortical_conduction_delay_and_calcium_blindness paper3_allometric_inductive_resonance_patchseq paper4_neck_bottleneck_corollary_gate; do \
		pdflatex -interaction=nonstopmode -halt-on-error $$f.tex > /dev/null && \
		pdflatex -interaction=nonstopmode -halt-on-error $$f.tex > /dev/null; \
	done

figures:
	mkdir -p /tmp/mpl_cfg && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s pipelines/generate_readme_figures.py

reproduce-paper1-v2:
	$(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python pipelines/paper1_controls_v2/controls_p1.py

reproduce-paper2-v2:
	$(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python pipelines/microns_controls_v2/controls_p2.py

reproduce-paper3-v2:
	$(PYTHON) pipelines/download_all_full_data.py --paper 3 --download
	$(THREAD_ENV) PYTHONPATH=/var/tmp/w10_py ALPLAB_CONNECTOME_DATA_DIR=$(ALPLAB_CONNECTOME_DATA_DIR) $(PYTHON) pipelines/patchseq_controls_v2/controls_p3.py

reproduce-paper4-v2:
	$(PYTHON) pipelines/download_all_full_data.py --paper 4 --download
	$(THREAD_ENV) $(PYTHON) pipelines/neck_controls_claude/controls.py mcns 5 && $(THREAD_ENV) $(PYTHON) pipelines/neck_controls_claude/controls.py banc 5

papers-v2:
	mkdir -p /tmp/mpl_cfg && for d in paper1_v2 paper2_v2 paper3_v2 paper4_v2; do (cd papers/$$d && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error $$d.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error $$d.tex > /dev/null && rm -f $$d.aux $$d.log $$d.out); done

papers-published:
	mkdir -p /tmp/mpl_cfg && (cd papers/paper1_v3 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper1_v3.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper1_v3.tex > /dev/null && rm -f paper1_v3.aux paper1_v3.log paper1_v3.out)
	mkdir -p /tmp/mpl_cfg && (cd papers/paper2_v3 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper2_v3.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper2_v3.tex > /dev/null && rm -f paper2_v3.aux paper2_v3.log paper2_v3.out)
	mkdir -p /tmp/mpl_cfg && (cd papers/paper3_v3 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error layer5_patchseq.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error layer5_patchseq.tex > /dev/null && rm -f layer5_patchseq.aux layer5_patchseq.log layer5_patchseq.out)
	mkdir -p /tmp/mpl_cfg && (cd papers/paper4_v2 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper4_v2.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper4_v2.tex > /dev/null && rm -f paper4_v2.aux paper4_v2.log paper4_v2.out)

reproduce-paper5:
	$(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python pipelines/paper5_l1em_controls_v1/analyze_l1em_sibling_dispersion_study66.py --data-dir /var/tmp/l1em_winding2023_cache --out-dir pipelines/paper5_l1em_controls_v1

paper5-v1:
	mkdir -p /tmp/mpl_cfg && (cd papers/paper5_v1 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper5_v1.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper5_v1.tex > /dev/null && rm -f paper5_v1.aux paper5_v1.log paper5_v1.out)

reproduce-paper6:
	$(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python pipelines/paper6_eb_3d_overlap_v1/analyze_eb_3d_overlap_study71.py --cache-dir /var/tmp/paper1_3d_overlap_cache --out-dir pipelines/paper6_eb_3d_overlap_v1

paper6-v1:
	mkdir -p /tmp/mpl_cfg && (cd papers/paper6_v1 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper6_v1.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper6_v1.tex > /dev/null && rm -f paper6_v1.aux paper6_v1.log paper6_v1.out)

reproduce-paper7:
	$(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python pipelines/paper7_neck_compartment_v1/analyze_neck_controls_study76.py --data-dir /var/tmp/paper7_neck_compartment_cache/extracted --out-json pipelines/paper7_neck_compartment_v1/study76_neck_controls_results.json

paper7-v1:
	mkdir -p /tmp/mpl_cfg && (cd papers/paper7_v1 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper7_v1.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper7_v1.tex > /dev/null && rm -f paper7_v1.aux paper7_v1.log paper7_v1.out)

reproduce-paper8:
	$(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python pipelines/paper8_patchseq_morpho_v1/analyze_patchseq_morpho_study81.py --data-dir $(ALPLAB_CONNECTOME_DATA_DIR) --cut-dir /var/tmp/paper8_patchseq_morpho_cache --out-json pipelines/paper8_patchseq_morpho_v1/study81_patchseq_morpho_results.json

paper8-v1:
	mkdir -p /tmp/mpl_cfg && (cd papers/paper8_v1 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper8_v1.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper8_v1.tex > /dev/null && rm -f paper8_v1.aux paper8_v1.log paper8_v1.out)

reproduce-paper9:
	$(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python pipelines/paper9_column_calibre_lca_v1/analyze_column_calibre_lca_dendritic_study97.py --out-json pipelines/paper9_column_calibre_lca_v1/study97_column_calibre_lca_results.json

paper9-v1:
	mkdir -p /tmp/mpl_cfg && (cd papers/paper9_v1 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) /var/tmp/microns_2p_lab/.venv/bin/python -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper9_v1.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper9_v1.tex > /dev/null && rm -f paper9_v1.aux paper9_v1.log paper9_v1.out)

papers-companion: paper5-v1 paper6-v1 paper7-v1 paper8-v1 paper9-v1

verify-zenodo-dryrun:
	$(THREAD_ENV) PYTHONPATH=src $(PYTHON) -W error::DeprecationWarning pipelines/validate_zenodo_companion_deposits.py --dry-run

VENV_PYTHON ?= /home/alp/dunyalab/.venv/bin/python

papers-consolidated-v3:
	mkdir -p /tmp/mpl_cfg && for d in paper1_v4 paper2_v4 paper3_v4 paper4_v3 paper5_v2; do (cd papers/$$d && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(VENV_PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error $$d.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error $$d.tex > /dev/null && rm -f $$d.aux $$d.log $$d.out); done

verify-consolidated-v3:
	$(THREAD_ENV) PYTHONPATH=src $(VENV_PYTHON) -W error::DeprecationWarning pipelines/validate_consolidated_5paper_portfolio.py
