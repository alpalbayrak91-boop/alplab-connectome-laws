# Reproducible build, test, formal algebraic check, and full-data recomputation targets
PYTHON ?= python3
LEAN ?= /home/alp/.elan/bin/lean
THREAD_ENV = OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

ALPLAB_PAPER1_DATA_DIR ?= /var/tmp/paper1_wave11
ALPLAB_MICRONS_DATA_DIR ?= /var/tmp/microns_2p_lab
ALPLAB_NEUROPIXELS_DATA_DIR ?= /var/tmp/neuropixels_lab
ALPLAB_CONNECTOME_DATA_DIR ?= /var/tmp/frontier_pilot_wave10_data

.PHONY: test test-e2e-subsamples verify-lean check-full-data download-full-data \
	reproduce-paper1 reproduce-paper2 reproduce-paper3 reproduce-paper4 reproduce-paper3-v2 reproduce-paper4-v2 reproduce-full figures papers papers-v2

test:
	$(THREAD_ENV) PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

test-e2e-subsamples:
	$(THREAD_ENV) PYTHONPATH=src $(PYTHON) -m unittest tests/test_end_to_end_subsamples.py -v

verify-lean:
	$(LEAN) --trust=0 -DwarningAsError=true formal/BilinearConnectomeGateSoundness.lean
	$(LEAN) --trust=0 -DwarningAsError=true formal/MicronsDelayClampAndCalciumFilterSoundness.lean
	$(LEAN) --trust=0 -DwarningAsError=true formal/InductiveAllometricResonanceAndBottleneckSoundness.lean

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

reproduce-paper3-v2:
	$(PYTHON) pipelines/download_all_full_data.py --paper 3 --download
	$(THREAD_ENV) PYTHONPATH=/var/tmp/w10_py ALPLAB_CONNECTOME_DATA_DIR=$(ALPLAB_CONNECTOME_DATA_DIR) $(PYTHON) pipelines/patchseq_controls_v2/controls_p3.py

reproduce-paper4-v2:
	$(PYTHON) pipelines/download_all_full_data.py --paper 4 --download
	$(THREAD_ENV) $(PYTHON) pipelines/neck_controls_claude/controls.py mcns 5 && $(THREAD_ENV) $(PYTHON) pipelines/neck_controls_claude/controls.py banc 5

papers-v2:
	mkdir -p /tmp/mpl_cfg && cd papers/paper3_v2 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper3_v2.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper3_v2.tex > /dev/null && rm -f paper3_v2.aux paper3_v2.log paper3_v2.out
	mkdir -p /tmp/mpl_cfg && cd papers/paper4_v2 && MPLCONFIGDIR=/tmp/mpl_cfg $(THREAD_ENV) $(PYTHON) -s make_tables_figs.py && pdflatex -interaction=nonstopmode -halt-on-error paper4_v2.tex > /dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper4_v2.tex > /dev/null && rm -f paper4_v2.aux paper4_v2.log paper4_v2.out
