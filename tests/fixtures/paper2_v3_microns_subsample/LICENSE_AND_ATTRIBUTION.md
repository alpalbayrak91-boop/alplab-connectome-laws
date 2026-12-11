# MICrONS Fixed-Seed Subsample Fixture — Upstream CC BY 4.0 Attribution

The small deterministic subsample tables (`nodes_v_all.parquet`, `synapses_3d_all.parquet`; fixed seed `20261207`, `12` PTC + `12` DTC + `20` EXC presynaptic neurons) are derived from the public **MICrONS Consortium** mouse visual-cortex `minnie65_public` (`v1181/v1412`) release under **Creative Commons Attribution 4.0 International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)**:

- The MICrONS Consortium et al. (2025), *Functional connectomics spanning multiple areas of mouse visual cortex*, Nature 640:435-447 (`https://doi.org/10.1038/s41586-025-08790-w`, `https://www.microns-explorer.org`).

Modifications made: subsampled 44 proofread presynaptic neurons (capped at 180 synapses per neuron) and their postsynaptic targets + 60 layered reference excitatory somata to enable fast (<4 s) end-to-end CI verification of `pipelines/paper2_controls_v3/controls.py`.
