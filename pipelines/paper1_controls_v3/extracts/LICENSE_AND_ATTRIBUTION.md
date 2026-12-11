# Derived Connectome Subsets — Upstream CC-BY 4.0 Attribution & Licenses

The small derived tables in this directory (`edges_*.parquet`, `nodes_*.parquet`, `extract_*.json`) contain only connections incident to central-complex ring (`ER*`, `ExR*`) and ellipsoid-body columnar (`EL`, `EPG`, `PEN*`, `PEG`) neurons extracted by `../extract.py` (autapses removed, unthresholded). They are derived from the following open-access public connectome releases under **Creative Commons Attribution 4.0 International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)**:

1. **Hemibrain v1.2** — Scheffer, L. K. et al. (2020), *A connectome and analysis of the adult Drosophila central brain*, eLife 9:e57443 (`https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz`), Janelia Research Campus / FlyEM, licensed under CC BY 4.0.
2. **FlyWire v783 (FAFB)** — Dorkenwald, S. et al. (2024), *Neuronal wiring diagram of an adult brain*, Nature 634:124-138; Schlegel, P. et al. (2024), Nature 634:139-152 (`https://doi.org/10.5281/zenodo.10676866`), FlyWire Consortium, licensed under CC BY 4.0.
3. **MaleCNS v0.9** — Berg, S. et al. (2025), *Sexual dimorphism in the complete connectome of the Drosophila male central nervous system*, bioRxiv `10.1101/2025.10.09.680999` (`https://male-cns.janelia.org`), Janelia FlyEM / FlyConnectome, licensed under CC BY 4.0.
4. **BANC v888** — Bates, A. S. et al. (2025), *Distributed control circuits across a brain-and-cord connectome*, bioRxiv `10.1101/2025.07.31.667571` (`https://github.com/jasper-tms/the-BANC-fly-connectome`), BANC Consortium, licensed under CC BY 4.0.

Modifications made: filtered full whole-brain/CNS edge and node tables to central-complex ring/columnar subgraphs and computed whole-dataset total input degrees per retained node via `../extract.py`.
