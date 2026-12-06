import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request

UA = 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'
DATA_DIR = '/var/tmp/frontier_pilot_wave10_data'
os.makedirs(DATA_DIR, exist_ok=True)

LOCAL_SYMLINK = '/home/alp/workspace/work/frontier_pilot_wave10/data'
if not os.path.exists(LOCAL_SYMLINK):
    os.symlink(DATA_DIR, LOCAL_SYMLINK)

# Copy useful small tables already on /var/tmp/dimorphic_aday2
for fn in ['dnan_cluster_function_20260509.csv', 'receptors_by_type.csv', 'annotations_783.tsv']:
    src = os.path.join('/var/tmp/dimorphic_aday2', fn)
    dst = os.path.join(DATA_DIR, fn)
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.copy2(src, dst)

URLS = {
    'mcns_v09_annot.feather': 'https://storage.googleapis.com/flyem-male-cns/v0.9/connectome-data/flat-connectome/body-annotations-male-cns-v0.9-minconf-0.5.feather',
    'mcns_v09_nt.feather': 'https://storage.googleapis.com/flyem-male-cns/v0.9/connectome-data/flat-connectome/body-neurotransmitters-male-cns-v0.9.feather',
    'mcns_v09_weights.feather': 'https://storage.googleapis.com/flyem-male-cns/v0.9/connectome-data/flat-connectome/connectome-weights-male-cns-v0.9-minconf-0.5.feather',
    'banc_888_meta.feather': 'https://storage.googleapis.com/lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888/banc_888_meta.feather',
    'banc_888_edgelist.feather': 'https://storage.googleapis.com/lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888/banc_888_edgelist_simple_v2.feather',
    'cell_types_specimen_details.csv': 'http://celltypes.brain-map.org/cell_types_specimen_details.csv',
    'patchseq_meta_human_berg2021.csv': 'https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68d0a087da52fbe0aa1b9378_20200625_patchseq_metadata_human.csv',
    'patchseq_meta_mouse_gouwens2020.csv': 'https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68d61b068b5cfcfd77c92050_20200711_patchseq_metadata_mouse.csv',
    'kalmbach2021_human_l5_ephys.xls': 'https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68d61df485f42953720171cd_aibs_ephys_from_human_l5-pyr_patch-seq.xls',
    'kalmbach2021_human_l5_genes.csv': 'https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68d61e0f0375241721810674_gene_expression_matrix_human_patch-seq_l5_pyramidal.csv',
    'berg2021_human_mouse_ephys.csv': 'https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/human_mouse_ephys_all_0127.csv',
    'berg2021_human_L23_raw.csv': 'https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/All_L23_Lockdown_all_raw_features.csv',
    'berg2021_mouse_L23_raw.csv': 'https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/All_Mouse_Cells_Lockdown_All_raw_features.csv',
    'berg2021_frem_genes_depth.csv': 'https://raw.githubusercontent.com/AllenInstitute/patchseq_human_L23/master/data/frem_genes_depth.csv',
    'exc2026_cross_species_ephys.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/human/electrophysiology/features_cross_species/20260908/ephys_features.csv',
    'exc2026_human_ephys.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/human/electrophysiology/features/20260807/ephys_features.csv',
    'exc2026_human_meta.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/human/metadata/20260807/human_metadata.csv',
    'exc2026_human_dendrite.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/human/morphology/dendrite/20260712/RawFeatureWide.csv',
    'exc2026_macaque_ephys.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/macaque/electrophysiology/20260908/ephys_features.csv',
    'exc2026_macaque_meta.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/macaque/metadata/20260722/macaque_metadata.csv',
    'exc2026_macaque_dendrite.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/macaque/morphology/dendrite/20260722/RawFeatureWide.csv',
    'exc2026_mouse_ephys.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/mouse/electrophysiology/20260908/ephys_features.csv',
    'exc2026_mouse_meta.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/mouse/metadata/20260826/mouse_metadata.csv',
    'exc2026_mouse_dendrite.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_excitatory/main/data/mouse/morphology/dendrite/20260826/RawFeatureWide.csv',
    'LeeDalley_ephys_fx.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/master/data/LeeDalley_ephys_fx.csv',
    'LeeDalley_meta_v2.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/master/data/LeeDalley_manuscript_metadata_v2.csv',
    'LeeDalley_morpho.csv': 'https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/master/data/LeeDalley_morpho_features.csv',
    'scala_m1_ephys.csv': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_ephys_features.csv',
    'scala_m1_phys_temp_ephys.csv': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_phys_temp_ephys_features.csv',
    'scala_m1_meta.csv': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_meta_data.csv',
    'scala_m1_phys_temp_meta.csv': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_phys_temp_meta_data.csv',
    'scala_m1_morph.csv': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_morph_features.csv',
    'scala_ion_channels.csv': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/ion-channel-genes-group-177.csv',
    'scala_m1_exon_counts.csv.gz': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_exon_counts.csv.gz',
    'scala_m1_phys_temp_exon_counts.csv.gz': 'https://raw.githubusercontent.com/berenslab/mini-atlas/master/data/m1_patchseq_phys_temp_exon_counts.csv.gz',
}

def fetch_one(item):
    name, url = item
    dst = os.path.join(DATA_DIR, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 100:
        return f'SKIP {name} ({os.path.getsize(dst)})'
    tmp = dst + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, 'wb') as out:
        shutil.copyfileobj(resp, out, length=4*1024*1024)
    os.replace(tmp, dst)
    return f'OK {name} ({os.path.getsize(dst)})'

if __name__ == '__main__':
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_one, URLS.items()):
            print(res, flush=True)
    print(f'ALL_DONE in {time.time()-t0:.2f}s')
