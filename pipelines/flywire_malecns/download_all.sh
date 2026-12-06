#!/usr/bin/env bash
set -euo pipefail
cd /var/tmp/dimorphic_aday2
UA='Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'

dl() {
  local out="$1"
  local url="$2"
  if [ -s "$out" ]; then
    echo "SKIP $out ($(stat -c%s "$out"))"
    return 0
  fi
  echo "START $out"
  curl -sS -L --retry 4 -A "$UA" -o "${out}.part" "$url"
  mv "${out}.part" "$out"
  echo "DONE $out ($(stat -c%s "$out"))"
}

dl annotations_783.tsv 'https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv' &
dl mcns_fw_edge_comp.feather 'https://raw.githubusercontent.com/flyconnectome/2025malecns/main/supplemental_data/mcns_fw_edge_comp.feather' &
dl mcns_fw_edge_comp_mappings.json 'https://raw.githubusercontent.com/flyconnectome/2025malecns/main/supplemental_data/mcns_fw_edge_comp_mappings.json' &
dl dnan_cluster_function_20260509.csv 'https://raw.githubusercontent.com/flyconnectome/2025malecns/main/supplemental_data/dnan_cluster_function_20260509.csv' &
dl mcns_lvl_6_hsbm_communities.feather 'https://raw.githubusercontent.com/flyconnectome/2025malecns/main/supplemental_data/mcns_lvl_6_hsbm_communities.feather' &
dl gt_data.csv 'https://raw.githubusercontent.com/flyconnectome/drosophila_neurotransmitters/main/gt_data.csv' &
dl gt_np_data.csv 'https://raw.githubusercontent.com/flyconnectome/drosophila_neuropeptides/main/gt_np_data.csv' &
dl body-annotations-male-cns-v0.9-minconf-0.5.feather 'https://storage.googleapis.com/flyem-male-cns/v0.9/connectome-data/flat-connectome/body-annotations-male-cns-v0.9-minconf-0.5.feather' &
dl body-neurotransmitters-male-cns-v0.9.feather 'https://storage.googleapis.com/flyem-male-cns/v0.9/connectome-data/flat-connectome/body-neurotransmitters-male-cns-v0.9.feather' &
wait

dl connectome-weights-male-cns-v0.9-minconf-0.5.feather 'https://storage.googleapis.com/flyem-male-cns/v0.9/connectome-data/flat-connectome/connectome-weights-male-cns-v0.9-minconf-0.5.feather' &
dl proofread_connections_783.feather 'https://zenodo.org/api/records/10676866/files/proofread_connections_783.feather/content' &
wait
echo 'ALL_DOWNLOADS_COMPLETE'
