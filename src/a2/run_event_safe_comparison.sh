#!/usr/bin/env bash
set -euo pipefail

gpu_python="${1:?Pass the existing CUDA Python interpreter}"
archive=runs/a2_ai_research_v1
control=runs/a2_geoid_control_v1
prepared=runs/a2_geoid_packed_v1
pretrained=runs/a2_geoid_pretrained_v1
transfer=runs/a2_geoid_transfer_v1
download=runs/a2_geoid_public_download_v1/download_result.json
export PYTHONPATH="src/a1:src/a2:src/quality_checks:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

evaluate() {
    local arguments=(
        "$1" "$archive"
        data/processed/a2_candidate_a_v1 data/meta/a1_preparation_v1/candidate_A_within_regions.csv
        data/meta/attachment1_audit_v1/manifest.csv data/raw/worldcover_2021_v200 "$2"
    )
    .venv/bin/python src/a2/evaluate_geoid_comparison.py "${arguments[@]}"
}

score_attachment() {
    local arm="$1"
    if [[ ! -f "$arm/val_comparison.json" ]]; then
        evaluate freeze "$arm"
    fi
    if [[ ! -f "$arm/test_comparison.json" ]]; then
        "$gpu_python" src/a2/train_event_safe_comparison.py test "$archive" "$archive/tensors" "$arm" --initial "$arm/checkpoint.pt"
        evaluate test "$arm"
    fi
}

test -f "$control/train.json"
score_attachment "$control"

while [[ ! -s "$prepared/prep.json" ]]; do
    if [[ -s "$download" ]]; then
        .venv/bin/python -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="COMPLETE"' "$download"
    fi
    sleep 30
done

if [[ ! -f "$pretrained/train.json" ]]; then
    "$gpu_python" src/a2/train_event_safe_comparison.py public "$archive" "$prepared" "$pretrained"
fi
if [[ ! -f "$transfer/train.json" ]]; then
    "$gpu_python" src/a2/train_event_safe_comparison.py finetune "$archive" "$archive/tensors" "$transfer" --initial "$pretrained/checkpoint.pt"
fi
score_attachment "$transfer"
echo 'FULL_ATTACHMENT_PAIR_COMPLETE'
