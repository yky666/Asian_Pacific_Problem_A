#!/usr/bin/env bash
set -euo pipefail

gpu_python="${1:?Pass the existing CUDA Python interpreter}"
workspace=runs/a2_geoid_pipeline_v1
prepared=runs/a2_geoid_packed_holdout_v1
download=runs/a2_geoid_test_download_v1/download_result.json
control=runs/a2_geoid_control_v1
transfer=runs/a2_geoid_transfer_v1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

while [[ ! -s "$prepared/prep.json" || ! -s "$transfer/test_comparison.json" ]]; do
    if [[ -s "$download" ]]; then
        .venv/bin/python -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="COMPLETE"' "$download"
    fi
    sleep 30
done
test -f "$control/test_comparison.json"
if [[ ! -f "$workspace/public_holdout/summary.json" ]]; then
    "$gpu_python" src/a2/score_geoid_event_holdout.py runs/a2_ai_research_v1 "$control" "$transfer" "$prepared" "$workspace/public_holdout"
fi
.venv/bin/python src/a2/summarize_geoid_comparison.py "$control" "$transfer" "$workspace/public_holdout/summary.json" "$workspace/paired_comparison.json"
echo 'FULL_COMPARISON_COMPLETE'
