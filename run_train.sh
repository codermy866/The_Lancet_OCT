#!/bin/bash
# Lancet Primary Care Demo - Training
# OCT + Clinical dual-modal for cervical lesion triage
set -e
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
echo ">>> Lancet Primary Care Demo - OCT + Clinical"
python training/train.py "$@"
