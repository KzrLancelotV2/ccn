#!/usr/bin/env bash
set -euo pipefail
cd /liuyunfan/kasra/ccn-vision-audio
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
.venv/bin/python -m pip check
.venv/bin/python -m compileall -q src scripts
.venv/bin/python scripts/smoke_test.py
.venv/bin/python scripts/verify_local_parity.py
.venv/bin/python scripts/index_audio.py
printf 'POST_SETUP_CHECKS_COMPLETE\n'
