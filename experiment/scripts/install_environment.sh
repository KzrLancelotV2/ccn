#!/usr/bin/env bash
set -euo pipefail
cd /liuyunfan/kasra/ccn-vision-audio
export PIP_CONFIG_FILE=/dev/null
unset PIP_EXTRA_INDEX_URL PIP_INDEX_URL
export PIP_CACHE_DIR="$PWD/cache/pip"
.venv/bin/python -m pip download --no-deps --dest "$PWD/cache/wheels" --index-url https://mirrors.aliyun.com/pypi/simple numpy==2.1.3 Pillow==11.1.0
.venv/bin/python -m pip install --no-index --find-links "$PWD/cache/wheels" 'torch==2.7.1+cu126' 'torchvision==0.22.1+cu126' 'torchaudio==2.7.1+cu126' numpy==2.1.3 Pillow==11.1.0
.venv/bin/python -m pip install --prefer-binary --index-url https://mirrors.aliyun.com/pypi/simple numpy==2.1.3 scipy==1.15.3 matplotlib==3.10.0 pandas==2.2.3 Pillow==11.1.0 requests==2.32.3 timm==1.0.15 yacs==0.1.8 torchlibrosa==0.1.0 librosa==0.11.0 soundfile==0.13.1 tqdm pyyaml scikit-learn einops tensorboard soundata huggingface_hub pytest wandb prettytable setproctitle
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > manifests/environment.lock.txt
.venv/bin/python -c 'import torch,torchvision,torchaudio; print(torch.__version__,torchvision.__version__,torchaudio.__version__); print("CUDA available",torch.cuda.is_available(),"devices",torch.cuda.device_count())'
printf 'ENVIRONMENT_COMPLETE\n'
bash scripts/post_setup.sh
