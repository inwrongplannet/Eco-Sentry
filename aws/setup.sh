#!/usr/bin/env bash
# Runs on the server once: swap, pinned Python packages, tests.
set -euo pipefail
[ -f /swapfile ] || { sudo fallocate -l 8G /swapfile; sudo chmod 600 /swapfile; sudo mkswap -q /swapfile; sudo swapon /swapfile; }
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv >/dev/null
python3 -m venv ~/venv
~/venv/bin/pip -q install numpy==1.26.4 scipy==1.16.3 h5py==3.11.0 cryptography==47.0.0 matplotlib==3.10.8 pytest==9.0.2 pytest-xdist==3.9.0 numba==0.68.1
cd ~/ecosentry && ~/venv/bin/python -m pytest -q -n 2
~/venv/bin/pip freeze > ~/work/package_versions.txt
