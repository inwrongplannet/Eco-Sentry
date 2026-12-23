# 00 Setup

## Machine / environment
- Date: 2026-12-21
- Host: macOS-27.2.1 arm64 (Darwin), 10 CPU cores
- RAM: 16 GB total. At check: ~3.5 GB active, ~2.1 GB wired, ~6.2 GB compressed, ~3.6 GB inactive, ~0.1 GB free (vm_stat). **Borderline for EXP-5** (task notes EXP-5 peak 10.9 GB; earlier run OOM-killed). Proceeding per user confirmation; running one job at a time.
- Python (used): 3.13.15 (`/Users/kavyaanimi/Downloads/ECOO/.venv/bin/python`)
- Packages (venv): numpy 2.5.4, scipy 1.18.1, h5py 3.16.0, cryptography 50.0.2, matplotlib 3.11.2, pytest 9.1.1
  - NOTE: task requested Python 3.12 + numpy 1.26.4/scipy 1.16.3/h5py 3.11.0/cryptography 47.0.0/matplotlib 3.10.8/pytest 9.0.2; local venv differs (user chose to proceed).

## Repo
- Source: https://github.com/inwrongplannet/Eco-Sentry, base commit `ddf73d3e2bed784483b66692a2ed2eb0ac36392f`
- Working branch: `fix/corrected-eval-rerun` (local only, no push)

## Datasets (local, no download)
- ESC-50: `datasets/ESC-50` (2000 clips, 44.1kHz mono 16-bit WAV). Folds 1-5 present (400/ fold). Mapped categories present (40 each): chainsaw, engine, car_horn, train, airplane, helicopter, wind, rain, crickets, chirping_birds, crackling_fire, thunderstorm. No gunshot category.
- UrbanSound8K: `datasets/UrbanSound8K` (8732 clips). `UrbanSound8K.csv` + fold1..fold10 present (873/888/925/990/936/823/838/806/816/837). Mapped: gun_shot 374, car_horn 429, engine_idling 1000, siren 929, air_conditioner 1000, street_music 1000.
- FSC-22: `datasets/FSC22_new` (2025 clips). `Metadata/Metadata V1.0 FSC22.csv` + `Audios/`. No official fold column. Columns: Source File Name, Dataset File Name, Class ID, Class Name. Mapped (per existing loader): Chainsaw 75 (Class ID 11), Gunshot 75 (Class ID 15). Source recording IDs are 1:1 with clips for Chainsaw/Gunshot (unique source names == clip count); source names retained for leakage checking/grouping.

## Baseline tests
- `pytest -q` (venv python, on base code): **145 passed in 27.24s**.

## Notes / risks
- No mid-run training checkpoint existed in base code; will be added (weights/optimizer/RNG/best/patience) + resume-skip logic per run.
- Training will be run detached with logs on disk, one job at a time.
