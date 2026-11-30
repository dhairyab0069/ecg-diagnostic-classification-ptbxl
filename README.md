# ECG Diagnostic Classification (PTB-XL)

[![tests](https://github.com/dhairyab0069/ecg-diagnostic-classification-ptbxl/actions/workflows/tests.yml/badge.svg)](https://github.com/dhairyab0069/ecg-diagnostic-classification-ptbxl/actions/workflows/tests.yml)

A 1D ResNet that reads 12-lead ECGs from the public [PTB-XL](https://physionet.org/content/ptb-xl/) dataset and predicts five diagnostic labels: normal (NORM), heart attack (MI), ST/T change (STTC), conduction disturbance (CD) and hypertrophy (HYP). One ECG can have several labels.

## Data

PTB-XL: 21,799 ten-second, 12-lead ECGs. This project uses the 100 Hz version and the ECGs that have at least one label. The dataset's own 10 folds are used: 1-8 train, 9 validation, 10 test.

## Setup and run

```bash
pip install -e ".[dev]"
python scripts/download_data.py --rate 100     # about 0.5 GB
python scripts/train.py --config configs/default.yaml --seed 0
python scripts/aggregate.py runs/resnet1d_baseline
```

Any setting can be overridden from the command line, for example `--set train.epochs=10`. A GPU is recommended. On SLURM: `sbatch scripts/slurm_setup.sh` once, then `sbatch scripts/slurm_train.sh`.

## Tests

```bash
pytest
```

The tests run on CPU with synthetic data and need no download.

## Structure

```
configs/    model and training settings
src/ecg/    data, model, transforms, training loop, metrics
scripts/    train, aggregate, predict, plot, download, SLURM jobs
tests/      unit and pipeline tests
runs/       outputs of each run
```
