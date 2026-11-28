# LFP-AD: Latent Future Predictability for Time Series Anomaly Detection

Official PyTorch implementation of **LFP-AD**, a self-supervised detector for
multivariate time series anomaly detection.

A CfC (closed-form continuous-time) student encoder reads the history up to a
prediction origin and predicts the near-future representation of an EMA teacher.
The centered cosine divergence between the prediction and the observed teacher
representation is used directly as the anomaly score. No anomaly labels,
negative samples or memory banks are needed.

<p align="center">
  <img src="figures/architecture.png" width="90%">
</p>

## Results

Five frozen checkpoints are included. Running `evaluate` on them reproduces:

| Dataset | Aff-F1 (%) | PA-F1 (%) |
| ------- | ---------: | --------: |
| SMD     | 77.12 | 86.99 |
| MSL     | 76.10 | 94.99 |
| SMAP    | 78.05 | 94.53 |
| SWaT    | 76.49 | 97.64 |
| PSM     | 82.44 | 96.33 |

## Requirements

```bash
conda env create -f environment.yml
conda activate lfpad-repro
```

The reported numbers were obtained with Python 3.9.25, PyTorch 2.4.0 (CUDA 12.4)
and a single RTX 4090. A CUDA GPU is required. Other GPUs or library versions
run with a warning and may give slightly different results.

## Data

SMD, MSL, SMAP and PSM can be downloaded from the
[Time-Series-Library data mirror](https://huggingface.co/datasets/thuml/Time-Series-Library)
(revision `2b66e59`). SWaT must be requested from
[iTrust, SUTD](https://www.sutd.edu.sg/itrust/itrust-labs/datasets) and cannot
be redistributed. See [DATA.md](DATA.md) for download links and file checks.

```text
dataset/
├── SMD/   SMD_train.npy  SMD_test.npy  SMD_test_label.npy
├── MSL/   MSL_train.npy  MSL_test.npy  MSL_test_label.npy
├── SMAP/  SMAP_train.npy SMAP_test.npy SMAP_test_label.npy
├── PSM/   train.csv  test.csv  test_label.csv
└── SWaT/  swat_train2.csv  swat2.csv
```

## Usage

Evaluate a provided checkpoint:

```bash
python reproduce.py evaluate --dataset MSL --data-root ./dataset --output outputs/MSL/eval
```

Train from scratch, then evaluate the new checkpoint:

```bash
python reproduce.py train --dataset MSL --data-root ./dataset --output outputs/MSL/train
python reproduce.py evaluate --dataset MSL --data-root ./dataset \
    --checkpoint outputs/MSL/train/MSL_checkpoint.pth --output outputs/MSL/eval-retrained
```

`--dataset` is one of `SMD`, `MSL`, `SMAP`, `SWAT`, `PSM`, and `--output` must be
a new directory. Hyperparameters for each dataset are in `configs/`. Other commands: `verify` (check file integrity),
`check-data` (check dataset files), `list` (print reference results).

## Notes

- Thresholds are calibrated on pooled training and unlabelled test scores,
  following the Anomaly Transformer / DCdetector evaluation code.
- Dataset-specific configurations were selected on test detection performance
  and then fixed. All results use seed 42.
- This repository covers the LFP-AD PA-F1 and Aff-F1 results. Baselines,
  ablations and the R-AUC-PR / VUS-PR columns of the paper are not included.

## Citation

The paper is under review. Citation information will be added here.

## Acknowledgements

We thank the authors of the following projects:
[CfC](https://github.com/raminmh/CfC),
[affiliation-metrics-py](https://github.com/ahstat/affiliation-metrics-py),
[Anomaly Transformer](https://github.com/thuml/Anomaly-Transformer),
[DCdetector](https://github.com/DAMO-DI-ML/KDD2023-DCdetector) and
[Time-Series-Library](https://github.com/thuml/Time-Series-Library).
The CfC and affiliation-metrics licenses are included in [licenses/](licenses/).

## License

The code and model checkpoints are released under the [MIT License](LICENSE).
Third-party components keep their own licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
