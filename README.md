# GLIMPSE: explainable TinyML intrusion detection on an ESP32-S3

This repository holds the code, notebooks with their outputs, results, firmware and board logs for the paper:

> **Explaining every verdict on a microcontroller: cost, validity and failure modes of a gradient-attributed TinyML intrusion detector**
> Sarvesh Dungarwal, Priyanka V. Deshmukh, Nivedita Mishra, Shrikrishna Kolhar
> Symbiosis Institute of Technology, Pune Campus, Symbiosis International (Deemed University), Pune, India

GLIMPSE is a 3,329-parameter multilayer perceptron that detects IoT botnet traffic (N-BaIoT) on an ESP32-S3 microcontroller. It explains every verdict on the board with gradient saliency, computed by one analytic backward pass. The project measures what that explanation costs, whether it is valid, and where the detector fails.

## Contents

- [Results at a glance](#results-at-a-glance)
- [Repository map](#repository-map)
- [Notebooks](#notebooks)
- [Datasets](#datasets)
- [How to reproduce](#how-to-reproduce)
- [Hardware](#hardware)
- [Citation](#citation)
- [License](#license)

## Results at a glance

| On the ESP32-S3 (240 MHz) | 18 features (deployed) | 20 features (revision) |
|---|---|---|
| Verdict (forward pass) | 76.0 µs | 78.7 µs |
| Verdict + saliency explanation | 166.1 µs | 172.4 µs |
| Same, first pass after a reset | 686.8 µs | 713.2 µs |
| Integrated Gradients, 32 steps | 5,322.5 µs | 5,523.2 µs |
| Supply charge, verdict / explained verdict | 6.03 / 12.84 µC | 6.22 / 13.33 µC |
| Board vs host on 4,000 held-out rows (verdict, top feature) | 4,000 / 4,000 | 4,000 / 4,000 |
| False alarms on the 330 benign rows of that stream | 15 | 0 |
| False alarms on 457,471 benign rows outside every sample (flashed weights) | 3.48% | 0.13% |

![Cost of an explanation on the board](figures/fig_cost.png)

Other findings, with the notebooks behind them:

- **Validity.**
  - Gradient×Input and Integrated Gradients fail model- and data-randomisation tests.
  - Plain saliency passes, including on the weights flashed to the board (NB17, NB27, NB29, NB30).
- **Duplicates.**
  - Held-out-family tests contain no exact copies of the withheld family, and near-copies of the stealthy families are rare (none on CICIoT2023, 1.4% for NF-BoT-IoT-v2 reconnaissance).
  - Random splits of NF-BoT-IoT-v2 are largely copies: recall falls from 0.994 to 0.966 on a duplicate-free split (NB28, NB29).
- **Unseen attack families.**
  - Withheld volumetric families are detected (CICIoT2023 recall 0.970) and stealthy ones are missed (0.067).
  - No remedy for the network reaches more than 0.258 at a 1% false-alarm budget (NB21, NB22, NB25).
  - A depth-10 decision tree does better on some families, but not on every dataset; 35 of 36 paired tests over three seeds are significant after Holm correction (NB29, NB30, NB31).
- **Where the false alarms come from.**
  - The 0.70 correlation-pruning threshold was chosen on F1, which barely registers false alarms: the benign FPR is 0.18% at 0.95 and 3.16% at 0.70 (NB32).
  - In an exploratory add-one study on the test split, adding one long-window jitter feature (`HH_jit_L0.01_mean`) to the deployed 18 lowers the FPR from 3.16% to 0.34%, almost all of the gap to the 20-feature revision (NB33).
  - A corrected training loop (stopping on the class-weighted validation loss) lowers the 18-feature FPR from 3.18% to 2.60%; dropout lowers the 20-feature revision's from 0.28% to 0.12% (five seeds, not flashed) (NB32, NB33).

## Repository map

| Folder | Contents |
|---|---|
| [`notebooks/`](notebooks) | All Kaggle notebooks, NB01 to NB33, with their outputs. [`archive/pre-fix/`](notebooks/archive/pre-fix) holds earlier versions that later notebooks corrected |
| [`results/`](results) | CSV and JSON outputs, one folder per notebook (`nb03`, `nb04`, `nb19`–`nb33`) |
| [`models/`](models) | Saved Keras and INT8 TFLite models, scaler and selected features of the model comparison |
| [`firmware/glimpse_wokwi_real/`](firmware/glimpse_wokwi_real) | Deployed firmware (verdict + saliency on the board, OLED dashboard), live-demo host tools in `live/`, logs of the first board session |
| [`firmware/glimpse_board_v2/`](firmware/glimpse_board_v2) | Measurement firmware for bench, stream and charge runs; host scripts; all logs, reports and OLED photos |
| [`firmware/early/`](firmware/early) | Earlier firmware: TFLite Micro arena probe and the first Gradient×Input build |
| [`figures/`](figures) | `make_figs.py`, which draws the paper's figures from `results/`, and the figures as PDF |
| [`docs/`](docs) | Hardware setup, wiring and the board-run procedure |

## Notebooks

All notebooks ran on Kaggle. Each one begins with a cell that lists its inputs.

| Notebook | What it does | Results |
|---|---|---|
| [NB01](notebooks/nb01_nbaiot-ids-dry-run-20000.ipynb) | Pipeline dry run on 20,000 N-BaIoT rows | – |
| [NB02](notebooks/nb02_nbaiot-ids-baseline-3000.ipynb) | First model comparison on a small sample | – |
| [NB03](notebooks/nb03_nbaiot-ids-baseline-60000.ipynb) | Model comparison (MLP, CNN, GRU, autoencoder) on 60,000 rows per device; INT8 export sizes | [`nb03`](results/nb03) |
| [NB04](notebooks/nb04_nbaiot-ids-generalization-capacity-60000.ipynb) | Capacity and feature-count trade-offs; first leave-one-device-out | [`nb04`](results/nb04) |
| [NB06](notebooks/nb06_nbaiot-ids-gradient-x-input-xai.ipynb) | Gradient×Input attributions | – |
| [NB07](notebooks/nb07_nbaiot-ids-preprocess-architecture-diagnostic.ipynb) | Preprocessing and architecture diagnostics | – |
| [NB08](notebooks/nb08_nbaiot-ids-xai-scorecard.ipynb) | Explanation scorecard | – |
| [NB09](notebooks/nb09_nbaiot-ids-grad-x-input-hardware-export.ipynb) | Export of a Gradient×Input model to C headers | – |
| [NB11](notebooks/nb11_nbaiot-ids-grad-x-input-export-mlp-small.ipynb) | Training and export of the deployed 18-feature model | – |
| [NB13](notebooks/nb13_nbaiot-ids-xai-scorecard-mlp-small.ipynb) | Explanation scorecard of the deployed model | – |
| [NB14](notebooks/nb14_nbaiot-ids-feature-gate-xai-exploration.ipynb) | Feature-gate explanation exploration | – |
| [NB15](notebooks/nb15_nbaiot-ids-tabular-attention-uag.ipynb) | Tabular attention exploration | – |
| [NB16](notebooks/nb16_nbaiot-ids-leakage-safe-eval.ipynb) | Temporal split and leave-one-device-out | – |
| [NB17](notebooks/nb17_nbaiot-ids-xai-validity.ipynb) | Explanation validity battery: randomisation, deletion/insertion, SHAP agreement | – |
| [NB18](notebooks/nb18_nbaiot-ids-unseen-attack-distillation.ipynb) | Cross-family generalisation and distillation | – |
| [NB19](notebooks/nb19_nbaiot-ids-qat-vs-ptq.ipynb) | Quantisation-aware training vs post-training INT8 | [`nb19`](results/nb19) |
| [NB19b](notebooks/nb19b_nbaiot-ids-multiseed-stability.ipynb) | Five-seed stability of cross-family results | – |
| [NB20](notebooks/nb20_nbaiot-ids-adversarial-robustness.ipynb) | FGSM/PGD evasion and adversarial training | [`nb20`](results/nb20) |
| [NB21](notebooks/nb21_ciciot2023-glimpse-validation.ipynb) | Recipe on CICIoT2023; leave-one-family-out | [`nb21`](results/nb21) |
| [NB22](notebooks/nb22_nfbotiotv2-glimpse-validation.ipynb) | Recipe on NF-BoT-IoT-v2; leave-one-family-out; INT8 grid | [`nb22`](results/nb22) |
| [NB23](notebooks/nb23_nfv2-zeroshot-cross-dataset.ipynb) | Zero-shot transfer between the four NetFlow v2 datasets | [`nb23`](results/nb23) |
| [NB24](notebooks/nb24_nfbotiotv2-qat-vs-ptq-heavytail.ipynb) | INT8 calibration and heavy-tailed features on NF-BoT-IoT-v2 | [`nb24`](results/nb24) |
| [NB25](notebooks/nb25_ciciot2023-shortcut-fullrun.ipynb) | Unseen-family failure diagnosis and the eight-arm remedy study ([exploration](notebooks/nb25_ciciot2023-shortcut-diagnosis-remedies.ipynb)) | [`nb25`](results/nb25) |
| [NB26](notebooks/nb26_deployed-model-check.ipynb) | Flashed weights scored on the full test split; saliency stability | [`nb26`](results/nb26) |
| [NB27](notebooks/nb27_row-order-and-deployed-xai-validity.ipynb) | Row-order evidence; randomisation tests on the flashed weights | [`nb27`](results/nb27) |
| [NB28](notebooks/nb28_paper-data-integrity-checks.ipynb) | Exact-duplicate audit and re-scoring on never-seen rows | [`nb28`](results/nb28) |
| [NB29](notebooks/nb29_paper-strengthening-experiments.ipynb) | Duplicate-free splits, leave-one-device-out re-scoring, zero-shot re-fit, validity on three datasets, baselines, false-alarm factorial | [`nb29`](results/nb29) |
| [NB30](notebooks/nb30_board-exports-and-solidity.ipynb) | 20-feature revision and board exports; tree and forest baselines with paired tests; transfer attack; near-duplicates | [`nb30`](results/nb30) |
| [NB31](notebooks/nb31_confirmatory-fpr-and-seeded-tests.ipynb) | Flashed models on 5.98 million N-BaIoT rows outside every sample (confirmatory false-alarm test); tree-vs-network tests at all three seeds | [`nb31`](results/nb31) |
| [NB32](notebooks/nb32_dl-methodology-checks.ipynb) | Deep-learning methodology checks: correlation-threshold sweep, training loop (bias initialisation, weighted validation loss, epoch budget, He initialisation), capacity and regularisation, logistic-regression baseline, calibration, ReLU diagnostics, feature-selection stability, determinism, per-device autoencoder | [`nb32`](results/nb32) |
| [NB33](notebooks/nb33_fpr-source-and-20f-fixes.ipynb) | Source of the 18-feature false alarms: ten selection re-draws, add-one-feature study, recall at matched false-alarm budgets, corrected training loop and dropout on the 20-feature revision | [`nb33`](results/nb33) |

NB05, NB10 and NB12 were firmware builds; they are in [`firmware/early/`](firmware/early).

Notes on five notebooks:

- **NB13** prints early timing estimates (about 1.58 ms for the INT8 forward pass and 4.1 ms for forward plus backward). They predate the board measurements; the measured values are in [`firmware/glimpse_board_v2/logs`](firmware/glimpse_board_v2/logs).
- **NB19 and NB19b** disagree on cross-family quantisation-aware training. NB19 (longer training, its own split) reaches 0.994 recall on all three seeds; NB19b's five seeds give 0.659 ± 0.188. The paper reports both.
- **NB23** was saved without outputs. Its results are the two files in [`results/nb23`](results/nb23); the three-seed re-run in NB29 has full outputs.
- **NB32 and NB33** each export board headers (`results/nb32/board_export_fixed`, `results/nb33/board_export_20f_v2`) for models trained with the corrected loop. These were **not flashed**; every board measurement uses the weights exported by NB30. Each notebook prints its decision rules before any result and ends with a verdict table (`nb32_verdicts.md`, `nb33_verdicts.md`).

## Datasets

The datasets are public and are not copied here. Attach them to the notebooks as Kaggle inputs.

| Dataset | Kaggle | Used in |
|---|---|---|
| N-BaIoT | [mkashifn/nbaiot-dataset](https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset) | NB01–NB20, NB26–NB33 |
| CICIoT2023 | [madhavmalhotra/unb-cic-iot-dataset](https://www.kaggle.com/datasets/madhavmalhotra/unb-cic-iot-dataset) | NB21, NB25, NB28–NB31 |
| NF-BoT-IoT-v2 | [dhoogla/nfbotiotv2](https://www.kaggle.com/datasets/dhoogla/nfbotiotv2) | NB22–NB24, NB28–NB31 |
| NF-UNSW-NB15-v2 | [dhoogla/nfunswnb15v2](https://www.kaggle.com/datasets/dhoogla/nfunswnb15v2) | NB23, NB28, NB29 |
| NF-ToN-IoT-v2 | [dhoogla/nftoniotv2](https://www.kaggle.com/datasets/dhoogla/nftoniotv2) | NB23, NB28, NB29 |
| NF-CSE-CIC-IDS2018-v2 | [dhoogla/nfcsecicids2018v2](https://www.kaggle.com/datasets/dhoogla/nfcsecicids2018v2) | NB23, NB28, NB29 |

## How to reproduce

1. **Notebooks.**
   1. Import a notebook into Kaggle.
   2. Add the datasets listed above as inputs.
   3. Choose a GPU accelerator and use *Save Version → Save & Run All*. Outputs are written to `/kaggle/working`; the copies here are in `results/`.
2. **Figures.** Run `python figures/make_figs.py` (needs numpy, pandas and matplotlib). It reads `results/` and writes every figure to `figures/` as PDF and PNG.
3. **Board.** Follow [`docs/hardware.md`](docs/hardware.md). It covers parts, wiring, Arduino settings and the six board runs. The two host scripts compare the board with the host and check each report.

## Hardware

ESP32-S3-DevKitC-1 (N16R8), an SH1106 OLED and an INA219 current sensor on one I²C bus, and a 9 V battery for the charge runs. Wiring, parts and settings are in [`docs/hardware.md`](docs/hardware.md).

![Measurement setup](figures/fig_setup.png)

## Citation

The paper is under review. Until it is published, please cite the repository using [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own licences.
