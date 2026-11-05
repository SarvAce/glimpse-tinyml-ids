# nbaiot_saved_models/ — SUPERSEDED, do not use

Everything in this folder is from the **NB 3 / NB 4 model-comparison stage** and predates
the model that actually ships. It is kept for provenance only. Nothing in the report, in
`PROJECT_RESULTS.md`, or in the firmware reads from here.

## Why it is superseded

| file | what it is | why not to use it |
|---|---|---|
| `scaler.pkl` | a `StandardScaler` from the comparison stage | **the dangerous one.** It is fitted on a different feature set from the 18 the board uses. The deployed scaler is `glimpse_wokwi_real/scaler.h`, and that is the only one that matches the flashed weights. |
| `selected_features.json` | NB 3's feature list | NB 3 selected the **unpruned top 30 by mutual information**. The deployed model uses **18** features selected with correlation pruning at 0.70. The two sets share only eight features. |
| `mlp_small.keras` etc. | Keras models from the comparison | not the exported model. The deployed weights are the 3,329 floats in `glimpse_wokwi_real/gradxinput_weights.h`. |
| `*_int8.tflite` | INT8 exports from that stage | superseded, and their reported metrics are withdrawn in any case — see below. |

## What to use instead

| you want | use |
|---|---|
| the deployed weights | `glimpse_wokwi_real/gradxinput_weights.h` (18-64-32-1, 3,329 params) |
| the deployed scaler | `glimpse_wokwi_real/scaler.h` |
| the deployed feature list and order | the `FEATURES[]` array in `glimpse_wokwi_real/glimpse_wokwi_real.ino` |
| the deployed INT8 artefact | `glimpse_wokwi_real/model_data.h` — linked, but exercised only by the boot benchmark; it never produces a verdict |
| the deployed model's measured scores | `deployed_model_check.json` (`26-deployed-model-check.ipynb`), and `PROJECT_RESULTS.md` §24 |

`26-deployed-model-check.ipynb` deliberately parses the headers rather than loading anything
from this folder, for exactly this reason.

## A note on the INT8 files

Every INT8 accuracy and false-alarm figure in this project is withdrawn, including any
produced from the `.tflite` files here. The shared evaluation helper cast to int8 without
clipping, so out-of-range inputs wrapped to the opposite sign instead of saturating; because
the wrap rate depends on each model's own scale and zero-point, the defect affects
comparisons between models as well as absolute values. Six notebooks are involved
(NB 3, 4, 19, 21, 22, 24). The **file sizes** stand; the metrics do not. See report §7.1 and
`PROJECT_RESULTS.md` §0.

---
Written 19 Oct 2026 as part of the integrity pass. If you are looking for a figure and it is
only available from this folder, it is not a figure the project should be quoting.
