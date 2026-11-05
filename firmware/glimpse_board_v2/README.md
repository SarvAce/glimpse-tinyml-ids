# glimpse_board_v2: measurement firmware

This firmware takes every on-board measurement in the paper.

One sketch covers all runs. Two switches at the top of `glimpse_board_v2.ino` choose the run:

| `MODE` | Run |
|---|---|
| 1 | Bench: warm latency of every stage, 30-reset cold series, footprint, five-vector check against the host |
| 2 | Stream: answers one CSV row per line; driven by `host/stream_compare.py` |
| 3 | Charge and energy: INA219 in the battery line; results are stored in flash and read back over USB |

`MODEL_20F` chooses the model:

- `0` is the deployed 18-feature model (`gradxinput_weights.h`, `scaler.h`, `test_vectors.h`).
- `1` is the 20-feature revision exported by NB30 (`model_20f.h`, `scaler_20f.h`, `features_20f.h`, `test_vectors_20f.h`).

The `tree_*.h` headers add the depth-10 decision tree used as a baseline.

| Folder or file | Contents |
|---|---|
| `host/stream_compare.py` | Streams the 4,000 held-out rows and compares every reply with the host |
| `host/save_report.py` | Saves a bench or energy report from the serial port and checks it |
| `host/stream_4000_18f.csv`, `host/stream_4000_20f.csv` | The held-out rows for each model, with the host's outputs |
| `host/logs/` | Per-row logs and summaries of the two stream runs |
| `logs/` | Bench and energy reports, compile sizes, OLED photos, Arduino settings |

The step-by-step procedure and the wiring are in [`docs/hardware.md`](../../docs/hardware.md).
