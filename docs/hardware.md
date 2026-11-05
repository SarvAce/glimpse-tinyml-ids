# Hardware and board runs

![Measurement setup](../figures/fig_setup.png)

## Parts

| Part | Notes |
|---|---|
| ESP32-S3-DevKitC-1 (N16R8) | Xtensa LX7 at 240 MHz; Wi-Fi off |
| SH1106 OLED, 128×64, I²C (0x3C) | Shows the verdict, the top feature and run progress |
| INA219 current sensor, I²C (0x40), 0.1 Ω shunt | Used only for the charge and energy runs |
| 9 V battery | Used only for the charge and energy runs; USB unplugged |

## Wiring

| From | To |
|---|---|
| OLED and INA219 SDA | GPIO8 |
| OLED and INA219 SCL | GPIO9 |
| OLED and INA219 VCC | 3V3 |
| OLED and INA219 GND | GND |
| Battery + | INA219 VIN+ |
| INA219 VIN− | Board 5V pin |
| Battery − | Board GND |

## Arduino IDE

- Arduino-ESP32 core 3.3.12, board **ESP32S3 Dev Module**.
- Tools settings:
  - CPU Frequency 240 MHz (WiFi)
  - USB CDC On Boot: Enabled
  - Core Debug Level: None
  - Erase All Flash Before Sketch Upload: Disabled
  - The settings that were used are in `firmware/glimpse_board_v2/logs/tools_settings.png`.
- Libraries:
  - for all builds: Adafruit SH110X, Adafruit GFX, Adafruit BusIO and Adafruit INA219;
  - for `glimpse_wokwi_real` only: esp-tflite-micro.
- Python on the host: `pip install pyserial numpy`.

## The six board runs

Set the two switches at the top of `firmware/glimpse_board_v2/glimpse_board_v2.ino`, then upload. Run the commands from `firmware/glimpse_board_v2/host`, and close the Serial Monitor first.

| Run | `MODE` | `MODEL_20F` | Command after upload | Output |
|---|---|---|---|---|
| 1. Bench, 18 features | 1 | 0 | `python save_report.py --port COM5 --out ..\logs\run1_bench_18f.txt` | `logs/run1_bench_18f.txt` |
| 2. Bench, 20 features | 1 | 1 | `python save_report.py --port COM5 --out ..\logs\run2_bench_20f.txt` | `logs/run2_bench_20f.txt` |
| 3. Stream, 20 features | 2 | 1 | `python stream_compare.py --port COM5 --csv stream_4000_20f.csv` | `host/logs/stream_20f_*` |
| 4. Stream, 18 features | 2 | 0 | `python stream_compare.py --port COM5 --csv stream_4000_18f.csv` | `host/logs/stream_18f_*` |
| 5. Charge, 20 features | 3 | 1 | Battery run, then on USB: `python save_report.py --port COM5 --out ..\logs\run5_energy_20f.txt` | `logs/run5_energy_20f*.txt` |
| 6. Charge, 18 features | 3 | 0 | Battery run, then on USB: `python save_report.py --port COM5 --out ..\logs\run6_energy_18f.txt` | `logs/run6_energy_18f.txt` |

**Bench runs.** After upload the board restarts itself 30 times, which takes about 20 s. Each restart times the first explained pass before the model's code and weights are in the cache. The board then times every stage over 1,000 calls with the CPU cycle counter. `save_report.py` prints PASS when the five test vectors match the host and the timings are in the expected range.

**Stream runs.** `stream_compare.py` sends 4,000 held-out N-BaIoT rows in lock step. For every row it compares the board's verdict, probability, top feature and tree output with the host's. The host values for the 18-feature model are recomputed from the flashed `.h` files.

**Charge runs.**

1. Upload with USB connected.
2. Unplug USB and connect the battery through the INA219. The board measures five workloads (idle, verdict, explained verdict, 32-step Integrated Gradients, tree) in three rounds of 10 s windows. This takes about 4 minutes.
3. Photograph the OLED summary.
4. Disconnect the battery, reconnect USB and read the stored results with `save_report.py`. On USB the sensor sees no current, so the board does not measure again.

The battery voltage falls during a run. With the board's linear regulator the current, and therefore the charge per inference, does not depend on that voltage, so charge is the comparable quantity.

## Results of the runs

| | 18 features (deployed) | 20 features |
|---|---|---|
| Forward pass / backward pass, warm | 76.0 / 88.8 µs | 78.7 / 92.2 µs |
| Explained verdict, warm | 166.1 µs | 172.4 µs |
| Explained verdict, first pass after a reset | 686.8 µs | 713.2 µs |
| Integrated Gradients, 32 steps | 5,322.5 µs | 5,523.2 µs |
| Decision tree, depth 10 | 0.8 µs | 0.9 µs |
| Supply charge, verdict / explained verdict | 6.03 / 12.84 µC | 6.22 / 13.33 µC |
| Board vs host, 4,000 rows (verdict, top feature) | 4,000 / 4,000 | 4,000 / 4,000 |
| False alarms on 330 benign rows | 15 | 0 |

The raw reports are in `firmware/glimpse_board_v2/logs` and `firmware/glimpse_board_v2/host/logs`.

`firmware/glimpse_wokwi_real` holds the deployed demo firmware. Its live-dashboard tools are in `live/`, and the logs of the first board session (boot benchmark, first 4,000-row stream, power readings) are in `logs/`.

## Troubleshooting

| Message | Fix |
|---|---|
| `cannot use COM5 … Access is denied` | Close the Serial Monitor tab in the Arduino IDE |
| `No complete report arrived` | Open the Serial Monitor at 115200 baud, type `r` and press Enter, and copy the report |
| `MODEL_20F 1 needs model_20f.h …` | Copy the 20-feature headers next to the `.ino` |
| `The board has no saved energy results yet` | Do the battery part of the charge run first |
