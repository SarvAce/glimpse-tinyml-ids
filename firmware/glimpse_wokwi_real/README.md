# GLIMPSE — on-device explainable IDS (ESP32-S3)

Runs the adopted model (MLP-small 64→32→1, 18 N-BaIoT features) on a real
ESP32-S3: a single FP32 forward pass + analytic backward pass, ranked by saliency
(|∂z/∂x|). The INT8 TFLite model is linked but only exercised by the boot
benchmark; it does not produce a verdict in the shipped build. With a
1.3" **SH1106** OLED showing verdict + top-attributed feature + latency. The
firmware also scores itself on a labelled stream (on-device confusion matrix).

## Files
- `glimpse_wokwi_real.ino` — firmware (toggles at top: `STREAM_MODE` / `ENERGY_MODE` / `OPTIMIZED`)
- `scaler.h` — on-device StandardScaler (18 features)
- `model_data.h` — INT8 TFLite model (boot benchmark only; not on the verdict path)
- `gradxinput_weights.h` — FP32 weights (deployed forward pass + analytic backward)
- `test_vectors.h` — 5 real standardized test vectors
- `libraries.txt` — Arduino libraries to install
- `diagram.json` — wiring reference
- `live/` — host-side live pipeline **and the demo runbook (`live/HARDWARE_PROOF.md`)**

## Wiring (USB only)
OLED (SH1106, I²C): **SDA→GPIO8, SCL→GPIO9, VCC→3V3, GND→GND**.
No battery / INA219 needed for the demo build (`ENERGY_MODE 0`).

## Build & flash (Arduino IDE)
1. Library Manager: **esp-tflite-micro, Adafruit SH110X, Adafruit GFX, Adafruit BusIO**.
   (Adafruit INA219 only if you set `ENERGY_MODE 1` for the later energy measurement.)
2. Board **"ESP32S3 Dev Module"**, your COM port, **USB CDC On Boot = Enabled**.
3. Toggles at the top of the `.ino` for the proof build: `STREAM_MODE 1`, `ENERGY_MODE 0`, `OPTIMIZED 1`.
4. Upload. Boot prints the footprint + latency benchmark, then the OLED becomes the live dashboard.

## Run the demo
See **`live/HARDWARE_PROOF.md`** — the full ordered runbook (boot benchmark → edge-path + XAI →
on-device confusion matrix → live traffic) with exact commands.
