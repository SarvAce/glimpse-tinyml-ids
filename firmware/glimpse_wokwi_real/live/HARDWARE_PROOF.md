# GLIMPSE — Hardware Functionality Proof (USB-only, with live traffic)

**What this demonstrates:** the complete GLIMPSE edge pipeline — receive features → standardize on-device → FP32 forward pass → verdict → saliency (|∂z/∂x|) explanation → OLED — running on a **real ESP32-S3**, scoring **itself** against ground truth, and reacting to **live traffic**. Everything here runs on **USB power alone**. No battery and no INA219 are needed for this build (energy-per-inference is a separate, later measurement).

This document is a demo runbook you can follow live in front of the reviewer, plus the evidence and the honest scope of each claim.

---

## 0. TL;DR — the four things this proves

| # | Claim | How it's shown | Runs today? |
|---|---|---|---|
| 1 | The model **fits and runs on the ESP32-S3** with real, deterministic timing | Boot benchmark on serial: footprint + latency | ✅ |
| 2 | The **whole edge path works** (standardize→infer→explain→display) | Stage 1 stream of 5 real vectors → OLED verdicts + top feature | ✅ (validated) |
| 3 | On silicon it **reproduces the offline model's accuracy** | Stage 1 labelled stream → **on-device confusion matrix** (accuracy / recall / benign-FPR) | ✅ **done 19 Oct 2026**: 4,000 held-out rows, acc 99.25 %, identical to the host cell for cell |
| 4 | It reacts to **live network traffic** end-to-end | Stage 2 live capture (nmap/ping) → feature extraction → OLED reacts live | ✅ |

Pre-verified before any hardware: the exact classify chain (raw → `scaler.h` → FP32 forward → sigmoid) was compiled on a host with the **real model weights** and reproduces all 5 known labels (**5/5**, including the true FP32 confidence p=0.9245 for gafgyt.tcp). So the on-device math is proven correct independently of the demo.

---

## 1. On the bench (USB only)

- ESP32-S3-DevKitC-1 (N16R8), USB cable to the laptop.
- 1.3" 128×64 OLED (SH1106) on I²C: **SDA→GPIO8, SCL→GPIO9, VCC→3V3, GND→GND**.
- That's it. The INA219 is **not** used in this build — it's for the energy measurement later.

Wi-Fi stays OFF (features arrive over USB serial), which also keeps timing clean and deterministic.

---

## 2. Build & flash (once)

1. Open `glimpse_wokwi_real/glimpse_wokwi_real.ino`. Confirm the toggles at the top:
   - `#define STREAM_MODE 1`
   - `#define ENERGY_MODE 0`  ← **0** for this USB proof build (no INA219 library required)
   - `#define OPTIMIZED  1`
2. Arduino IDE → Board **"ESP32S3 Dev Module"**, select your COM port, **USB CDC On Boot = Enabled**.
3. Libraries needed: **Adafruit SH110X**, **Adafruit GFX**, **Adafruit BusIO**, and **esp-tflite-micro**. (Adafruit INA219 is *not* needed while `ENERGY_MODE 0`.)
4. Upload. On boot it prints the latency benchmark once (Proof 1), then the OLED becomes the live dashboard showing "waiting for data".


Host side (for Stages 1–2): `pip install pyserial scapy`. Windows live capture also needs **Npcap** (ships with Wireshark, which you already have).

---

## 3. Proof 1 — it fits and runs on real silicon (boot benchmark)

Open the Arduino **Serial Monitor** (115200 baud) and press the board's reset. It prints, once:

- Model data in flash: 13,316 B float weights (used by both the forward and backward pass) + an 8,312 B INT8 model that is linked for the boot benchmark only ≈ **21,628 B**. This excludes the TFLM runtime, the display driver and the application code, so it is NOT the compiled firmware size — see report §8.1.
- RAM: 1,612 B reported arena use + 912 B backward buffers ≈ **2,524 B**. The arena is statically declared at 8 KB, so the build reserves ≥9.1 KB; the deployed float path needs ~0.9 KB and no arena.
- Latency (N=1000, warm), from the archived `../logs/boot_log.txt`: INT8 forward **83.1 ± 1.7 µs** (benchmark only), FP32 forward **76.9 ± 1.4 µs** (deployed), backward **89.6 ± 1.4 µs**
- Detection **76.9 µs** → detection+XAI **166.5 µs** (unified pass, **~2× overhead**: 2.17× against the float baseline, 2.00× against the INT8 one, deterministic ±2 µs). The naive path is 249.5 µs, 3.00×.
- **These supersede 83 / 76 / 89 and ~165 / 1.99×**, which came from an unsaved console; the two sessions agree to within 0.8 µs. §7 and report §8.2–8.3 carry the same values.

**Point sir at:** the RAM line (the deployed float path needs ~0.9 KB — this is a microcontroller, not a Pi) and the overhead line (explanations cost ~2×, not 5–10×). These are measured on the chip, not simulated. Say the scope out loud twice: these are the detector's own structures and not the firmware image, and the 2.5 KB figure is the sum of both artefacts including the arena the verdict path never uses.

---

## 4. Proof 2 — the whole edge path + explanations (Stage 1 visual)

Close the Serial Monitor (only one program can own the COM port), then:

```
cd glimpse_wokwi_real
python live\log_stream.py --port COM5 --csv live\demo_raw_labeled.csv
```

The OLED cycles the 5 real vectors: **BENIGN** once, **ATTACK** ×4, each with the **top attributed feature** (the XAI "why") and a running **A: / B:** count. This proves, live: receive → on-device standardize → FP32 forward → saliency → display, all on the device.

**Point sir at:** the top-feature line changing per verdict — that's the on-device explanation, not a fixed label.

---

## 5. Proof 3 — on silicon it matches the offline accuracy (on-device confusion matrix)

The firmware now **scores itself**. If each streamed row carries a ground-truth label, the ESP32 accumulates TP/TN/FP/FN and prints accuracy / recall / benign-FPR — computed **on the device**.

**5a. Smoke test — the five vectors (no dataset needed):**
```
cd glimpse_wokwi_real
python live\log_stream.py --port COM5 --csv live\demo_raw_labeled.csv
```
`log_stream.py` resets the board, saves 8 s of boot output to `logs/boot_log.txt`, sends
`RESET`, streams the five rows **lock-step** (one row, wait for its reply, then the next, so
every reply is attributable), then sends `REPORT`. On the 5 known vectors this should be 5/5.

The host already knows what the board should print — `live/host_check.py` computed it from
the same headers the board carries, logged in `logs/host_five_vector_check.txt`:

```
BENIGN p=0.000 top=H_L0.01_weight     | label=0 OK
ATTACK p=0.925 top=HH_L0.01_magnitude | label=1 OK
ATTACK p=1.000 top=H_L0.01_weight     | label=1 OK
ATTACK p=1.000 top=H_L0.01_weight     | label=1 OK
ATTACK p=1.000 top=H_L0.01_weight     | label=1 OK
```

Five samples is not a research accuracy number — that is 5b.

**5b. The real number — 4,000 held-out rows:**
`live/demo_heldout.csv` is already in this folder. It is 4,000 rows from NB 11's own test
split, stratified over device x attack_type, exported by `26-deployed-model-check.ipynb`;
`live/demo_heldout_hostp.csv` carries the host's verdict and probability for each row.
Every row is provably outside the training sample.

```
cd glimpse_wokwi_real
python live\log_stream.py --port COM5
python live\compare_device_host.py
```

The first command streams `demo_raw_labeled.csv` then `demo_heldout.csv` and writes
`logs/boot_log.txt`, `logs/stream_log.txt`, `logs/report.txt` and `logs/session.json`. The
second writes `logs/device_vs_host.txt` and `logs/retry_rows.csv`, checking four things row
for row: the verdict, the probability (max |Δp| ≤ 0.001, the board printing p to three
decimals), the **top attributed feature** against the host's argmax |∂z/∂x| recomputed from
the header weights, and the `label=` the firmware echoes back.

> ⚠ **This step has not been run yet.** No accuracy, FPR or recall figure from the board
> exists anywhere in the project. The numbers once written here (≈99.6 % / ≈3 % / ≈99.9 %)
> were the *expected* values copied from an offline notebook, not measurements. Until the
> step is run and `logs/` is saved, make no on-device accuracy claim.
>
> Two facts make the gates sharp when it does run: **no row in the stream has a host p
> within 0.01 of 0.5**, so no verdict should flip on float32 rounding; and the **smallest
> relative top-2 saliency gap on any row is 9.65e-04**, about ten times the threshold at
> which float32 could reorder the top two features. Any disagreement would be a real
> finding, not noise. Against that, the host's top-1 feature takes only **two** values over
> these 4,000 rows (`H_L0.01_weight` 73.9 %, `HH_L0.01_magnitude` 26.1 %), so top-feature
> agreement is a weak test taken by itself — `compare_device_host.py` prints that
> distribution in its own output so the result is not over-read.

---

## 6. Proof 4 — live traffic, end to end (Stage 2)

This is the dynamic demo: real packets → live feature extraction (bundled `afterimage.py`, an AfterImage-style online extractor — no Kitsune clone needed) → serial → the ESP32 reacts on the OLED.

```
python live_capture.py --list-ifaces                        # find your interface name
python live_capture.py --port COM5 --iface "Wi-Fi" --rate 20    # run terminal as Administrator
```
Then, in another terminal, generate traffic and watch the board's A:/B: counts and verdicts move:
```
nmap -sS <some host on your network>        # a scan burst
ping -t <host>                              # steady flow
```

You can also replay a capture file in real packet order (more controlled for a presentation):
```
python live_capture.py --port COM5 --pcap capture.pcap --rate 50
```

**Point sir at:** the board responding within a second of starting the scan — the full capture→extract→infer→explain→display loop running live.

---

## 7. Evidence summary

**✅ K3 ran on 19 Oct 2026, and this is now a results table with logs behind every row but two.** Toolchain, from `../logs/compile_summary.txt`: Arduino-ESP32 core **3.3.12**, esptool **v5.3.1**, ESP32-S3 **rev v0.2** (QFN56, 8 MB embedded PSRAM, 40 MHz crystal), USB mode **USB-Serial/JTAG**. The TFLM library version is still unrecorded — `libraries.txt` says `esp-tflite-micro`, the setup guide says "ESP_TF 2.0.1"; read the real one from Library Manager and put it here. Everything here except the energy readings and the cold-start latency is archived under `../logs/`. The two exceptions are marked.

| Metric | Value | Source | Log on file? |
|---|---|---|---|
| Model data in flash (13,316 B float + 8,312 B INT8, benchmark-only) | 21,628 B — excludes firmware | on-device boot print | **yes** — `boot_log.txt` |
| **Real build footprint** | **416,202 B flash (31 %) / 34,128 B global RAM (10 %)** | Arduino compile summary | **yes** — `compile_summary.txt` |
| RAM buffers (1,612 B reported arena + 912 B) | 2,524 B — arena statically reserves 8 KB | on-device boot print | **yes** — `boot_log.txt` |
| Detection latency, deployed float path | 76.9 µs ± 1.4 | benchmark N=1000 | **yes** — `boot_log.txt` |
| Explainable inference (unified fwd+bwd) | 166.5 µs (2.17× float / 2.00× INT8) | benchmark N=1000 | **yes** — `boot_log.txt` |
| Cold single-shot forward | ~185–260 µs | earlier console | **no** — the benchmark does not print it |
| Classify-chain correctness (raw→scaler→forward) | 5/5 labels reproduced on device from **raw** rows, p(gafgyt.tcp)=0.925 | streamed to the board | **yes** — `stream_log.txt` |
| **On-device accuracy / benign-FPR / recall** | **acc 99.25 %, recall 99.69 %, benign-FPR 4.73 % on 4,000 held-out rows** | lock-step stream + REPORT | **yes** — `report.txt`, `session.json` |
| **Board against host, row for row** | **4,000/4,000 verdicts, max \|Δp\| 0.0005, identical confusion matrix (TP 3,587 / TN 383 / FP 19 / FN 11)** | `compare_device_host.py` | **yes** — `device_vs_host.txt` |
| Deployed path scored on the host, 81,000 rows | acc 0.9965, F1 0.9981, benign-FPR 3.20 % | `26-deployed-model-check.ipynb` | yes |
| **Top attributed feature, on-device** | **4,000/4,000 agree with the host's argmax \|∂z/∂x\|** — but see the caveat below | `device_vs_host.txt` | **yes** |
| Energy per inference | 3 logged repeats (19 Oct, 9 V battery, USB out): 43.7 / 39.6 / 37.6 µJ detection, 94.3 / 84.3 / 80.7 µJ with explanation, ratio 2.13–2.16× (earlier unsaved run: 44.7 / 95.7 µJ, 2.14×) | `ENERGY_MODE` build, OLED photographed | **yes** — `logs/energy/energy_run1–3.jpg`, `compile_summary_energy.txt`, `usb_check.txt` |

**⚠️ Read the top-feature row with its caveat.** The host's top-1 takes only **two** values
across this stream — `H_L0.01_weight` (73.9 %) and `HH_L0.01_magnitude` (26.1 %) — so a
weighted coin-flip would agree on ~61 % of rows. What makes 100 % meaningful is that the
smallest relative top-1-to-top-2 gap on any row is **9.65e-04**, four orders of magnitude
above float32 resolution, so no row could plausibly have been ordered differently. The
arithmetic is confirmed; the ranking's *diversity* is not.

**Two details the aggregate hides**, identical on board and host: 10 of the 11 missed
attacks are `gafgyt.scan` (the 11th is `gafgyt.tcp`), and 10 of the 19 false positives are
device 5's benign traffic.

**On 4.73 % vs 3.20 %:** same model, different denominator — 402 benign rows here against
6,682 in the full test split. Consistent with it, not a second estimate of it.

**Transport note:** the 115,200 baud setting is nominal — the board speaks over its native
USB serial. 4,005 rows and replies (≈ 692 KB) moved in 11.1 s ≈ 620 kbit/s.

---

## 8. Honest scope — what this proves and what it doesn't

State this plainly; it makes the demo more credible, not less.

- **Proves:** on-device inference + preprocessing + saliency explanation + display, at real MCU footprint/latency, reproducing the offline model's *decisions* on real N-BaIoT data — and, since 19 Oct 2026, its *accuracy* too: the on-device confusion matrix over 4,000 held-out rows is identical to the host's, cell for cell (§7).
- **Feature extraction is off-device.** Features are computed on the laptop and streamed — the same methodology N-BaIoT itself uses. The ESP32 is the *detector+explainer*, not the packet sniffer. (Fully on-device sniffing of encrypted Wi-Fi can't compute these flow features and is out of scope.)
- **Live-wire verdicts (Proof 4) are qualitative.** Live laptop/nmap traffic is out-of-distribution for an N-BaIoT model, so treat those verdicts as a demonstration of the *path*, not an accuracy claim. The quantitative number comes from Proof 3 (real N-BaIoT test rows). The valid *in-distribution* live option is replaying N-BaIoT pcaps (`--pcap`).
- **Energy** was measured in a separate session with the INA219 in the supply path, but **that console was not archived** and the K3 run used the streaming build, so the energy figures are the one hardware result still without a log. Repeating them under `ENERGY_MODE` with the console captured is the only remaining item that needs the board.

---

## 9. Likely questions from sir

- *"Is it really running on the chip, or on the laptop?"* → The laptop only sends feature rows; classification, the gradient explanation, and the display all run on the ESP32 (boot print shows arena/latency; the confusion matrix is computed on-device — the host just streams and asks for `REPORT`).
- *"How do I know the numbers are right?"* → The exact chain was reproduced on a host with the real weights (5/5), and the on-device confusion matrix matches the offline model.
- *"Why is INT8 forward slower than FP32?"* → At ~3.3k params the TFLM interpreter overhead exceeds the quantized-math benefit; INT8's win here is stored size. The deployed runtime uses the unified FP32 pass (§3).
- *"What's the explanation actually doing?"* → An analytic backward pass through the 2 hidden layers, ranked by saliency |∂z/∂x|; the top feature shown is the input the decision is locally most sensitive to. Gradient×Input was the earlier choice and was dropped because it fails the Adebayo randomisation tests (report §6.5).

---

## 10. File manifest

```
glimpse_wokwi_real/
  glimpse_wokwi_real.ino      firmware (STREAM_MODE 1, ENERGY_MODE 0, OPTIMIZED 1) — self-scoring
  scaler.h / model_data.h / gradxinput_weights.h / test_vectors.h
  live/
    log_stream.py             K3: reset + boot log + lock-step stream + REPORT -> logs/
    compare_device_host.py    K3: device vs host, row for row -> logs/device_vs_host.txt
    host_check.py             the host side of the five-vector check (no board needed)
    host_top_features.csv     precomputed host top-1 feature + top-2 gap for demo_heldout.csv
    demo_raw_labeled.csv      the 5 exported vectors + labels (Proof 2 and 5a)
    demo_heldout.csv          4,000 held-out rows, raw features + label (Proof 5b)
    demo_heldout_hostp.csv    the host's verdict and p for each of those rows
    afterimage.py             AfterImage-style live feature extractor (no Kitsune clone needed)
    live_dashboard.py         browser dashboard over server-sent events
    export_demo_stream.py / export_diverse_stream.py   older Kaggle export snippets
    DASHBOARD.md              dashboard notes
    HARDWARE_PROOF.md         this document
    archive/                  superseded: stream_rows.py, export_test_stream.py,
                              live_capture.py, demo_raw.csv
  logs/
    host_five_vector_check.txt   host-side expected output for 5a
    compile_summary.txt          K3: the real build footprint + esptool verify
    boot_log.txt                 K3: I2C scan, sizes, N=1000 latency benchmark
    stream_log.txt               K3: 4,005 rows, one line per row, with replies
    session.json                 K3: the same run as structured records
    report.txt                   K3: the firmware's own REPORT
    device_vs_host.txt           K3: the six-gate comparison, all six PASS
    retry_rows.csv               K3: empty — 0 rows needed re-streaming
```

## 11. Troubleshooting

- **"could not open port COM5"** → close the Arduino Serial Monitor first; only one program can own the port. Confirm the port in Device Manager.
- **OLED blank** → check it's SH1106 (this firmware uses Adafruit SH110X) and the I²C scan on boot prints `OLED 0x3C: OK`.
- **Live capture sees nothing** → run the terminal as Administrator; verify the interface name with `--list-ifaces`; confirm Npcap is installed.
- **Board seems to lag at high rate** → lower `--rate`; the host also drains the board's replies to avoid backpressure.
