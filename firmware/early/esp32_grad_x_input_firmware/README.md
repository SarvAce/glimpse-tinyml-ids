# 10. nbaiot ids - esp32_grad_x_input_firmware

The first real ESP32-S3 numbers for Gradient×Input itself — not the
baseline model alone (that was Notebook 5), and not the Python/Kaggle
timing estimates (Notebook 6/8).

## Steps

1. Run Notebook 9 on Kaggle, download `grad_x_input_export.zip`.
2. From that zip:
   - Convert `mlp_070.tflite` to `model_data.h` using the SAME
     `convert_model.py` script from step 5 of this project (copy it over
     if you don't still have it) — `python convert_model.py mlp_070.tflite model_data.h`
   - Copy `gradxinput_weights.h` and `test_vectors.h` directly into this
     project's `src/` folder — no conversion needed, they're already C
     headers.
3. Same Wokwi setup as before: paste `src/main.cpp` into your Wokwi
   project (or copy this whole folder in via PlatformIO), add
   `model_data.h`, `gradxinput_weights.h`, `test_vectors.h` as sibling
   files, use the included `diagram.json`.
4. Run. Watch for two things per test vector:
   - `INT8 forward: ... us` — the baseline classification, same kind of
     number as Notebook 5, just on the new 18-feature model.
   - `FP32 forward+backward (Gradient x Input): ... us` — **this is the
     real number that's been missing from every prior notebook.**
5. Compare the printed `Overhead multiplier` against Notebook 6's
   Python-side estimate (1.14x). If the real hardware multiplier is in
   the same ballpark or lower, that's strong confirmation of the earlier
   prediction that Python/TF overhead was inflating the estimate. If it's
   dramatically higher, that's real, important information you did NOT
   have before — worth investigating rather than assuming Python was
   right.

## What the printed memory numbers mean

- **Forward-pass `arena_used_bytes()`**: same measurement as Notebook 5,
  should be smaller now (18 features vs 30).
- **"Weight arrays (flash, FP32 backward)"**: the real cost of storing a
  second, unquantized copy of the model's weights specifically for the
  backward pass. This is flash, not RAM — ESP32-S3 typically has 4-8MB of
  it, so even tens of KB here is not a real constraint, but it's worth
  reporting honestly as a design cost of doing the backward pass in FP32
  rather than reusing the INT8 weights directly (which would need
  fixed-point gradient math — a possible future optimization, not
  attempted here).
- **"Backward-pass static RAM buffers"**: the actual number that matters —
  this is real RAM, and it's what determines whether Gradient×Input
  genuinely fits alongside the forward pass's arena within ESP32-S3's
  budget.

## If AllocateTensors() fails

`kArenaSize` starts at 8KB (smaller than Notebook 5's 40KB starting point,
since the new model has fewer inputs and should need less). If it fails,
double it and re-run, same procedure as Notebook 5.

## Next after this

With real hardware latency + memory for both the baseline model and
Gradient×Input now measured, you have everything both project objectives
literally ask for. The remaining backlog (LODO-at-0.70 fix, unseen-attack
generalization, robustness/evasion, threat model) strengthens the
cybersecurity case but no longer blocks the core deliverable.
