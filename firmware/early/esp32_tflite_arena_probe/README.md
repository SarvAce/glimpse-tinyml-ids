# 5. nbaiot ids - hardware_arena_profile

Answers the one question every notebook so far has flagged as pending:
**does MLP-bump's 19.4KB INT8 model actually fit ESP32-S3 RAM at runtime?**
`int8_kb` from Kaggle is *file size*. This measures the real *tensor arena*
size — the number that decides whether you can safely order hardware.

## Steps

1. **Download the model.** From your Kaggle notebook's saved outputs, grab
   `saved_models/mlp_bump_int8.tflite` (via the `nbaiot_saved_models.zip`
   download link the notebook already generates).

2. **Convert it to a C header:**
   ```
   python convert_model.py mlp_bump_int8.tflite src/model_data.h
   ```

3. **Choose your path — Wokwi (no hardware needed yet) or PlatformIO with a
   real board:**

   **Wokwi (recommended first):**
   - Go to [wokwi.com](https://wokwi.com), create a new ESP32-S3 project.
   - Upload this folder's `src/main.cpp`, `src/model_data.h`, and use the
     included `diagram.json` for the board setup.
   - Build and run. Open the Serial Monitor — this is where
     `arena_used_bytes()` prints.

   **PlatformIO (once you're ready for real hardware):**
   - Open this folder in VS Code with the PlatformIO extension.
   - `pio run -t upload` to flash a connected ESP32-S3, then
     `pio device monitor` at 115200 baud.

4. **Read the output.** You're looking for a line like:
   ```
   >>> arena_used_bytes() = XXXX bytes <<<
   ```
   That's your real number. `kArenaSize` in `main.cpp` starts at 40KB
   (deliberately generous) so the first run succeeds — once you see the
   actual usage, shrink `kArenaSize` to that number + ~15% margin and
   re-run to confirm it still works with the tighter allocation.

5. **What to do with the number:**
   - If `arena_used_bytes()` + your planned Gradient×Input XAI buffers
     comfortably fit under ESP32-S3's ~300KB usable SRAM (after WiFi stack
     overhead) — you're clear to order hardware.
   - If it's surprisingly large for a model this size, that's worth
     investigating before ordering anything — it would mean the file-size
     number from Kaggle was a poor proxy for real memory cost.

## Known limitation of this step

This only tests MLP-bump's Dense/ReLU/Sigmoid ops — the op resolver in
`main.cpp` is deliberately minimal (`AddFullyConnected`, `AddRelu`,
`AddLogistic`) to match exactly what this architecture uses. If you later
re-profile the 1D-CNN or another architecture, you'll need to add the
matching ops (`AddConv2D`, etc.) — an unresolved op fails loudly at
`AllocateTensors()`, not silently, so this is easy to catch if you switch
architectures without updating the resolver.

## Next after this

Once arena size is confirmed: order the ESP32-S3 boards + INA219 sensor
from the earlier hardware plan, then move to Gradient×Input XAI
integration (Notebook 6).
