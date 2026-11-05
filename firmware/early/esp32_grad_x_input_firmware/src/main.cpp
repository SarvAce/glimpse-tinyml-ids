// ESP32-S3 firmware: forward pass (TFLite Micro, INT8) + Gradient x Input
// backward pass (hand-coded analytic, FP32) -- the first real hardware
// numbers for the actual deployed XAI method, not just Python estimates.
//
// Needs, from Notebook 9's export:
//   - model_data.h        (converted from mlp_070.tflite via convert_model.py,
//                           same tool as Notebook 5)
//   - gradxinput_weights.h (W1/B1/W2/B2/W3/B3 -- copy directly from the export)
//   - test_vectors.h       (real standardized samples -- copy directly)
//
// The backward pass deliberately does NOT use TFLite Micro's Invoke() --
// it's a hand-written analytic gradient, matching the closed-form math:
//   Forward:  h1 = relu(W1.x + b1)   h2 = relu(W2.h1 + b2)   z = W3.h2 + b3
//   Backward: grad_h2 = W3                              (masked by h2>0)
//             grad_h1 = W2^T . grad_h2                  (masked by h1>0)
//             grad_x  = W1^T . grad_h1
//   Attribution = grad_x * x   (elementwise)
//
// This uses the LOGIT (z), not the sigmoid output -- matches Notebook 6's
// saturation fix. No sigmoid derivative needed at all.

#include <Arduino.h>
#include "model_data.h"

// ESP32's Arduino.h (via binary.h) defines B1 as an ENUM VALUE (not a #define
// macro) for legacy binary-literal support -- `#undef` has no effect on enum
// values, only on preprocessor macros, so that fix doesn't work here. The
// export script (Notebook 9) names the bias array BIAS1 instead of B1 for
// exactly this reason -- if your header still says B1, rename it to BIAS1
// (both the declaration and the one usage in forward_fp32() below).
#include "gradxinput_weights.h"
#include "test_vectors.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ---------- Forward pass (TFLite Micro, INT8) ----------
constexpr int kArenaSize = 8 * 1024;  // widen if AllocateTensors() fails; N_IN grew from 30->18 so should shrink, not grow
alignas(16) static uint8_t tensor_arena[kArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

constexpr int kNumOps = 3;
static tflite::MicroMutableOpResolver<kNumOps> resolver;

// ---------- Backward pass (hand-coded, FP32) ----------
// All static -- sizeof() gives the EXACT extra RAM cost, no runtime probing needed.
static float h1[N_H1];
static float h2[N_H2];
static float grad_h2[N_H2];
static float grad_h1[N_H1];
static float grad_x[N_IN];
static float attribution[N_IN];

void forward_fp32(const float* x) {
  // h1 = relu(W1.x + b1)   W1 stored as [N_IN][N_H1] flattened row-major
  for (int j = 0; j < N_H1; j++) {
    float sum = BIAS1[j];
    for (int i = 0; i < N_IN; i++) {
      sum += W1[i * N_H1 + j] * x[i];
    }
    h1[j] = sum > 0.0f ? sum : 0.0f;
  }
  // h2 = relu(W2.h1 + b2)
  for (int j = 0; j < N_H2; j++) {
    float sum = B2[j];
    for (int i = 0; i < N_H1; i++) {
      sum += W2[i * N_H2 + j] * h1[i];
    }
    h2[j] = sum > 0.0f ? sum : 0.0f;
  }
  // z = W3.h2 + b3  (logit -- not returned here, only needed for reference/debug)
}

void gradient_x_input(const float* x, float* out_attribution) {
  // grad_h2[j] = W3[j], masked by whether h2[j] was active (>0) in the forward pass
  for (int j = 0; j < N_H2; j++) {
    grad_h2[j] = (h2[j] > 0.0f) ? W3[j] : 0.0f;
  }
  // grad_h1[i] = sum_j W2[i][j] * grad_h2[j], masked by whether h1[i] was active
  for (int i = 0; i < N_H1; i++) {
    float sum = 0.0f;
    for (int j = 0; j < N_H2; j++) {
      sum += W2[i * N_H2 + j] * grad_h2[j];
    }
    grad_h1[i] = (h1[i] > 0.0f) ? sum : 0.0f;
  }
  // grad_x[k] = sum_i W1[k][i] * grad_h1[i]
  for (int k = 0; k < N_IN; k++) {
    float sum = 0.0f;
    for (int i = 0; i < N_H1; i++) {
      sum += W1[k * N_H1 + i] * grad_h1[i];
    }
    grad_x[k] = sum;
    out_attribution[k] = sum * x[k];   // Gradient x Input
  }
}

void setup() {
  Serial.begin(115200);
  while (!Serial) { delay(10); }
  delay(1000);

  Serial.println("=== ESP32-S3 forward (TFLite Micro INT8) + Gradient x Input (analytic FP32) ===");
  Serial.printf("Model size (flash, INT8 forward): %u bytes\\n", g_model_data_len);
  Serial.printf("Weight arrays (flash, FP32 backward): %u bytes\\n",
                (unsigned)(sizeof(W1) + sizeof(B1) + sizeof(W2) + sizeof(B2) + sizeof(W3) + sizeof(B3)));
  Serial.printf("Backward-pass static RAM buffers: %u bytes\\n",
                (unsigned)(sizeof(h1) + sizeof(h2) + sizeof(grad_h2) + sizeof(grad_h1) +
                           sizeof(grad_x) + sizeof(attribution)));

  // --- set up TFLite Micro forward pass ---
  model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch.");
    return;
  }
  resolver.AddFullyConnected();
  resolver.AddLogistic();
  resolver.AddRelu();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() FAILED -- increase kArenaSize.");
    return;
  }
  Serial.printf("Forward-pass arena_used_bytes(): %u\\n\\n", interpreter->arena_used_bytes());

  input = interpreter->input(0);
  output = interpreter->output(0);

  // --- run forward + backward on each real test vector ---
  for (int v = 0; v < N_TEST_VECTORS; v++) {
    Serial.printf("--- Test vector %d (true label=%d) ---\\n", v, test_vector_labels[v]);

    // 1. INT8 forward pass via TFLite Micro (the actual deployed classification)
    for (int i = 0; i < N_IN; i++) {
      float scale = input->params.scale;
      int zero_point = input->params.zero_point;
      int8_t q = (int8_t)roundf(test_vectors[v][i] / scale + zero_point);
      input->data.int8[i] = q;
    }
    unsigned long t0 = micros();
    interpreter->Invoke();
    unsigned long forward_us = micros() - t0;

    float out_scale = output->params.scale;
    int out_zero = output->params.zero_point;
    float prob = (output->data.int8[0] - out_zero) * out_scale;
    Serial.printf("  INT8 forward:  %lu us, predicted P(attack)=%.4f\\n", forward_us, prob);

    // 2. FP32 forward (needed to populate h1/h2 for the backward pass) + backward
    t0 = micros();
    forward_fp32(test_vectors[v]);
    gradient_x_input(test_vectors[v], attribution);
    unsigned long backward_us = micros() - t0;

    Serial.printf("  FP32 forward+backward (Gradient x Input): %lu us\\n", backward_us);
    Serial.printf("  Overhead multiplier vs INT8 forward alone: %.2fx\\n",
                  (float)(forward_us + backward_us) / (float)forward_us);

    // top-3 attributed features for this sample
    int top_idx[3] = {-1, -1, -1};
    float top_val[3] = {-1, -1, -1};
    for (int k = 0; k < N_IN; k++) {
      float a = fabsf(attribution[k]);
      for (int r = 0; r < 3; r++) {
        if (a > top_val[r]) {
          for (int s = 2; s > r; s--) { top_val[s] = top_val[s-1]; top_idx[s] = top_idx[s-1]; }
          top_val[r] = a; top_idx[r] = k;
          break;
        }
      }
    }
    Serial.printf("  Top-3 attributed feature indices: %d, %d, %d\\n\\n",
                  top_idx[0], top_idx[1], top_idx[2]);
  }

  Serial.println("=== Done. Compare 'Overhead multiplier' above against Notebook 6's "
                 "Python-side 1.14x estimate -- this is the real ESP32-S3 number. ===");
}

void loop() {
  delay(1000);
}
