// GLIMPSE - REAL model on ESP32-S3: FP32 forward + analytic backward, explanation by saliency
// (|dz/dx|). OPTIMIZED=1 is the shipped path; the INT8 TFLite model is linked for the boot
// benchmark only and never produces a verdict.
// Corrected for a 1.3" 128x64 OLED using the SH1106 driver (NOT SSD1306 - different chip,
// same resolution; using the wrong library here silently shifts/garbles the display even
// though I2C communication succeeds). Everything else is unchanged from the Wokwi version.
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include "scaler.h"
#include "model_data.h"
#include "gradxinput_weights.h"   // N_IN=18, N_H1=64, N_H2=32, W1/BIAS1/W2/B2/W3/B3
#include "test_vectors.h"         // test_vectors[5][18], test_vector_labels[5]
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/schema/schema_generated.h"

#define SDA_PIN 8
#define SCL_PIN 9
#define OLED_ADDR 0x3C
#define STREAM_MODE 1  // 1 = live serial receiver (dashboard); 0 = boot benchmark + cycling demo
#define ENERGY_MODE 0  // 1 = INA219 energy run (needs Adafruit INA219 lib); overrides STREAM_MODE
#define OPTIMIZED 1   // 1 = unified single FP32 pass (optimized runtime); 0 = INT8 TFLM baseline
Adafruit_SH1106G display(128, 64, &Wire, -1);
#if ENERGY_MODE
#include <Adafruit_INA219.h>
Adafruit_INA219 ina219;
void energy_run();
#endif

const char* FEATURES[N_IN] = {
  "H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
  "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance",
  "HH_L0.1_radius","HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance",
  "HH_L1_pcc","H_L1_variance","HpHp_L3_radius","HH_jit_L0.01_variance",
  "HH_L3_covariance","HH_jit_L3_variance"
};

const char* TYPES[N_TEST_VECTORS] = { "benign","gafgyt.tcp","mirai.scan","mirai.ack","gafgyt.combo" };

constexpr int kArenaSize = 8 * 1024;
alignas(16) static uint8_t tensor_arena[kArenaSize];
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
constexpr int kNumOps = 3;
static tflite::MicroMutableOpResolver<kNumOps> resolver;

static float h1[N_H1], h2[N_H2], grad_h2[N_H2], grad_h1[N_H1], grad_x[N_IN], attribution[N_IN];

float forward_fp32(const float* x) {
  for (int j = 0; j < N_H1; j++) { float s = BIAS1[j]; for (int i = 0; i < N_IN; i++) s += W1[i*N_H1+j]*x[i]; h1[j] = s > 0 ? s : 0; }
  for (int j = 0; j < N_H2; j++) { float s = B2[j];   for (int i = 0; i < N_H1; i++) s += W2[i*N_H2+j]*h1[i]; h2[j] = s > 0 ? s : 0; }
  float z = B3[0]; for (int j = 0; j < N_H2; j++) z += W3[j]*h2[j]; return z;   // logit for the prediction
}
void gradient_x_input(const float* x, float* out) {
  for (int j = 0; j < N_H2; j++) grad_h2[j] = (h2[j] > 0) ? W3[j] : 0;
  for (int i = 0; i < N_H1; i++) { float s = 0; for (int j = 0; j < N_H2; j++) s += W2[i*N_H2+j]*grad_h2[j]; grad_h1[i] = (h1[i] > 0) ? s : 0; }
  for (int k = 0; k < N_IN; k++) { float s = 0; for (int i = 0; i < N_H1; i++) s += W1[k*N_H1+i]*grad_h1[i]; grad_x[k] = s; out[k] = s * x[k]; }
}
int argmax_abs(const float* a, int n) { int b = 0; float m = -1; for (int i = 0; i < n; i++) { float v = fabsf(a[i]); if (v > m) { m = v; b = i; } } return b; }

void i2c_scan() {
  Serial.println("I2C scan:");
  bool oled = false, ina = false;
  for (byte a = 1; a < 127; a++) { Wire.beginTransmission(a); if (Wire.endTransmission() == 0) {
    Serial.printf("  found 0x%02X%s\n", a, a == OLED_ADDR ? " (OLED)" : (a == 0x40 ? " (INA219)" : ""));
    if (a == OLED_ADDR) oled = true; if (a == 0x40) ina = true; } }
  Serial.printf("  OLED 0x3C: %s   INA219 0x40: %s\n", oled ? "OK" : "MISSING", ina ? "OK" : "MISSING");
}
void oledShow(int v, const char* verdict, float p, const char* feat, unsigned long fus, unsigned long bus) {
  bool attack = (p >= 0.5f);
  display.clearDisplay();
  // header bar (inverted): title + true attack type
  display.fillRect(0, 0, 128, 11, SH110X_WHITE);
  display.setTextColor(SH110X_BLACK); display.setTextSize(1);
  display.setCursor(2, 2); display.print("GLIMPSE");
  int tw = (int)strlen(TYPES[v]) * 6;
  display.setCursor(126 - tw, 2); display.print(TYPES[v]);
  // verdict: filled box (alarm) for ATTACK, outline for BENIGN
  if (attack) { display.fillRoundRect(0, 13, 128, 20, 3, SH110X_WHITE); display.setTextColor(SH110X_BLACK); }
  else        { display.drawRoundRect(0, 13, 128, 20, 3, SH110X_WHITE); display.setTextColor(SH110X_WHITE); }
  display.setTextSize(2);
  int vw = (int)strlen(verdict) * 12;
  display.setCursor((128 - vw) / 2, 16); display.print(verdict);
  // confidence bar + %
  display.setTextColor(SH110X_WHITE); display.setTextSize(1);
  display.drawRect(0, 35, 92, 9, SH110X_WHITE);
  int fw = (int)(p * 90.0f + 0.5f);
  if (fw > 0) display.fillRect(1, 36, fw, 7, SH110X_WHITE);
  display.setCursor(98, 36); display.printf("%d%%", (int)(p * 100.0f + 0.5f));
  // top attributed feature (the XAI 'why')
  display.setCursor(0, 47); display.print(feat);
  // latency footer
  display.setCursor(0, 56);
  if (bus == 0) display.printf("unified %.2f ms", fus / 1000.0);
  else display.printf("f%.2f b%.2f x%.2f", fus / 1000.0, bus / 1000.0, (float)(fus + bus) / (float)fus);
  display.display();
}

void benchmark() {
  const int N = 1000;
  for (int i = 0; i < 64; i++) {                 // warm caches
    const float* x = test_vectors[i % N_TEST_VECTORS];
    float sc = input->params.scale; int z = input->params.zero_point;
    for (int k = 0; k < N_IN; k++) input->data.int8[k] = (int8_t)roundf(x[k]/sc + z);
    interpreter->Invoke(); forward_fp32(x); gradient_x_input(x, attribution);
  }
  double s, ss, m, sd; unsigned long mn, mx, t;

  s = ss = 0; mn = ~0UL; mx = 0;                  // INT8 forward (TFLite Micro)
  for (int i = 0; i < N; i++) {
    const float* x = test_vectors[i % N_TEST_VECTORS];
    float sc = input->params.scale; int z = input->params.zero_point;
    unsigned long t0 = micros();
    for (int k = 0; k < N_IN; k++) input->data.int8[k] = (int8_t)roundf(x[k]/sc + z);
    interpreter->Invoke();
    t = micros() - t0; s += t; ss += (double)t*t; if (t < mn) mn = t; if (t > mx) mx = t;
  }
  m = s/N; sd = sqrt(ss/N - m*m); double m_int8 = m;
  Serial.printf("INT8 forward (TFLite Micro): mean %.1f us  std %.1f  min %lu  max %lu\n", m, sd, mn, mx);

  s = ss = 0; mn = ~0UL; mx = 0;                  // FP32 forward alone (the redundant pass)
  for (int i = 0; i < N; i++) {
    const float* x = test_vectors[i % N_TEST_VECTORS];
    unsigned long t0 = micros(); forward_fp32(x); t = micros() - t0;
    s += t; ss += (double)t*t; if (t < mn) mn = t; if (t > mx) mx = t;
  }
  m = s/N; sd = sqrt(ss/N - m*m); double m_ff = m;
  Serial.printf("FP32 forward (redundant)  : mean %.1f us  std %.1f  min %lu  max %lu\n", m, sd, mn, mx);

  forward_fp32(test_vectors[0]);                  // backward alone (activations already present)
  s = ss = 0; mn = ~0UL; mx = 0;
  for (int i = 0; i < N; i++) {
    const float* x = test_vectors[i % N_TEST_VECTORS];
    unsigned long t0 = micros(); gradient_x_input(x, attribution); t = micros() - t0;
    s += t; ss += (double)t*t; if (t < mn) mn = t; if (t > mx) mx = t;
  }
  m = s/N; sd = sqrt(ss/N - m*m); double m_bw = m;
  Serial.printf("Grad x Input backward     : mean %.1f us  std %.1f  min %lu  max %lu\n", m, sd, mn, mx);

  Serial.println("----------------------------------------------");
  Serial.printf("Detection only (INT8)            : %.1f us\n", m_int8);
  Serial.printf("XAI current (redundant fwd + bwd): +%.1f us  total %.1f us  overhead x%.2f\n",
                m_ff + m_bw, m_int8 + m_ff + m_bw, (m_int8 + m_ff + m_bw)/m_int8);
  Serial.printf("Optimized unified FP32 pass      : total %.1f us  overhead x%.2f  (fwd+bwd, no TFLM, no redundant fwd)\n",
                m_ff + m_bw, (m_ff + m_bw)/m_ff);
  Serial.printf("Redundant FP32 forward costs     : %.1f us (%.0f%% of the add-on)\n",
                m_ff, 100.0*m_ff/(m_ff + m_bw));
  Serial.printf("FP32 weight copy in flash        : %u bytes (removable via fixed-point backward)\n",
                (unsigned)(sizeof(W1)+sizeof(BIAS1)+sizeof(W2)+sizeof(B2)+sizeof(W3)+sizeof(B3)));
}

void setup() {
  Serial.begin(115200); delay(400);
  Wire.begin(SDA_PIN, SCL_PIN); i2c_scan();
  if (!display.begin(OLED_ADDR, true)) Serial.println("OLED not found - check wiring");
  display.clearDisplay(); display.setTextColor(SH110X_WHITE);
  display.setTextSize(2); display.setCursor(0, 12); display.println("GLIMPSE");
  display.setTextSize(1); display.setCursor(0, 44); display.println("loading model...");
  display.display();

  Serial.printf("Model (flash, INT8 forward): %u bytes\n", g_model_data_len);
  Serial.printf("Weight arrays (flash, FP32 backward): %u bytes\n",
    (unsigned)(sizeof(W1)+sizeof(BIAS1)+sizeof(W2)+sizeof(B2)+sizeof(W3)+sizeof(B3)));
  Serial.printf("Backward static RAM buffers: %u bytes\n",
    (unsigned)(sizeof(h1)+sizeof(h2)+sizeof(grad_h2)+sizeof(grad_h1)+sizeof(grad_x)+sizeof(attribution)));

  model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) { Serial.println("schema mismatch"); return; }
  resolver.AddFullyConnected(); resolver.AddLogistic(); resolver.AddRelu();
  static tflite::MicroInterpreter it(model, resolver, tensor_arena, kArenaSize);
  interpreter = &it;
  if (interpreter->AllocateTensors() != kTfLiteOk) { Serial.println("AllocateTensors FAILED - raise kArenaSize"); return; }
  Serial.printf("arena_used_bytes(): %u\n\n", interpreter->arena_used_bytes());
  input = interpreter->input(0); output = interpreter->output(0);

  Serial.println("\n=== Latency benchmark (N=1000, WiFi off, 240 MHz) ===");
#if ENERGY_MODE
  energy_run();
#else
  benchmark();
#endif
  delay(800);
}

void demo_loop() {
  static int v = 0;
  const float* x = test_vectors[v];
  float p; int top; unsigned long fus, bus;

#if OPTIMIZED
  // unified single FP32 pass: one forward gives the prediction AND the activations, then backward
  unsigned long t0 = micros();
  float z = forward_fp32(x);
  gradient_x_input(x, attribution);
  fus = micros() - t0; bus = 0;                 // whole detection+XAI in one pass
  p = 1.0f / (1.0f + expf(-z));
#else
  // baseline: INT8 forward (TFLite Micro) for detection, then FP32 forward + backward for XAI
  float scale = input->params.scale; int zp = input->params.zero_point;
  for (int i = 0; i < N_IN; i++) input->data.int8[i] = (int8_t)roundf(x[i]/scale + zp);
  unsigned long t0 = micros(); interpreter->Invoke(); fus = micros() - t0;
  float os = output->params.scale; int oz = output->params.zero_point;
  p = (output->data.int8[0] - oz) * os;
  t0 = micros(); forward_fp32(x); gradient_x_input(x, attribution); bus = micros() - t0;
#endif

  top = argmax_abs(grad_x, N_IN) /* saliency: randomization-robust, NB17 */;
  const char* verdict = p >= 0.5f ? "ATTACK" : "BENIGN";
#if OPTIMIZED
  Serial.printf("vec%d label=%d -> %s p=%.4f | unified %luus | top=%s\n",
    v, test_vector_labels[v], verdict, p, fus, FEATURES[top]);
#else
  Serial.printf("vec%d label=%d -> %s p=%.4f | fwd %luus bwd %luus x%.2f | top=%s\n",
    v, test_vector_labels[v], verdict, p, fus, bus, (float)(fus + bus) / (float)fus, FEATURES[top]);
#endif
  oledShow(v, verdict, p, FEATURES[top], fus, bus);

  v = (v + 1) % N_TEST_VECTORS; delay(3000);
}

// ---------------- live serial-stream mode ----------------
void standardize(const float* raw, float* z) {
  for (int i = 0; i < N_IN; i++) z[i] = (raw[i] - SCALER_MEAN[i]) / SCALER_STD[i];
}
float classify_and_explain(const float* z, int* top) {
  float logit = forward_fp32(z);
  gradient_x_input(z, attribution);
  *top = argmax_abs(grad_x, N_IN) /* saliency: randomization-robust, NB17 */;
  return 1.0f / (1.0f + expf(-logit));
}
// ---------------- on-device evaluation (labelled stream) ----------------
static unsigned long ev_TP=0, ev_TN=0, ev_FP=0, ev_FN=0;
static bool ev_have=false;
void print_report() {
  unsigned long n = ev_TP + ev_TN + ev_FP + ev_FN;
  Serial.println("---- GLIMPSE on-device evaluation (real N-BaIoT rows) ----");
  Serial.printf("N=%lu  TP=%lu TN=%lu FP=%lu FN=%lu\n", n, ev_TP, ev_TN, ev_FP, ev_FN);
  if (n) {
    float acc  = 100.0f*(ev_TP+ev_TN)/n;
    float rec  = (ev_TP+ev_FN) ? 100.0f*ev_TP/(ev_TP+ev_FN) : 0.0f;
    float fpr  = (ev_FP+ev_TN) ? 100.0f*ev_FP/(ev_FP+ev_TN) : 0.0f;
    float prec = (ev_TP+ev_FP) ? 100.0f*ev_TP/(ev_TP+ev_FP) : 0.0f;
    float f1   = (prec+rec)    ? 2.0f*prec*rec/(prec+rec)   : 0.0f;
    Serial.printf("accuracy=%.2f%%  recall=%.2f%%  benignFPR=%.2f%%  precision=%.2f%%  F1=%.2f%%\n",
                  acc, rec, fpr, prec, f1);
  }
  Serial.println("----------------------------------------------------------");
}
void dashboard(const char* verdict, float p, const char* feat, unsigned long atk, unsigned long ben, float rate, float acc) {
  bool attack = (p >= 0.5f);
  display.clearDisplay();
  // header: title + on-device accuracy (labeled stream only)
  display.fillRect(0, 0, 128, 11, SH110X_WHITE);
  display.setTextColor(SH110X_BLACK); display.setTextSize(1);
  display.setCursor(2, 2); display.print("GLIMPSE LIVE");
  if (acc >= 0.0f) { char b[12]; snprintf(b, sizeof(b), "acc %.0f%%", acc);
    display.setCursor(128 - (int)strlen(b)*6 - 2, 2); display.print(b); }
  // verdict box (inverted on ATTACK)
  if (attack) { display.fillRoundRect(0, 13, 128, 18, 3, SH110X_WHITE); display.setTextColor(SH110X_BLACK); }
  else        { display.drawRoundRect(0, 13, 128, 18, 3, SH110X_WHITE); display.setTextColor(SH110X_WHITE); }
  display.setTextSize(2);
  int vw = (int)strlen(verdict) * 12;
  display.setCursor((128 - vw) / 2, 15); display.print(verdict);
  // p(attack) confidence bar
  display.setTextColor(SH110X_WHITE); display.setTextSize(1);
  display.setCursor(0, 35); display.printf("p%3d%%", (int)(p * 100.0f + 0.5f));
  display.drawRect(40, 34, 88, 8, SH110X_WHITE);
  int fw = (int)(86 * p + 0.5f); if (fw > 0) display.fillRect(41, 35, fw, 6, SH110X_WHITE);
  // top attributed feature (saliency), truncated to fit
  char fb[20]; snprintf(fb, sizeof(fb), "%.19s", feat);
  display.setCursor(0, 45); display.print(fb);
  // counts + throughput
  display.setCursor(0, 55); display.printf("ATK %lu  BEN %lu  %.0f/s", atk, ben, rate);
  display.display();
}
void stream_loop() {
  static char line[600]; static int len = 0;
  static unsigned long atk = 0, ben = 0, lastDraw = 0, winStart = 0, winCount = 0;
  static float rate = 0, lastP = 0;
  static char lastVerdict[8] = "---", lastFeat[28] = "waiting for data";
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len > 0) {
        line[len] = 0;
        if (!strncmp(line, "REPORT", 6)) { print_report(); }
        else if (!strncmp(line, "RESET", 5)) {
          ev_TP = ev_TN = ev_FP = ev_FN = 0; atk = ben = 0; ev_have = false;
          Serial.println("counters reset");
        } else {
          float raw[N_IN]; int cnt = 0; int label = -1;
          char* tok = strtok(line, ",");
          while (tok && cnt < N_IN) { raw[cnt++] = atof(tok); tok = strtok(NULL, ","); }
          if (cnt == N_IN) {
            if (tok) label = atoi(tok);                 // optional 19th field = ground-truth label (0/1)
            float z[N_IN]; standardize(raw, z);
            int top; float p = classify_and_explain(z, &top);
            bool attack = (p >= 0.5f); int pred = attack ? 1 : 0;
            if (attack) atk++; else ben++;
            winCount++;
            if (label == 0 || label == 1) {
              ev_have = true;
              if (label == 1 && pred == 1) ev_TP++;
              else if (label == 0 && pred == 0) ev_TN++;
              else if (label == 0 && pred == 1) ev_FP++;
              else ev_FN++;
            }
            strncpy(lastVerdict, attack ? "ATTACK" : "BENIGN", sizeof(lastVerdict));
            strncpy(lastFeat, FEATURES[top], sizeof(lastFeat) - 1); lastFeat[sizeof(lastFeat) - 1] = 0;
            lastP = p;
            if (label < 0)
              Serial.printf("%s p=%.3f top=%s | A=%lu B=%lu\n", attack ? "ATTACK" : "BENIGN", p, FEATURES[top], atk, ben);
            else
              Serial.printf("%s p=%.3f top=%s | label=%d %s | A=%lu B=%lu\n",
                            attack ? "ATTACK" : "BENIGN", p, FEATURES[top], label, (pred == label ? "OK" : "MISS"), atk, ben);
          }
        }
      }
      len = 0;
    } else if (len < (int)sizeof(line) - 1) {
      line[len++] = c;
    }
  }
  unsigned long now = millis();
  if (now - winStart >= 1000) { rate = winCount * 1000.0f / (now - winStart); winStart = now; winCount = 0; }
  if (now - lastDraw >= 250) {
    float acc = -1.0f; unsigned long n = ev_TP + ev_TN + ev_FP + ev_FN;
    if (ev_have && n) acc = 100.0f * (ev_TP + ev_TN) / n;
    dashboard(lastVerdict, lastP, lastFeat, atk, ben, rate, acc); lastDraw = now;
  }
}
#if ENERGY_MODE
// ---------------- INA219 energy run ----------------
float meas_current_mA(int work) {          // avg board current (mA) over 2 s while running `work`
  double sumI = 0; long ns = 0; unsigned long t0 = millis(), lastS = 0, k = 0;
  while (millis() - t0 < 2000) {
    if (work == 1)      { forward_fp32(test_vectors[k % N_TEST_VECTORS]); }
    else if (work == 2) { forward_fp32(test_vectors[k % N_TEST_VECTORS]); gradient_x_input(test_vectors[k % N_TEST_VECTORS], attribution); }
    else if (work == 3) { forward_fp32(test_vectors[k % N_TEST_VECTORS]); dashboard("ATTACK", 0.99f, "H_L0.01_weight", 0, 0, 0, -1.0f); }
    else                { delay(2); }       // idle
    k++;
    if (millis() - lastS >= 10) { sumI += ina219.getCurrent_mA(); ns++; lastS = millis(); }
  }
  return ns ? (float)(sumI / ns) : 0.0f;
}
float lat_us(int work) {                    // clean per-inference latency (no I2C), N=3000
  const int N = 3000; unsigned long t0 = micros();
  for (int i = 0; i < N; i++) {
    forward_fp32(test_vectors[i % N_TEST_VECTORS]);
    if (work == 2) gradient_x_input(test_vectors[i % N_TEST_VECTORS], attribution);
  }
  return (float)(micros() - t0) / N;
}
void energy_run() {
  display.clearDisplay(); display.setTextColor(SH110X_WHITE); display.setTextSize(1);
  display.setCursor(0, 24); display.println("INA219 energy..."); display.display();
  if (!ina219.begin()) {
    Serial.println("INA219 NOT found at 0x40 - check VCC/GND/SDA/SCL wiring.");
    display.clearDisplay(); display.setCursor(0, 20); display.println("INA219 NOT found");
    display.setCursor(0, 32); display.println("check 0x40 wiring"); display.display(); return;
  }
  ina219.setCalibration_16V_400mA();
  Serial.println("=== INA219 ENERGY (WiFi off; power via battery through Vin+/Vin-) ===");
  float V = ina219.getBusVoltage_V();
  float I_idle = meas_current_mA(0);
  float I_det  = meas_current_mA(1);
  float I_xai  = meas_current_mA(2);
  float I_oled = meas_current_mA(3);
  float t_det  = lat_us(1);
  float t_xai  = lat_us(2);
  float P_idle = V*I_idle, P_det = V*I_det, P_xai = V*I_xai, P_oled = V*I_oled;   // mW
  float E_det  = P_det * t_det;    // nJ (mW * us)
  float E_xai  = P_xai * t_xai;    // nJ
  float dE_xai = E_xai - E_det;    // marginal XAI energy per inference (nJ)
  Serial.printf("Bus voltage: %.3f V\n", V);
  Serial.printf("idle      : %.2f mA  %.1f mW\n", I_idle, P_idle);
  Serial.printf("detection : %.2f mA  %.1f mW  t=%.1f us  E=%.0f nJ  (dP=%.1f mW)\n", I_det, P_det, t_det, E_det, P_det - P_idle);
  Serial.printf("det + XAI : %.2f mA  %.1f mW  t=%.1f us  E=%.0f nJ  (dP=%.1f mW)\n", I_xai, P_xai, t_xai, E_xai, P_xai - P_idle);
  Serial.printf("marginal XAI energy/inference : %.0f nJ\n", dE_xai);
  Serial.printf("OLED update: %.2f mA  (dP vs det = %.1f mW)\n", I_oled, P_oled - P_det);
  if (I_det < 0.5f) Serial.println("NOTE: ~0 current -> INA219 not in the power path. Power via battery through Vin+/Vin- with USB out.");
  display.clearDisplay(); display.setTextColor(SH110X_WHITE); display.setTextSize(1);
  display.setCursor(0, 0);  display.printf("ENERGY  %.2fV", V);
  display.setCursor(0, 12); display.printf("idle %.0f mW", P_idle);
  display.setCursor(0, 24); display.printf("det  %.0fmW %.1fuJ", P_det, E_det/1000.0f);
  display.setCursor(0, 36); display.printf("+XAI %.0fmW %.1fuJ", P_xai, E_xai/1000.0f);
  display.setCursor(0, 48); display.printf("XAI dE %.1f uJ", dE_xai/1000.0f);
  display.display();
}
#endif

void loop() {
#if ENERGY_MODE
  delay(1000);                    // energy_run() already executed in setup()
#elif STREAM_MODE
  stream_loop();
#else
  demo_loop();
#endif
}
