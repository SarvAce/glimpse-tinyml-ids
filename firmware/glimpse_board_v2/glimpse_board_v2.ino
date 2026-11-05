// GLIMPSE board v2: the on-board measurements for the paper.
//   MODE 1  bench   cold-start series (the board resets itself N_COLD times), warm timings,
//                   footprint and a five-vector check against the host
//   MODE 2  stream  answers one CSV row per line; drive it with host/stream_compare.py
//   MODE 3  energy  INA219 in the battery line; results are kept in flash and printed
//                   again on the next boot over USB
// Board: ESP32-S3-DevKitC-1 N16R8, Arduino-ESP32 3.3.x, CPU 240 MHz, Wi-Fi and BT off.
// The order of runs and what to write down are in BOARD_RUNBOOK.md.

#define MODE      3   // 1 = bench, 2 = stream, 3 = energy
#define MODEL_20F 1   // 0 = deployed 18-feature model, 1 = 20-feature model from NB30 (copy board_export/*.h here)
#define UART_LOG  0   // 1 = also print on Serial1, TX = GPIO17 (USB-UART adapter: its RX and GND only)

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>
#include <Adafruit_INA219.h>
#include <Preferences.h>
#include <esp_system.h>
#include <esp_attr.h>
#include <esp_idf_version.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdarg.h>

#define SDA_PIN     8
#define SCL_PIN     9
#define OLED_ADDR   0x3C
#define UART_TX_PIN 17
#define N_WARM      1000  // timed calls per workload
#define N_COLD      30    // resets in the cold-start series
#define IG_STEPS    32    // as in NB29/NB30
#define E_WIN_S     10    // seconds per energy window
#define E_ROUNDS    3

// ---------------------------------------------------------------- model files
#if MODEL_20F
  #if !__has_include("model_20f.h")
    #error "MODEL_20F 1 needs model_20f.h, scaler_20f.h, features_20f.h, test_vectors_20f.h (and tree_20f.h) from NB30 board_export/"
  #endif
  #include "model_20f.h"
  #include "scaler_20f.h"
  #include "features_20f.h"
  #include "test_vectors_20f.h"   // also HOST_Z, HOST_P, HOST_TOP
  #if __has_include("tree_20f.h")
    #include "tree_20f.h"
    #define HAVE_TREE 1
  #endif
  static const char* MODEL_TAG = "20f";
#else
  #include "gradxinput_weights.h"  // deployed weights, N_IN 18
  #include "scaler.h"
  #include "test_vectors.h"
  const char* FEATURE_NAMES[N_IN] = {
    "H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
    "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance",
    "HH_L0.1_radius","HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance",
    "HH_L1_pcc","H_L1_variance","HpHp_L3_radius","HH_jit_L0.01_variance",
    "HH_L3_covariance","HH_jit_L3_variance" };
  // host values for these five vectors, from glimpse_wokwi_real/logs/host_five_vector_check.txt
  static const float HOST_Z[N_TEST_VECTORS]  = { -18.5250f, 2.5054f, 15.5091f, 29.2106f, 21.6801f };
  static const int   HOST_TOP[N_TEST_VECTORS] = { 0, 2, 0, 0, 0 };
  #if __has_include("tree_18f.h")
    #include "tree_18f.h"
    #define HAVE_TREE 1
  #endif
  static const char* MODEL_TAG = "18f";
#endif
#ifndef HAVE_TREE
  #define HAVE_TREE 0
#endif
#if HAVE_TREE
static_assert(TREE_TV_LEN == N_IN, "tree header and model header have different feature counts");
#endif
#define Z_TOL 1e-3f   // host logits for 18f are given to 4 decimals

Adafruit_SH1106G display(128, 64, &Wire, -1, 400000, 400000);   // keep the bus at 400 kHz after each update
Adafruit_INA219 ina219;
Preferences prefs;

// Types used in function signatures go here, above the first function: the Arduino IDE
// inserts its generated prototypes just before the first function.
struct Stat { float mean, p50, p99, mn, mx; };

// ---------------------------------------------------------------- output (USB, and Serial1 if UART_LOG)
static char obuf[256];
void out(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); vsnprintf(obuf, sizeof(obuf), fmt, ap); va_end(ap);
  Serial.print(obuf);
#if UART_LOG
  Serial1.print(obuf);
#endif
}
void oled(const char* l0, const char* l1, const char* l2, const char* l3, const char* l4) {
  const char* L[5] = { l0, l1, l2, l3, l4 };
  display.clearDisplay(); display.setTextColor(SH110X_WHITE); display.setTextSize(1);
  for (int i = 0; i < 5; i++) { display.setCursor(0, i * 12); display.print(L[i]); }
  display.display();
}

// ---------------------------------------------------------------- model (same code as the deployed firmware)
static float h1[N_H1], h2[N_H2], grad_h2[N_H2], grad_h1[N_H1], grad_x[N_IN], attribution[N_IN];
static volatile float sink = 0;

float forward_fp32(const float* x) {
  for (int j = 0; j < N_H1; j++) { float s = BIAS1[j]; for (int i = 0; i < N_IN; i++) s += W1[i*N_H1+j]*x[i]; h1[j] = s > 0 ? s : 0; }
  for (int j = 0; j < N_H2; j++) { float s = B2[j];   for (int i = 0; i < N_H1; i++) s += W2[i*N_H2+j]*h1[i]; h2[j] = s > 0 ? s : 0; }
  float z = B3[0]; for (int j = 0; j < N_H2; j++) z += W3[j]*h2[j]; return z;
}
void gradient_x_input(const float* x, float* out) {   // grad_x = dz/dx (saliency source), out = grad_x * x
  for (int j = 0; j < N_H2; j++) grad_h2[j] = (h2[j] > 0) ? W3[j] : 0;
  for (int i = 0; i < N_H1; i++) { float s = 0; for (int j = 0; j < N_H2; j++) s += W2[i*N_H2+j]*grad_h2[j]; grad_h1[i] = (h1[i] > 0) ? s : 0; }
  for (int k = 0; k < N_IN; k++) { float s = 0; for (int i = 0; i < N_H1; i++) s += W1[k*N_H1+i]*grad_h1[i]; grad_x[k] = s; out[k] = s * x[k]; }
}
int argmax_abs(const float* a, int n) { int b = 0; float m = -1; for (int i = 0; i < n; i++) { float v = fabsf(a[i]); if (v > m) { m = v; b = i; } } return b; }
void standardize(const float* raw, float* z) { for (int i = 0; i < N_IN; i++) z[i] = (raw[i] - SCALER_MEAN[i]) / SCALER_STD[i]; }
float explain(const float* z, int* top) {             // one explained verdict; returns the logit
  float logit = forward_fp32(z); gradient_x_input(z, attribution); *top = argmax_abs(grad_x, N_IN); return logit;
}
static inline float sigm(float z) { return 1.0f / (1.0f + expf(-z)); }

static float ig_x[N_IN], ig_acc[N_IN], ig_base[N_IN];  // baseline left at 0: its value does not change the timing
void integrated_gradients(const float* x, float* res) {
  for (int k = 0; k < N_IN; k++) ig_acc[k] = 0;
  for (int s = 1; s <= IG_STEPS; s++) {
    float a = (float)s / IG_STEPS;
    for (int k = 0; k < N_IN; k++) ig_x[k] = ig_base[k] + a * (x[k] - ig_base[k]);
    forward_fp32(ig_x); gradient_x_input(ig_x, attribution);
    for (int k = 0; k < N_IN; k++) ig_acc[k] += grad_x[k];
  }
  for (int k = 0; k < N_IN; k++) res[k] = (x[k] - ig_base[k]) * ig_acc[k] / IG_STEPS;
}
#if HAVE_TREE
float tree_p(const float* raw) {                       // raw (unscaled) features, as the tree was trained
  int n = 0;
  while (TREE_FEATURE[n] >= 0) n = (raw[TREE_FEATURE[n]] <= TREE_THRESHOLD[n]) ? TREE_LEFT[n] : TREE_RIGHT[n];
  return TREE_P[n];
}
static inline const float* tree_row(int v) { return &TREE_TV_RAW[(v % TREE_TV_ROWS) * TREE_TV_LEN]; }
#endif

// ---------------------------------------------------------------- timing helpers
static inline uint32_t cyc() { return ESP.getCycleCount(); }
static float cyc_us(double c) { return (float)(c / getCpuFrequencyMhz()); }
int cmp_u32(const void* a, const void* b) { uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b; return (x > y) - (x < y); }
Stat stat_of(uint32_t* c, int n) {
  Stat r = { 0, 0, 0, 0, 0 }; if (n <= 0) return r;
  double s = 0; for (int i = 0; i < n; i++) s += c[i];
  qsort(c, n, sizeof(uint32_t), cmp_u32);
  r.mean = cyc_us(s / n); r.p50 = cyc_us(c[n / 2]); r.p99 = cyc_us(c[(int)(0.99 * (n - 1))]); r.mn = cyc_us(c[0]); r.mx = cyc_us(c[n - 1]);
  return r;
}

// ================================================================ MODE 1: bench
#if MODE == 1
struct ColdLog { uint32_t magic, n_in, k; uint32_t fwd[N_COLD], bwd[N_COLD], fwd2[N_COLD], bwd2[N_COLD], tree[N_COLD]; };
static RTC_NOINIT_ATTR ColdLog cold;
#define COLD_MAGIC 0x474C4D50u

// First thing in setup(): after a reset the model's code and weights are not in the cache.
void cold_step() {
  if (esp_reset_reason() != ESP_RST_SW || cold.magic != COLD_MAGIC || cold.n_in != N_IN || cold.k > N_COLD) {
    cold.magic = COLD_MAGIC; cold.n_in = N_IN; cold.k = 0;
  }
  if (cold.k >= N_COLD) return;
  int k = cold.k, top; const float* x = test_vectors[k % N_TEST_VECTORS];
  uint32_t t0 = cyc(); float z = forward_fp32(x); uint32_t t1 = cyc();
  gradient_x_input(x, attribution); top = argmax_abs(grad_x, N_IN); uint32_t t2 = cyc();
  cold.fwd[k] = t1 - t0; cold.bwd[k] = t2 - t1;
  t0 = cyc(); z += forward_fp32(x); t1 = cyc();                      // second pass, same boot
  gradient_x_input(x, attribution); top += argmax_abs(grad_x, N_IN); t2 = cyc();
  cold.fwd2[k] = t1 - t0; cold.bwd2[k] = t2 - t1;
#if HAVE_TREE
  t0 = cyc(); z += tree_p(tree_row(k)); t1 = cyc(); cold.tree[k] = t1 - t0;
#else
  cold.tree[k] = 0;
#endif
  sink = z + top;
  cold.k = k + 1;
  if (cold.k < N_COLD) esp_restart();
}

enum { W_STD, W_FWD, W_BWD, W_UNI, W_PIPE, W_IG, W_TREE, N_WORK };
const char* WNAME[N_WORK] = { "standardise raw -> z", "forward (verdict only)", "backward (after forward)",
                          "forward + backward + top-1", "raw -> verdict + top-1", "integrated gradients, 32 steps", "decision tree (raw input)" };
const char* WKEY[N_WORK] = { "std", "fwd", "bwd", "fwd_bwd", "raw_to_verdict", "ig32", "tree" };
static uint32_t tc[N_WARM];
static Stat warm[N_WORK];
static float raw_tv[N_TEST_VECTORS][N_IN];
static float dev_z[N_TEST_VECTORS], dev_tree[N_TEST_VECTORS]; static int dev_top[N_TEST_VECTORS];

uint32_t run_once(int w, int i) {
  int v = i % N_TEST_VECTORS, top; const float* x = test_vectors[v]; float z[N_IN]; uint32_t t0 = 0, t1 = 0;
  switch (w) {
    case W_STD:  t0 = cyc(); standardize(raw_tv[v], z); t1 = cyc(); sink = z[0]; break;
    case W_FWD:  t0 = cyc(); sink = forward_fp32(x); t1 = cyc(); break;
    case W_BWD:  forward_fp32(x); t0 = cyc(); gradient_x_input(x, attribution); t1 = cyc(); sink = grad_x[0]; break;
    case W_UNI:  t0 = cyc(); sink = explain(x, &top); t1 = cyc(); sink = top; break;
    case W_PIPE: t0 = cyc(); standardize(raw_tv[v], z); sink = explain(z, &top); t1 = cyc(); sink = top; break;
    case W_IG:   t0 = cyc(); integrated_gradients(x, attribution); t1 = cyc(); sink = attribution[0]; break;
#if HAVE_TREE
    case W_TREE: { const float* r = tree_row(v); t0 = cyc(); sink = tree_p(r); t1 = cyc(); } break;
#endif
  }
  return t1 - t0;
}

void bench() {
  for (int v = 0; v < N_TEST_VECTORS; v++) for (int i = 0; i < N_IN; i++) raw_tv[v][i] = test_vectors[v][i] * SCALER_STD[i] + SCALER_MEAN[i];
  for (int v = 0; v < N_TEST_VECTORS; v++) {
    dev_z[v] = explain(test_vectors[v], &dev_top[v]);
#if HAVE_TREE
    dev_tree[v] = tree_p(tree_row(v));
#else
    dev_tree[v] = -1;
#endif
  }
  for (int w = 0; w < N_WORK; w++) {
    if (w == W_TREE && !HAVE_TREE) continue;
    int n = (w == W_IG) ? N_WARM / 5 : N_WARM;
    for (int i = 0; i < 50; i++) run_once(w, i);                      // warm-up, not recorded
    for (int i = 0; i < n; i++) tc[i] = run_once(w, i);
    warm[w] = stat_of(tc, n);
  }
}

void print_report() {
  out("\n=== GLIMPSE BENCH v2 | model %s | %d-%d-%d-1 | tree %s ===\n", MODEL_TAG, N_IN, N_H1, N_H2, HAVE_TREE ? "yes" : "no");
  out("chip %s rev %d | %lu MHz | flash %lu MB | PSRAM %lu MB\n", ESP.getChipModel(), ESP.getChipRevision(),
      (unsigned long)getCpuFrequencyMhz(), (unsigned long)(ESP.getFlashChipSize() >> 20), (unsigned long)(ESP.getPsramSize() >> 20));
#ifdef ESP_ARDUINO_VERSION_MAJOR
  out("Arduino-ESP32 %d.%d.%d | ", ESP_ARDUINO_VERSION_MAJOR, ESP_ARDUINO_VERSION_MINOR, ESP_ARDUINO_VERSION_PATCH);
#endif
  out("ESP-IDF %d.%d.%d | GCC %s | ", ESP_IDF_VERSION_MAJOR, ESP_IDF_VERSION_MINOR, ESP_IDF_VERSION_PATCH, __VERSION__);
#if defined(__OPTIMIZE_SIZE__)
  out("optimisation -Os\n");
#elif defined(__OPTIMIZE__)
  out("optimisation -O1 or higher (not -Os)\n");
#else
  out("optimisation -O0\n");
#endif
  out("build %s %s\n", __DATE__, __TIME__);

  size_t wb = sizeof(W1) + sizeof(BIAS1) + sizeof(W2) + sizeof(B2) + sizeof(W3) + sizeof(B3);
  out("\n-- footprint --\n");
  out("MLP weights (flash, float32) : %u bytes, %u parameters\n", (unsigned)wb, (unsigned)(wb / 4));
  out("scaler (flash)               : %u bytes\n", (unsigned)(sizeof(SCALER_MEAN) + sizeof(SCALER_STD)));
#if HAVE_TREE
  out("tree (flash)                 : %u bytes, %d nodes, depth %d\n", (unsigned)(sizeof(TREE_FEATURE) + sizeof(TREE_THRESHOLD) + sizeof(TREE_LEFT) + sizeof(TREE_RIGHT) + sizeof(TREE_P)), TREE_NODES, TREE_DEPTH);
#endif
  out("RAM buffers, explained pass  : %u bytes (IG adds %u)\n", (unsigned)(sizeof(h1) + sizeof(h2) + sizeof(grad_h2) + sizeof(grad_h1) + sizeof(grad_x) + sizeof(attribution)),
      (unsigned)(sizeof(ig_x) + sizeof(ig_acc) + sizeof(ig_base)));
  out("free heap now                : %lu bytes\n", (unsigned long)ESP.getFreeHeap());

  out("\n-- five test vectors: board vs host --\n");
  out(" #  label  z_board     z_host      |dz|      p_board   top_board  top_host  tree_board  tree_host\n");
  int okv = 0, okt = 0, okr = 0; float mdz = 0;
  for (int v = 0; v < N_TEST_VECTORS; v++) {
    float dz = fabsf(dev_z[v] - HOST_Z[v]); if (dz > mdz) mdz = dz;
    bool vv = (dev_z[v] >= 0) == (HOST_Z[v] >= 0), tt = dev_top[v] == HOST_TOP[v];
    okv += vv; okt += tt;
#if HAVE_TREE
    float ht = HOST_TREE_P[v]; okr += fabsf(dev_tree[v] - ht) < 1e-5f;
#else
    float ht = -1;
#endif
    out("%2d  %5d  %10.5f  %10.5f  %8.6f  %8.6f  %9d  %8d  %10.6f  %9.6f\n", v, test_vector_labels[v], dev_z[v], HOST_Z[v], dz, sigm(dev_z[v]), dev_top[v], HOST_TOP[v], dev_tree[v], ht);
  }
  out("verdicts %d/%d | top-1 %d/%d | max |dz| %.6f (limit %.4f) | tree %d/%d | %s\n", okv, N_TEST_VECTORS, okt, N_TEST_VECTORS, mdz, Z_TOL,
      okr, HAVE_TREE ? N_TEST_VECTORS : 0, (okv == N_TEST_VECTORS && okt == N_TEST_VECTORS && mdz < Z_TOL) ? "PASS" : "CHECK");

  uint32_t a[N_COLD]; Stat s;
  int nc = (cold.magic == COLD_MAGIC && cold.k == N_COLD) ? N_COLD : 0;
  out("\n-- cold start: first explained pass after a reset, %d resets (us) --\n", nc);
  out("%-34s %8s %8s %8s %8s %8s\n", "", "mean", "median", "p99", "min", "max");
  const char* cn[5] = { "forward, cold", "backward after cold forward", "forward + backward, cold", "forward + backward, 2nd pass", "tree, cold" };
  for (int r = 0; r < 5 && nc; r++) {
    if (r == 4 && !HAVE_TREE) continue;
    for (int i = 0; i < nc; i++) a[i] = r == 0 ? cold.fwd[i] : r == 1 ? cold.bwd[i] : r == 2 ? cold.fwd[i] + cold.bwd[i] : r == 3 ? cold.fwd2[i] + cold.bwd2[i] : cold.tree[i];
    s = stat_of(a, nc);
    out("%-34s %8.2f %8.2f %8.2f %8.2f %8.2f\n", cn[r], s.mean, s.p50, s.p99, s.mn, s.mx);
  }
  out("\n-- warm: %d timed calls each after 50 warm-up calls (IG: %d) (us) --\n", N_WARM, N_WARM / 5);
  out("%-34s %8s %8s %8s %8s %8s\n", "", "mean", "median", "p99", "min", "max");
  for (int w = 0; w < N_WORK; w++) {
    if (w == W_TREE && !HAVE_TREE) continue;
    out("%-34s %8.2f %8.2f %8.2f %8.2f %8.2f\n", WNAME[w], warm[w].mean, warm[w].p50, warm[w].p99, warm[w].mn, warm[w].mx);
  }
  out("explained verdict / verdict only (means): %.2fx | IG-32 / explained verdict: %.1fx\n",
      warm[W_UNI].mean / warm[W_FWD].mean, warm[W_IG].mean / warm[W_UNI].mean);

  out("\n-- machine-readable (BENCH: model,workload,mean,median,p99,min,max | COLD: model,reset,fwd,bwd,fwd_2nd,bwd_2nd,tree; us) --\n");
  for (int w = 0; w < N_WORK; w++) {
    if (w == W_TREE && !HAVE_TREE) continue;
    out("BENCH,%s,%s,%.3f,%.3f,%.3f,%.3f,%.3f\n", MODEL_TAG, WKEY[w], warm[w].mean, warm[w].p50, warm[w].p99, warm[w].mn, warm[w].mx);
  }
  for (int i = 0; i < nc; i++)
    out("COLD,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", MODEL_TAG, i, cyc_us(cold.fwd[i]), cyc_us(cold.bwd[i]), cyc_us(cold.fwd2[i]), cyc_us(cold.bwd2[i]), cyc_us(cold.tree[i]));
  out("=== END (press Enter in the Serial Monitor to print again) ===\n");
}
#endif

// ================================================================ MODE 2: stream
#if MODE == 2
void stream_loop() {
  static char line[640]; static int len = 0;
  static unsigned long seq = 0, tp = 0, fp = 0, fn = 0, tn = 0, lastDraw = 0;
  static float lastP = 0; static int lastTop = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n' && c != '\r') { if (len < (int)sizeof(line) - 1) line[len++] = c; continue; }
    if (!len) continue;
    line[len] = 0; len = 0;
    if (!strncmp(line, "INFO", 4))   { out("INFO,%s,%d,%d\n", MODEL_TAG, N_IN, HAVE_TREE); continue; }
    if (!strncmp(line, "RESET", 5))  { seq = tp = fp = fn = tn = 0; out("RESET,ok\n"); continue; }
    if (!strncmp(line, "REPORT", 6)) { out("REPORT,%lu,%lu,%lu,%lu,%lu\n", seq, tp, fp, fn, tn); continue; }
    float raw[N_IN]; int cnt = 0, label = -1; char* sv = NULL;
    char* tok = strtok_r(line, ",", &sv);
    while (tok && cnt < N_IN) { raw[cnt++] = strtof(tok, NULL); tok = strtok_r(NULL, ",", &sv); }
    if (cnt != N_IN) { out("ERR,fields=%d,expected=%d\n", cnt, N_IN); continue; }
    if (tok) label = atoi(tok);
    float z[N_IN]; int top;
    uint32_t t0 = cyc(); standardize(raw, z); float logit = explain(z, &top); uint32_t t1 = cyc();
    float tpr = -1; uint32_t t2 = 0, t3 = 0;
#if HAVE_TREE
    t2 = cyc(); tpr = tree_p(raw); t3 = cyc();
#endif
    float p = sigm(logit); int pred = p >= 0.5f;
    if (label == 1) { if (pred) tp++; else fn++; } else if (label == 0) { if (pred) fp++; else tn++; }
    out("R,%lu,%.7f,%.6f,%d,%.7f,%.2f,%.2f\n", seq++, p, logit, top, tpr, cyc_us(t1 - t0), cyc_us(t3 - t2));
    lastP = p; lastTop = top;
  }
  if (millis() - lastDraw > 500) {
    char a[24], b[24], d[24];
    snprintf(a, sizeof a, "STREAM %s  n=%lu", MODEL_TAG, seq);
    snprintf(b, sizeof b, "%s p=%.3f", lastP >= 0.5f ? "ATTACK" : "BENIGN", lastP);
    snprintf(d, sizeof d, "TP%lu FP%lu FN%lu", tp, fp, fn);
    oled(a, b, FEATURE_NAMES[lastTop], d, "run stream_compare.py");
    lastDraw = millis();
  }
}
#endif

// ================================================================ MODE 3: energy
#if MODE == 3
enum { E_IDLE, E_DET, E_XAI, E_IG, E_TREE, N_EWORK };
const char* ENAME[N_EWORK] = { "idle", "verdict", "verdict+saliency", "IG-32", "tree" };
const char* ESHORT[N_EWORK] = { "idle", "det", "xai", "ig32", "tree" };
struct ERes { uint32_t magic, runs, n[E_ROUNDS][N_EWORK]; float V[E_ROUNDS][N_EWORK], I[E_ROUNDS][N_EWORK], T[E_ROUNDS][N_EWORK], busy[E_ROUNDS][N_EWORK], E[E_ROUNDS][N_EWORK]; };
static ERes eres;
static bool have_res = false;
#define E_MAGIC 0x45474C4Du
static const char* EKEY = MODEL_TAG;     // NVS key: "18f" or "20f"

void work(int w, uint32_t i) {
  int v = i % N_TEST_VECTORS, top;
  switch (w) {
    case E_DET: sink = forward_fp32(test_vectors[v]); break;
    case E_XAI: sink = explain(test_vectors[v], &top); break;
    case E_IG:  integrated_gradients(test_vectors[v], attribution); break;
#if HAVE_TREE
    case E_TREE: sink = tree_p(tree_row(v)); break;
#endif
  }
}
// one window: ~5 ms of work, then one INA219 sample (V, I); energy by the trapezoid rule over the samples
void e_window(int w, int r) {
  uint32_t n = 0, ns = 0; double sV = 0, sI = 0, E = 0, busy = 0;
  uint32_t s0 = millis(); while (millis() - s0 < 1000) { if (w == E_IDLE) delay(1); else work(w, n++); }   // settle, not recorded
  n = 0;
  float V = ina219.getBusVoltage_V(), I = ina219.getCurrent_mA();
  uint32_t T0 = micros(), last = T0;
  while ((uint32_t)(micros() - T0) < (uint32_t)E_WIN_S * 1000000UL) {
    uint32_t b0 = micros();
    if (w == E_IDLE) delay(5);
    else while ((uint32_t)(micros() - b0) < 5000) work(w, n++);
    busy += (uint32_t)(micros() - b0);
    float V2 = ina219.getBusVoltage_V(), I2 = ina219.getCurrent_mA(); uint32_t now = micros();
    E += 0.5 * ((double)V * I + (double)V2 * I2) * (uint32_t)(now - last) * 1e-6;   // mW x s = mJ
    V = V2; I = I2; last = now; sV += V2; sI += I2; ns++;
  }
  eres.n[r][w] = n; eres.V[r][w] = sV / ns; eres.I[r][w] = sI / ns; eres.T[r][w] = (uint32_t)(last - T0) * 1e-6f; eres.busy[r][w] = busy * 1e-6; eres.E[r][w] = E;
}
void e_print() {
  if (!have_res) { out("no stored energy results for model %s\n", MODEL_TAG); return; }
  out("\n=== GLIMPSE ENERGY v2 | model %s | run %lu | %d rounds x %d s windows ===\n", MODEL_TAG, (unsigned long)eres.runs, E_ROUNDS, E_WIN_S);
  out("ENERGY,model,round,workload,V,I_mA,P_mW,T_s,busy_s,n,E_mJ\n");
  for (int r = 0; r < E_ROUNDS; r++) for (int w = 0; w < N_EWORK; w++) {
    if (w == E_TREE && !HAVE_TREE) continue;
    out("ENERGY,%s,%d,%s,%.4f,%.3f,%.2f,%.3f,%.3f,%lu,%.3f\n", MODEL_TAG, r, ESHORT[w], eres.V[r][w], eres.I[r][w], eres.V[r][w] * eres.I[r][w],
        eres.T[r][w], eres.busy[r][w], (unsigned long)eres.n[r][w], eres.E[r][w]);
  }
  out("\nper inference (mean over rounds; active = above idle in the same round)\n");
  out("%-18s %9s %9s %10s %12s %12s\n", "workload", "P_mW", "dP_mW", "t_us", "E_active_uJ", "E_total_uJ");
  float ea[N_EWORK] = { 0 };
  for (int w = 0; w < N_EWORK; w++) {
    if (w == E_TREE && !HAVE_TREE) continue;
    double P = 0, dP = 0, t = 0, Ea = 0, Et = 0;
    for (int r = 0; r < E_ROUNDS; r++) {
      double Pi = eres.E[r][E_IDLE] / eres.T[r][E_IDLE];                      // idle power, mW
      P += eres.E[r][w] / eres.T[r][w]; dP += eres.E[r][w] / eres.T[r][w] - Pi;
      if (eres.n[r][w]) { t += eres.busy[r][w] / eres.n[r][w] * 1e6; Ea += (eres.E[r][w] - Pi * eres.T[r][w]) / eres.n[r][w] * 1e3; Et += eres.E[r][w] / eres.n[r][w] * 1e3; }
    }
    P /= E_ROUNDS; dP /= E_ROUNDS; t /= E_ROUNDS; Ea /= E_ROUNDS; Et /= E_ROUNDS; ea[w] = Ea;
    if (w == E_IDLE) out("%-18s %9.2f %9s %10s %12s %12s\n", ENAME[w], P, "-", "-", "-", "-");
    else out("%-18s %9.2f %9.2f %10.2f %12.4f %12.4f\n", ENAME[w], P, dP, t, Ea, Et);
  }
  if (ea[E_DET] > 0) out("active energy, verdict+saliency / verdict: %.2fx\n", ea[E_XAI] / ea[E_DET]);
  out("=== END ===\n");
}
void e_oled() {
  char l[5][24]; double Pi = 0; for (int r = 0; r < E_ROUNDS; r++) Pi += eres.E[r][E_IDLE] / eres.T[r][E_IDLE]; Pi /= E_ROUNDS;
  snprintf(l[0], 24, "ENERGY %s %.2fV", MODEL_TAG, eres.V[0][E_IDLE]);
  snprintf(l[1], 24, "idle %.1f mW", Pi);
  for (int k = 0; k < 3; k++) {
    int w = (k == 0) ? E_DET : (k == 1) ? E_XAI : E_IG; double dP = 0, Ea = 0;
    for (int r = 0; r < E_ROUNDS; r++) { double pi = eres.E[r][E_IDLE] / eres.T[r][E_IDLE]; dP += eres.E[r][w] / eres.T[r][w] - pi; if (eres.n[r][w]) Ea += (eres.E[r][w] - pi * eres.T[r][w]) / eres.n[r][w] * 1e3; }
    snprintf(l[2 + k], 24, "%-4s+%.1fmW %.3guJ", ESHORT[w], dP / E_ROUNDS, Ea / E_ROUNDS);
  }
  oled(l[0], l[1], l[2], l[3], l[4]);
}
void energy_setup() {
  prefs.begin("glimpse", false);
  have_res = prefs.getBytesLength(EKEY) == sizeof(ERes) && prefs.getBytes(EKEY, &eres, sizeof(ERes)) == sizeof(ERes) && eres.magic == E_MAGIC;
  if (!ina219.begin()) { out("INA219 not found at 0x40: check VCC, GND, SDA=8, SCL=9\n"); oled("INA219 not found", "check wiring", "", "", ""); e_print(); return; }
  ina219.setCalibration_16V_400mA();
  double sI = 0; int k = 0; uint32_t t0 = millis();
  while (millis() - t0 < 1000) { sI += ina219.getCurrent_mA(); k++; delay(5); }
  float I0 = sI / k;
  if (I0 < 5.0f) {
    out("INA219 current %.2f mA: the INA219 is not in the power path (USB power?). Stored results:\n", I0);
    e_print(); if (have_res) e_oled(); else oled("ENERGY: no results", "run on battery", "USB unplugged", "", "");
    return;
  }
  oled("ENERGY RUN", "about 3.5 minutes", "do not touch", "results on OLED", "and in flash");
  uint32_t runs = have_res ? eres.runs + 1 : 1;
  memset(&eres, 0, sizeof eres);
  for (int r = 0; r < E_ROUNDS; r++)
    for (int j = 0; j < N_EWORK; j++) {
      int w = (j + r) % N_EWORK;                                   // rotate the order between rounds
      if (w == E_TREE && !HAVE_TREE) continue;
      char a[24]; snprintf(a, sizeof a, "round %d/%d: %s", r + 1, E_ROUNDS, ESHORT[w]); oled("ENERGY RUN", a, "", "", "");
      e_window(w, r);
    }
  eres.magic = E_MAGIC; eres.runs = runs; have_res = true;
  prefs.putBytes(EKEY, &eres, sizeof(ERes));
  e_print(); e_oled();
}
#endif

// ================================================================ setup / loop
void setup() {
#if MODE == 1
  cold_step();                       // before anything else touches the cache
#endif
#if MODE == 2
  Serial.setRxBufferSize(1024);     // a CSV row is about 300 bytes
#endif
  Serial.begin(115200);
#if UART_LOG
  Serial1.begin(115200, SERIAL_8N1, -1, UART_TX_PIN);
#endif
  delay(1500);                       // time for the Serial Monitor to attach
  Wire.begin(SDA_PIN, SCL_PIN); Wire.setClock(400000);
  if (!display.begin(OLED_ADDR, true)) out("OLED not found at 0x3C\n");
#if MODE == 1
  oled("BENCH", MODEL_TAG, "cold series done", "warm timings...", "");
  bench();
  char a[24], b[24], c[24];
  snprintf(a, sizeof a, "fwd %.1f us", warm[W_FWD].mean); snprintf(b, sizeof b, "fwd+bwd %.1f us", warm[W_UNI].mean);
  snprintf(c, sizeof c, "IG-32 %.0f us", warm[W_IG].mean);
  oled("BENCH done", MODEL_TAG, a, b, c);
  print_report();
#elif MODE == 2
  oled("STREAM", MODEL_TAG, "waiting for", "stream_compare.py", "");
  out("GLIMPSE stream v2 ready, model %s, %d features, tree %d\n", MODEL_TAG, N_IN, HAVE_TREE);
#elif MODE == 3
  energy_setup();
#endif
}

void loop() {
#if MODE == 2
  stream_loop();
#else
  static char line[16]; static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len) {
#if MODE == 1
        print_report();
#else
        e_print();
#endif
      }
      len = 0;
    } else if (len < (int)sizeof(line) - 1) line[len++] = c;
  }
  delay(20);
#endif
}
