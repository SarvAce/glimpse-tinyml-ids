#!/usr/bin/env python3
"""host_check.py - the host side of the board's five-vector check (K2, local part).

Reads the firmware's own headers, standardises live/demo_raw_labeled.csv with scaler.h,
confirms it reproduces test_vectors.h, and runs the deployed FP32 forward and analytic
backward pass to produce the values the board should print.

Nothing here touches the board. It exists so that the five-vector check has an expected
answer computed from the same weights the board carries, rather than from a notebook that
may have drifted.

Run from the glimpse_wokwi_real/ directory:
    python3 live/host_check.py
    python3 live/host_check.py > logs/host_five_vector_check.txt
"""
import re
import sys
import numpy as np

FEATURES = [
    "H_L0.01_weight", "HH_L0.1_weight", "HH_L0.01_magnitude", "HpHp_L0.1_weight",
    "HH_L0.01_std", "HpHp_L0.1_std", "HH_L0.01_pcc", "HH_L0.01_covariance",
    "HH_L0.1_radius", "HH_L0.1_covariance", "HpHp_L0.01_pcc", "HpHp_L0.01_covariance",
    "HH_L1_pcc", "H_L1_variance", "HpHp_L3_radius", "HH_jit_L0.01_variance",
    "HH_L3_covariance", "HH_jit_L3_variance",
]
TYPES = ["benign", "gafgyt.tcp", "mirai.scan", "mirai.ack", "gafgyt.combo"]


def c_array(path, name, n):
    """Parse a C float array out of a header. Tolerates macro-sized declarations and
    the trailing 'f' on every literal."""
    t = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(re.escape(name) + r"\s*\[[^\]]*\]\s*=\s*\{(.*?)\}\s*;", t, re.S)
    if not m:
        sys.exit(f"{name} not found in {path}")
    vals = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))]
    if len(vals) != n:
        sys.exit(f"{name}: parsed {len(vals)} values, expected {n}")
    return np.array(vals, dtype=np.float64)


MEAN = c_array("scaler.h", "SCALER_MEAN", 18)
STD = c_array("scaler.h", "SCALER_STD", 18)
W1 = c_array("gradxinput_weights.h", "W1", 1152).reshape(18, 64)
B1 = c_array("gradxinput_weights.h", "BIAS1", 64)
W2 = c_array("gradxinput_weights.h", "W2", 2048).reshape(64, 32)
B2 = c_array("gradxinput_weights.h", "B2", 32)
W3 = c_array("gradxinput_weights.h", "W3", 32)
B3 = c_array("gradxinput_weights.h", "B3", 1)

tv_txt = open("test_vectors.h", encoding="utf-8").read()
rows = re.findall(r"\{\s*(-?[\d.]+f(?:\s*,\s*-?[\d.]+f){17})\s*\}", tv_txt)
if len(rows) != 5:
    sys.exit(f"test_vectors.h: parsed {len(rows)} rows, expected 5")
TV = np.array([[float(x.strip().rstrip("f")) for x in r.split(",")] for r in rows])
TVLAB = [int(x) for x in re.search(
    r"test_vector_labels\[[^\]]*\]\s*=\s*\{([^}]*)\}", tv_txt).group(1).split(",")]


def forward_backward(z):
    """The deployed unified pass: FP32 forward, then analytic d(logit)/d(z)."""
    a1 = z @ W1 + B1
    h1 = np.maximum(a1, 0.0)
    a2 = h1 @ W2 + B2
    h2 = np.maximum(a2, 0.0)
    logit = float((h2 @ W3 + B3).reshape(()))
    p = 1.0 / (1.0 + np.exp(-logit))
    g2 = W3 * (a2 > 0)
    g1 = (W2 @ g2) * (a1 > 0)
    g0 = W1 @ g1
    return logit, p, g0


raw = np.loadtxt("live/demo_raw_labeled.csv", delimiter=",")
X, y = raw[:, :18], raw[:, 18].astype(int).tolist()
print(f"demo_raw_labeled.csv : {X.shape[0]} rows x {X.shape[1]} features, labels {y}")
print(f"scaler.h             : 18 means, 18 stds")
print(f"gradxinput_weights.h : 18-64-32-1, {18*64 + 64 + 64*32 + 32 + 32 + 1} parameters")

Z = (X - MEAN) / STD
d = np.abs(Z - TV)
print("\n--- step 1: does the raw CSV standardise to test_vectors.h? ---")
print(f"max abs diff   : {d.max():.3e}   (gate: < 1e-4)")
print(f"per-row max    : {np.array2string(d.max(axis=1), precision=3)}")
print(f"labels agree   : {y == TVLAB}  (csv {y} / header {TVLAB})")
print(f"VERDICT        : {'MATCH' if d.max() < 1e-4 else 'MISMATCH - stop here'}")
if d.max() >= 1e-4:
    sys.exit(1)

print("\n--- step 2: host forward + analytic backward on those five rows ---")
hdr = f"{'#':>2}  {'type':<13} {'label':>5} {'logit':>10} {'p':>9} {'verdict':>8}  {'top feature':<22} {'|dz/dx|':>9}  ok"
print(hdr)
print("-" * len(hdr))
expected = []
for i, z in enumerate(TV):
    logit, p, g0 = forward_backward(z)
    k = int(np.argmax(np.abs(g0)))
    verdict = "ATTACK" if p >= 0.5 else "BENIGN"   # the firmware uses >=
    ok = "OK" if (p >= 0.5) == bool(TVLAB[i]) else "WRONG"
    print(f"{i:>2}  {TYPES[i]:<13} {TVLAB[i]:>5} {logit:>10.4f} {p:>9.6f} {verdict:>8}  "
          f"{FEATURES[k]:<22} {abs(g0[k]):>9.4f}  {ok}")
    expected.append((verdict, p, FEATURES[k], TVLAB[i]))

print("\n--- step 3: what the board should print, line for line ---")
print("(the firmware prints p to 3 decimals, so compare at that precision)")
for verdict, p, feat, lab in expected:
    print(f"  {verdict} p={p:.3f} top={feat} | label={lab} OK")

n_ok = sum(1 for v, p, f, l in expected if (p >= 0.5) == bool(l))
print(f"\nhost agrees with the labels on {n_ok}/5 vectors.")
