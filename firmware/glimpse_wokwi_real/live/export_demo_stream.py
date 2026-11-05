#!/usr/bin/env python3
"""Make demo_stream.csv — a narrative benign-then-attack stream of REAL N-BaIoT rows
for the live dashboard (live_dashboard.py).

The firmware standardizes on-device with scaler.h, so this file holds the RAW (pre-
StandardScaler) 18 features in the exact firmware order, plus a `label` column
(0=benign, 1=attack). Benign rows come first (calm, green), then an attack burst
(the board lights up) — a clean story to run in front of the reviewer.

HOW TO USE (Kaggle, ~2 min):
  Open notebook 11 (grad_x_input_export_mlp_small) or 13 (xai_scorecard_mlp_small).
  Run it through feature selection + the test split (so X_test_raw and y_test exist,
  with X_test_raw carrying the RAW feature columns by name). Paste the SNIPPET below
  into a new cell, run, download demo_stream.csv, drop it into the live/ folder.
"""

SNIPPET = r'''
# ---- paste into notebook 11 or 13, AFTER feature selection + test split ----
import numpy as np, pandas as pd
SEL = ["H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
 "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance","HH_L0.1_radius",
 "HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance","HH_L1_pcc","H_L1_variance",
 "HpHp_L3_radius","HH_jit_L0.01_variance","HH_L3_covariance","HH_jit_L3_variance"]

N_BENIGN, N_ATTACK = 150, 150          # tune: ~300 rows ≈ 40 s at --rate 8

# X_test_raw = held-out test rows as a DataFrame of the RAW (pre-scaler) features (115 or 18),
# columns indexable by name. y_test = 0/1 labels.
Xraw = pd.DataFrame(X_test_raw)[SEL].reset_index(drop=True)
lab  = pd.Series(np.asarray(y_test).astype(int), name="label").reset_index(drop=True)
df   = pd.concat([Xraw, lab], axis=1)

benign = df[df.label == 0].sample(min(N_BENIGN, int((df.label==0).sum())), random_state=0)
attack = df[df.label == 1].sample(min(N_ATTACK, int((df.label==1).sum())), random_state=0)
out = pd.concat([benign, attack]).reset_index(drop=True)      # benign first, then attack burst
out.to_csv("demo_stream.csv", index=False)
print("wrote demo_stream.csv:", len(out), "rows | benign", len(benign), "attack", len(attack))
# ---- end snippet ----
'''

if __name__ == "__main__":
    print(__doc__); print("Paste this into the Kaggle notebook:\n"); print(SNIPPET)
