#!/usr/bin/env python3
"""Make nbaiot_test_stream.csv - real N-BaIoT test rows for the on-device confusion matrix.

This is the ONE optional prep step that upgrades the demo from "5 vectors correct" to a
real on-device accuracy / benign-FPR / recall number on hundreds of held-out samples.

HOW TO USE (in Kaggle, ~2 minutes):
  Open notebook 11 (grad_x_input_export_mlp_small) or 13 (xai_scorecard_mlp_small).
  Run it up to and including the cell that selects the 18 features and builds the test set.
  Then paste the block below into a new cell at the bottom and run it. Download the CSV it
  writes and drop it into the live/ folder next to stream_rows.py.

KEY POINT: the firmware standardizes on-device with scaler.h, so this file must contain the
RAW (pre-StandardScaler) 18 features - exactly like demo_raw.csv - plus a `label` column.
"""

SNIPPET = r'''
# ---- paste into notebook 11 or 13, after feature selection + train ----
import numpy as np, pandas as pd

SEL = ["H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
 "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance","HH_L0.1_radius",
 "HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance","HH_L1_pcc","H_L1_variance",
 "HpHp_L3_radius","HH_jit_L0.01_variance","HH_L3_covariance","HH_jit_L3_variance"]

N = 1000  # total rows to export (balanced benign/attack)

# X_test_raw: the held-out test rows as a DataFrame of the RAW (pre-scaler) 115 or 18 features.
# In notebooks 8/11/13 this is the test split BEFORE scaler.transform(). If your variable holds
# all 115 columns, this still works because we index by name. y_test: 0/1 labels.
Xraw = pd.DataFrame(X_test_raw)[SEL].reset_index(drop=True)   # <-- ensure columns are the raw features
lab  = pd.Series(np.asarray(y_test).astype(int), name="label").reset_index(drop=True)
df = pd.concat([Xraw, lab], axis=1)

benign, attack = df[df.label == 0], df[df.label == 1]
k = min(N // 2, len(benign), len(attack))
out = (pd.concat([benign.sample(k, random_state=0), attack.sample(k, random_state=0)])
         .sample(frac=1, random_state=0).reset_index(drop=True))
out.to_csv("nbaiot_test_stream.csv", index=False)
print("wrote nbaiot_test_stream.csv:", len(out), "rows  (benign:", (out.label==0).sum(),
      " attack:", (out.label==1).sum(), ")")
# sanity: on-device verdicts should match this offline accuracy closely
# ---------------------------------------------------------------------
'''

if __name__ == "__main__":
    print(__doc__)
    print("Copy the block below into a Kaggle cell:\n")
    print(SNIPPET)
