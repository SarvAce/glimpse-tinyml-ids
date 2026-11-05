#!/usr/bin/env python3
"""Make demo_diverse.csv — a DIVERSE, never-trained-on N-BaIoT stream for the ESP32 demo.

WHY THIS FILE EXISTS
The flashed firmware carries scaler.h + weights for the 18 N-BaIoT *AfterImage* features in a
fixed order. CIC-IoT-2023 (and UNSW, Bot-IoT, ...) use completely different features, so their
rows CANNOT be fed to this firmware — the numbers would land in the wrong feature slots and the
verdicts would be meaningless. To stream a different dataset you must flash a model trained on
THAT dataset (see the CIC-IoT export path).

What this gives instead: maximum diversity *within* N-BaIoT — the last 15% of every capture,
stratified across ALL 9 devices x ALL 11 classes
(benign + 5 gafgyt + 5 mirai), shuffled so benign and attack interleave. That makes all four
confusion-matrix cells move.

CAVEAT - these rows are NOT provably unseen. NB11 trained on a label-stratified random sample of
each WHOLE capture, not on its first 85%, so roughly 5% of any tail slice was in the training set
(more for the smaller devices), plus temporal neighbours of training rows. Accuracy measured on
this stream is therefore optimistic by an unmeasured margin. Use demo_heldout.csv from the K2
notebook instead when a defensible on-device number is needed: it regenerates NB11's own split
with random_state=SEED and takes rows from the actual test partition.

HOW TO USE (Kaggle, ~2 min): open any notebook with the N-BaIoT dataset added, paste the SNIPPET
below into a cell, run, download demo_diverse.csv into the live/ folder, then run demo_diverse.bat.
"""

SNIPPET = r'''
# ---- paste into a Kaggle notebook that has the N-BaIoT dataset added ----
import os, glob, numpy as np, pandas as pd

SEL = ["H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
 "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance","HH_L0.1_radius",
 "HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance","HH_L1_pcc","H_L1_variance",
 "HpHp_L3_radius","HH_jit_L0.01_variance","HH_L3_covariance","HH_jit_L3_variance"]

CANDIDATES=["/kaggle/input/datasets/mkashifn/nbaiot-dataset","/kaggle/input/nbaiot-dataset","/kaggle/input/n-baiot-dataset"]
DATA_DIR=next((d for d in CANDIDATES if os.path.isdir(d)),None)
if DATA_DIR is None:
    h=glob.glob("/kaggle/input/**/*.benign.csv",recursive=True); DATA_DIR=os.path.dirname(h[0])
print("DATA_DIR:",DATA_DIR)

ATTACKS=["gafgyt.combo","gafgyt.junk","gafgyt.scan","gafgyt.tcp","gafgyt.udp",
         "mirai.ack","mirai.scan","mirai.syn","mirai.udp","mirai.udpplain"]
TAIL        = 0.15   # last 15% of each capture (NOT provably unseen - see the caveat above)
PER_BENIGN  = 200    # rows per device for benign  (more benign => false positives become visible)
PER_ATTACK  = 25     # rows per (device, attack subtype)

parts=[]
for dev in range(1,10):
    for t in ["benign"]+ATTACKS:
        p=os.path.join(DATA_DIR,f"{dev}.{t}.csv")
        if not os.path.exists(p): continue
        df=pd.read_csv(p)
        tail=df.iloc[int(len(df)*(1-TAIL)):]              # last 15% by file order
        k=min(PER_BENIGN if t=="benign" else PER_ATTACK, len(tail))
        if k==0: continue
        s=tail.sample(k, random_state=0)[SEL].copy()
        s["label"]=0 if t=="benign" else 1
        s["__dev"]=dev; s["__type"]=t
        parts.append(s)

out=pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=0).reset_index(drop=True)
out[SEL+["label"]].to_csv("demo_diverse.csv", index=False)
print(f"wrote demo_diverse.csv: {len(out)} rows | benign {int((out.label==0).sum())} attack {int((out.label==1).sum())}")
print("devices covered:", sorted(out.__dev.unique()))
print("classes covered:", len(out.__type.unique()), "->", sorted(out.__type.unique()))
print("\nper-class counts:\n", out.__type.value_counts().to_string())
# ---- end snippet ----
'''

if __name__ == "__main__":
    print(__doc__); print("Paste this into a Kaggle notebook:\n"); print(SNIPPET)
