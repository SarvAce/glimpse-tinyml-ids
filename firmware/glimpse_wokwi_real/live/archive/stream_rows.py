#!/usr/bin/env python3
"""Stage 1 - stream RAW 18-feature rows to the ESP32 over serial (the edge-path proof).

The ESP32 standardizes on-device (scaler.h), classifies + explains each row live on the
OLED, and - if the CSV carries a `label` column - scores itself into an on-device
confusion matrix (accuracy / recall / benign-FPR) that you can read back with --report.

  # A) visual demo, 5 known real vectors (BENIGN once, ATTACK x4), cycling on the OLED:
  python stream_rows.py --port COM5 --csv demo_raw.csv --rate 3 --loop

  # B) on-device evaluation on a real N-BaIoT test set (raw 18 cols + a `label` col):
  python stream_rows.py --port COM5 --csv nbaiot_test_stream.csv --rate 200 --reset --report

Close the Arduino Serial Monitor first - only one program can own the COM port.
"""
import argparse, csv, time, sys
try:
    import serial
except ImportError:
    sys.exit("Install pyserial:  pip install pyserial")

FEATURES = ["H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
 "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance","HH_L0.1_radius",
 "HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance","HH_L1_pcc","H_L1_variance",
 "HpHp_L3_radius","HH_jit_L0.01_variance","HH_L3_covariance","HH_jit_L3_variance"]

def load_rows(path):
    """Return (rows, has_labels). Each row is 18 floats, optionally + int label as a 19th item."""
    with open(path, newline="") as f:
        head = f.readline(); f.seek(0)
        if any(c.isalpha() for c in head):              # named header -> select by column name
            r = csv.DictReader(f)
            cols = r.fieldnames or []
            miss = [c for c in FEATURES if c not in cols]
            if miss:
                sys.exit(f"CSV missing feature columns, e.g. {miss[:3]} (need the 18 raw features)")
            lab = "label" if "label" in cols else None
            rows = []
            for d in r:
                row = [float(d[c]) for c in FEATURES]
                if lab is not None:
                    row.append(int(float(d[lab])))
                rows.append(row)
            return rows, (lab is not None)
        # headerless: first 18 fields = features, optional 19th = label (as in demo_raw.csv)
        rows, has = [], False
        for ln in f:
            if not ln.strip():
                continue
            parts = ln.split(",")
            row = [float(x) for x in parts[:18]]
            if len(parts) >= 19:
                row.append(int(float(parts[18]))); has = True
            rows.append(row)
        return rows, has

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. COM5 (Windows) or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--rate", type=float, default=5.0, help="vectors/second")
    ap.add_argument("--loop", action="store_true", help="repeat the file forever")
    ap.add_argument("--reset", action="store_true", help="clear on-device counters before streaming")
    ap.add_argument("--report", action="store_true", help="print the on-device confusion matrix after streaming")
    a = ap.parse_args()

    rows, has = load_rows(a.csv)
    if not rows:
        sys.exit("No rows loaded.")
    print(f"{len(rows)} rows ({'labelled -> on-device scoring' if has else 'unlabelled'}) "
          f"-> {a.port} @ {a.baud}, {a.rate}/s" + (" [looping]" if a.loop else ""))
    ser = serial.Serial(a.port, a.baud, timeout=1); time.sleep(2)
    dt = 1.0 / a.rate if a.rate > 0 else 0
    sent = 0
    try:
        if a.reset:
            ser.write(b"RESET\n"); time.sleep(0.05)
        while True:
            for row in rows:
                line = ",".join(f"{v:.6f}" for v in row[:18])
                if len(row) > 18:
                    line += f",{int(row[18])}"
                ser.write((line + "\n").encode())
                sent += 1
                if ser.in_waiting:                       # drain the board's replies (avoid TX backpressure)
                    ser.read(ser.in_waiting)
                if dt:
                    time.sleep(dt)
            if not a.loop:
                break
        if a.report:
            time.sleep(0.4); ser.reset_input_buffer(); ser.write(b"REPORT\n"); time.sleep(0.6)
            print("---- on-device report ----")
            while ser.in_waiting:
                sys.stdout.write(ser.readline().decode(errors="replace"))
    except KeyboardInterrupt:
        print(f"\nstopped after {sent} rows.")
    finally:
        ser.close()

if __name__ == "__main__":
    main()
