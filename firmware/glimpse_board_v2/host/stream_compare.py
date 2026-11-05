"""Send the NB30 stream to the board (firmware MODE 2) one row at a time and compare each reply
with the host's values in the same CSV.

    pip install pyserial
    python stream_compare.py --port COM5 --csv stream_4000_20f.csv

For the 18-feature model the CSV has no host columns for the MLP; the host values are then computed
here from the flashed weight files (gradxinput_weights.h and scaler.h, in the folder given by --headers,
default ".."). --headers also works for the 20-feature model (model_20f.h, scaler_20f.h) as a second check.

Writes logs/stream_<model>_<date-time>.csv (one line per row) and ..._summary.txt.
Close the Arduino Serial Monitor first: only one program can hold the port.
"""
import argparse, csv, os, re, statistics, sys, time

try:
    import serial
except ImportError:
    sys.exit("pyserial is missing: pip install pyserial")


def read_line(ser, prefixes, timeout):
    """Return the next line that starts with one of the prefixes; other lines (boot text) are skipped."""
    end = time.time() + timeout
    while time.time() < end:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("ascii", "replace").strip()
        if line.startswith(prefixes):
            return line
    return None


def c_arrays(path):
    txt = open(path).read()
    defs = {k: int(v) for k, v in re.findall(r"#define\s+(\w+)\s+(\d+)\b", txt)}
    arrs = {n: [float(x.strip().rstrip("fF")) for x in body.split(",") if x.strip()]
            for n, body in re.findall(r"const\s+float\s+(\w+)\s*\[[^\]]*\]\s*=\s*\{([^}]*)\}", txt)}
    return defs, arrs


def header_reference(folder, model, rows, feats):
    """Host verdict and top-1 feature for every row, from the same .h files the firmware was built with."""
    import numpy as np
    wf, sf = ("model_20f.h", "scaler_20f.h") if model == "20f" else ("gradxinput_weights.h", "scaler.h")
    d, a = c_arrays(os.path.join(folder, wf))
    _, s = c_arrays(os.path.join(folder, sf))
    f32 = lambda k, src: np.array(src[k], dtype=np.float32)
    n_in, n1, n2 = d["N_IN"], d["N_H1"], d["N_H2"]
    W1 = f32("W1", a).reshape(n_in, n1).astype(np.float64); b1 = f32("BIAS1", a).astype(np.float64)
    W2 = f32("W2", a).reshape(n1, n2).astype(np.float64); b2 = f32("B2", a).astype(np.float64)
    w3 = f32("W3", a).astype(np.float64); b3 = float(f32("B3", a)[0])
    raw = np.array([[float(r[c]) for c in feats] for r in rows], dtype=np.float32)
    z = ((raw - f32("SCALER_MEAN", s)) / f32("SCALER_STD", s)).astype(np.float64)   # float32, as on the board
    h1 = np.maximum(z @ W1 + b1, 0); h2 = np.maximum(h1 @ W2 + b2, 0); logit = h2 @ w3 + b3
    g1 = (h1 > 0) * (((h2 > 0) * w3) @ W2.T); gx = g1 @ W1.T
    return 1 / (1 + np.exp(-logit)), np.abs(gx).argmax(1)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. COM5 on Windows, /dev/ttyACM0 on Linux")
    ap.add_argument("--csv", default="stream_4000_20f.csv")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--rows", type=int, default=0, help="stop after this many rows (0 = all)")
    ap.add_argument("--headers", default=None, help="folder with the flashed .h files (default .. when the CSV has no host_p)")
    args = ap.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    feats = [c for c in rows[0] if c.startswith("f_")]
    if args.rows:
        rows = rows[: args.rows]
    print(f"{args.csv}: {len(rows)} rows, {len(feats)} features")

    ser = serial.Serial(args.port, args.baud, timeout=0.5)
    time.sleep(2.5)                        # opening the port can reset the board
    ser.reset_input_buffer()
    info = None
    for _ in range(10):
        ser.write(b"INFO\n")
        info = read_line(ser, ("INFO,",), 1.0)
        if info:
            break
    if not info:
        sys.exit("no INFO reply: is MODE 2 flashed, and is the Serial Monitor closed?")
    _, model, n_in, have_tree = info.split(",")
    print(f"board: model {model}, {n_in} features, tree {have_tree}")
    if int(n_in) != len(feats):
        sys.exit(f"the board expects {n_in} features but the CSV has {len(feats)}")
    ref = "csv"
    if args.headers or "host_p" not in rows[0]:
        hp, ht = header_reference(args.headers or "..", model, rows, feats)
        for r, p_, t_ in zip(rows, hp, ht):
            r["host_p"], r["host_top"] = repr(float(p_)), str(int(t_))
        ref = f"computed from the .h files in {os.path.abspath(args.headers or '..')}"
    print(f"host reference: {ref}")
    ser.write(b"RESET\n")
    read_line(ser, ("RESET,",), 2.0)

    os.makedirs("logs", exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join("logs", f"stream_{model}_{stamp}.csv")
    out = []
    t_start = time.time()
    for i, r in enumerate(rows):
        msg = ",".join(r[c] for c in feats) + "," + r["label"] + "\n"
        reply = None
        for _attempt in range(3):
            ser.write(msg.encode("ascii"))
            reply = read_line(ser, ("R,", "ERR,"), 3.0)
            if reply and reply.startswith("R,"):
                break
        if not reply or not reply.startswith("R,"):
            sys.exit(f"row {i}: no reply ({reply}); stopped")
        _, seq, p, z, top, tree_p, t_us, t_tree_us = reply.split(",")
        out.append(dict(row=i, label=int(r["label"]), device=r.get("device", ""), traffic=r.get("traffic", ""),
                        host_p=float(r["host_p"]), board_p=float(p), board_z=float(z),
                        host_top=int(r["host_top"]), board_top=int(top),
                        host_tree_p=float(r.get("host_tree_p", -1)), board_tree_p=float(tree_p),
                        t_us=float(t_us), t_tree_us=float(t_tree_us)))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)} rows, {time.time() - t_start:.0f} s")
    ser.write(b"REPORT\n")
    report = read_line(ser, ("REPORT,",), 2.0)
    ser.close()

    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    n = len(out)
    agree_v = sum((o["board_p"] >= 0.5) == (o["host_p"] >= 0.5) for o in out)
    agree_t = sum(o["board_top"] == o["host_top"] for o in out)
    dp = max(abs(o["board_p"] - o["host_p"]) for o in out)
    tp = sum(o["label"] == 1 and o["board_p"] >= 0.5 for o in out)
    fn = sum(o["label"] == 1 and o["board_p"] < 0.5 for o in out)
    fp = sum(o["label"] == 0 and o["board_p"] >= 0.5 for o in out)
    tn = sum(o["label"] == 0 and o["board_p"] < 0.5 for o in out)
    t = [o["t_us"] for o in out]
    lines = [
        f"GLIMPSE stream check | model {model} | {n} rows | {args.csv} | {time.strftime('%Y-%m-%d %H:%M')}",
        f"host reference           : {ref}",
        f"verdicts agree with host : {agree_v}/{n}",
        f"top-1 feature agrees     : {agree_t}/{n}",
        f"max |p_board - p_host|   : {dp:.2e}",
        f"board vs labels          : TP {tp}  FP {fp}  FN {fn}  TN {tn}",
        f"recall                   : {tp / max(tp + fn, 1):.4f}",
        f"benign false-alarm rate  : {fp / max(fp + tn, 1):.4f}  ({fp} of {fp + tn})",
        f"explained pass on board  : mean {statistics.mean(t):.2f} us, median {statistics.median(t):.2f}, p99 {pct(t, 0.99):.2f}, max {max(t):.2f}",
    ]
    if have_tree.strip() == "1":
        agree_r = sum((o["board_tree_p"] >= 0.5) == (o["host_tree_p"] >= 0.5) for o in out)
        dtp = max(abs(o["board_tree_p"] - o["host_tree_p"]) for o in out)
        rtp = sum(o["label"] == 1 and o["board_tree_p"] >= 0.5 for o in out)
        rfp = sum(o["label"] == 0 and o["board_tree_p"] >= 0.5 for o in out)
        tt = [o["t_tree_us"] for o in out]
        lines += [f"tree verdicts agree      : {agree_r}/{n}, max |dp| {dtp:.2e}",
                  f"tree vs labels           : recall {rtp / max(tp + fn, 1):.4f}, false-alarm rate {rfp / max(fp + tn, 1):.4f}",
                  f"tree on board            : mean {statistics.mean(tt):.2f} us, max {max(tt):.2f}"]
    lines.append(f"board counters           : {report}")
    lines.append(f"row log                  : {log_path}")
    text = "\n".join(lines)
    print("\n" + text)
    with open(log_path.replace(".csv", "_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
