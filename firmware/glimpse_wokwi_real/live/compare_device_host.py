#!/usr/bin/env python3
"""compare_device_host.py - K3: does the board agree with the host, row for row?

Reads logs/stream_log.txt (from log_stream.py), live/demo_heldout_hostp.csv and
live/demo_heldout.csv (both from K2), and the firmware's own headers. Pairs everything by
row index and checks four things:

  1. VERDICT   - ATTACK/BENIGN against the host's, row for row;
  2. PROBABILITY - max |delta p|. The board prints p to 3 decimals, so the gate is 0.001;
  3. EXPLANATION - the device's `top=` feature against the host's argmax |d z / d x|,
     computed here from the same header weights the board carries. This is the on-device
     check of the explanation path, which nothing else in the project performs. A
     near-tie between the top two features can flip in float32, so every mismatch is
     reported with the host's top-2 gap beside it;
  4. ECHO      - the `label=` the firmware echoes against the label in the host CSV, which
     catches a row being parsed off-by-one or truncated in transit.

Rows that disagree or went unanswered are written to logs/retry_rows.csv so they can be
re-streamed. The float path is deterministic: a real disagreement reproduces, a transport
glitch does not.

Run from the glimpse_wokwi_real directory, after log_stream.py:
    python live\\compare_device_host.py

Gates: verdict agreement 100 %, max |delta p| <= 0.001, no NO_REPLY, no unparsed replies,
no explanation mismatch that is not a float32-scale near-tie, no echoed-label mismatch.
"""
import argparse
import csv
import os
import re
import sys

try:
    import numpy as np
except ImportError:                      # only the recompute path below needs it
    np = None

REPLY = re.compile(
    r"^(?P<verdict>ATTACK|BENIGN)\s+p=(?P<p>[-\d.]+)\s+top=(?P<top>\S+)"
    r"(?:\s*\|\s*label=(?P<label>\d+)\s+(?P<hit>OK|MISS))?"
    r"\s*\|\s*A=(?P<a>\d+)\s+B=(?P<b>\d+)\s*$")

FEATURES = [
    "H_L0.01_weight", "HH_L0.1_weight", "HH_L0.01_magnitude", "HpHp_L0.1_weight",
    "HH_L0.01_std", "HpHp_L0.1_std", "HH_L0.01_pcc", "HH_L0.01_covariance",
    "HH_L0.1_radius", "HH_L0.1_covariance", "HpHp_L0.01_pcc", "HpHp_L0.01_covariance",
    "HH_L1_pcc", "H_L1_variance", "HpHp_L3_radius", "HH_jit_L0.01_variance",
    "HH_L3_covariance", "HH_jit_L3_variance",
]

# A relative top-2 gap at or below this is a near-tie that float32 can reorder.
NEAR_TIE = 1e-4


def c_array(path, name, n):
    t = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(re.escape(name) + r"\s*\[[^\]]*\]\s*=\s*\{(.*?)\}\s*;", t, re.S)
    if not m:
        sys.exit(f"{name} not found in {path}")
    v = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))]
    if len(v) != n:
        sys.exit(f"{name}: parsed {len(v)} values, expected {n}")
    return np.array(v, dtype=np.float64)


def host_saliency(raw, MEAN, STD, W1, B1, W2, B2, W3):
    """|d logit / d x| per row, by the firmware's analytic backward pass."""
    Z = (raw - MEAN) / STD
    a1 = Z @ W1 + B1
    h1 = np.maximum(a1, 0.0)
    a2 = h1 @ W2 + B2
    g2 = W3 * (a2 > 0)
    g1 = (g2 @ W2.T) * (a1 > 0)
    return np.abs(g1 @ W1.T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-log", default=os.path.join("logs", "stream_log.txt"))
    ap.add_argument("--host-csv", default=os.path.join("live", "demo_heldout_hostp.csv"))
    ap.add_argument("--top-csv", default=os.path.join("live", "host_top_features.csv"),
                    help="precomputed host top-1 feature and top-2 gap; used when present")
    ap.add_argument("--raw-csv", default=os.path.join("live", "demo_heldout.csv"),
                    help="raw features, used to recompute the explanation if --top-csv is absent")
    ap.add_argument("--report", default=os.path.join("logs", "report.txt"))
    ap.add_argument("--source", default="demo_heldout.csv")
    ap.add_argument("--out", default=os.path.join("logs", "device_vs_host.txt"))
    ap.add_argument("--retry-out", default=os.path.join("logs", "retry_rows.csv"),
                    help="the human-readable report of what disagreed")
    ap.add_argument("--retry-stream-out", default=os.path.join("logs", "retry_stream.csv"),
                    help="streamable: the raw 18 features + label for those rows, in the "
                         "same order as --retry-out")
    ap.add_argument("--retry-host-out", default=os.path.join("logs", "retry_hostp.csv"),
                    help="host reference for the retry rows, so the retry run can be "
                         "compared with this same script")
    ap.add_argument("--retry-top-out", default=os.path.join("logs", "retry_top.csv"),
                    help="host top-1 / top-2 gap for the retry rows")
    ap.add_argument("--weights-dir", default=".")
    a = ap.parse_args()

    for f in (a.stream_log, a.host_csv):
        if not os.path.exists(f):
            sys.exit(f"missing {f}")

    # ---- the board's side --------------------------------------------------------
    dev, unparsed, no_reply = [], [], []
    with open(a.stream_log, encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("#") or not ln.strip():
                continue
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            idx, src, csv_row, reply = int(parts[0]), parts[1], int(parts[2]), "\t".join(parts[3:])
            if reply.strip() == "NO_REPLY":
                no_reply.append((idx, src, csv_row))
                dev.append(dict(src=src, csv_row=csv_row, verdict=None, p=None,
                                top=None, label=None, raw=reply))
                continue
            m = REPLY.match(reply.strip())
            if not m:
                unparsed.append((idx, reply))
                dev.append(dict(src=src, csv_row=csv_row, verdict=None, p=None,
                                top=None, label=None, raw=reply))
                continue
            dev.append(dict(src=src, csv_row=csv_row, verdict=m["verdict"],
                            p=float(m["p"]), top=m["top"],
                            label=int(m["label"]) if m["label"] is not None else None,
                            raw=reply))

    # ---- the host's side ---------------------------------------------------------
    host = []
    with open(a.host_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            host.append({"row": int(r["row"]), "label": int(r["label"]),
                         "p": float(r["host_p"]), "verdict": r["host_verdict"],
                         "attack_type": r.get("attack_type", ""),
                         "device": r.get("device", "")})

    # ---- the host's explanation ---------------------------------------------------
    # Prefer the precomputed table: that way this check needs neither numpy nor the
    # headers at compare time. Fall back to recomputing if the table is missing.
    top_host, gap_host = None, None
    if os.path.exists(a.top_csv):
        top_host, gap_host = [], []
        with open(a.top_csv, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                top_host.append(r["top1"])
                gap_host.append(float(r["top2_gap_rel"]))
        print(f"using precomputed host top features from {a.top_csv} ({len(top_host)} rows)")
    elif os.path.exists(a.raw_csv):
        if np is None:
            sys.exit(f"numpy is needed to recompute the explanation from the headers, and "
                     f"{a.top_csv} is missing. Install numpy, or restore that file.")
        w = lambda n: os.path.join(a.weights_dir, n)
        MEAN = c_array(w("scaler.h"), "SCALER_MEAN", 18)
        STD = c_array(w("scaler.h"), "SCALER_STD", 18)
        W1 = c_array(w("gradxinput_weights.h"), "W1", 1152).reshape(18, 64)
        B1 = c_array(w("gradxinput_weights.h"), "BIAS1", 64)
        W2 = c_array(w("gradxinput_weights.h"), "W2", 2048).reshape(64, 32)
        B2 = c_array(w("gradxinput_weights.h"), "B2", 32)
        W3 = c_array(w("gradxinput_weights.h"), "W3", 32)
        rows = []
        with open(a.raw_csv, newline="", encoding="utf-8") as fh:
            for n, r in enumerate(csv.reader(fh)):
                if not r or not r[0].strip():
                    continue
                try:
                    float(r[0])
                except ValueError:
                    continue                      # header
                rows.append([float(x) for x in r[:18]])
        raw = np.array(rows, dtype=np.float64)
        S = host_saliency(raw, MEAN, STD, W1, B1, W2, B2, W3)
        order = np.argsort(-S, axis=1)
        top_host = [FEATURES[i] for i in order[:, 0]]
        s1 = S[np.arange(len(S)), order[:, 0]]
        s2 = S[np.arange(len(S)), order[:, 1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            gap_host = np.where(s1 > 0, (s1 - s2) / s1, 0.0)
        if len(top_host) != len(host):
            print(f"note: {a.raw_csv} has {len(top_host)} rows and {a.host_csv} has "
                  f"{len(host)}; the explanation check covers the overlap only")
    else:
        print(f"note: neither {a.top_csv} nor {a.raw_csv} found - "
              f"skipping the explanation check")

    # ---- pair them --------------------------------------------------------------
    sel = [d for d in dev if d["src"] == a.source]
    if not sel:
        sys.exit(f"no rows from {a.source} in {a.stream_log} "
                 f"(saw: {sorted({d['src'] for d in dev})})")
    offset = min(d["csv_row"] for d in sel)       # the CSV header makes this 1, not 0
    paired = []
    for d in sel:
        h = d["csv_row"] - offset
        if 0 <= h < len(host):
            paired.append((host[h], d, h))

    L = []
    w = L.append
    w("=== device against host, row for row ===")
    w(f"stream log      : {a.stream_log}")
    w(f"host reference  : {a.host_csv}")
    w(f"host top-1 from : "
      f"{a.top_csv if os.path.exists(a.top_csv) else a.raw_csv}"
      f"{'' if top_host is not None else '  (unavailable)'}")
    w(f"compared source : {a.source}")
    w(f"board rows      : {len(sel)}   host rows: {len(host)}   paired: {len(paired)}")
    if len(paired) != len(host):
        w(f"WARNING: {len(host) - len(paired)} host rows have no board reply paired to them")

    scored = [(h, d, i) for h, d, i in paired if d["verdict"] is not None]

    # ---- 1. verdicts -------------------------------------------------------------
    v_mis = [(h, d, i) for h, d, i in scored if d["verdict"] != h["verdict"]]
    # ---- 2. probability ----------------------------------------------------------
    dmax, dmax_row = 0.0, None
    for h, d, i in scored:
        x = abs(d["p"] - h["p"])
        if x > dmax:
            dmax, dmax_row = x, h["row"]
    # ---- 3. explanation ----------------------------------------------------------
    e_mis = []
    if top_host is not None:
        for h, d, i in scored:
            if i < len(top_host) and d["top"] != top_host[i]:
                e_mis.append((h, d, i))
    # ---- 4. echoed label ---------------------------------------------------------
    l_mis = [(h, d, i) for h, d, i in scored
             if d["label"] is not None and d["label"] != h["label"]]

    w("")
    w(f"scored rows        : {len(scored)}")
    w(f"verdict agree      : {len(scored)-len(v_mis)}/{len(scored)}"
      f"  ({100.0*(len(scored)-len(v_mis))/max(len(scored),1):.3f} %)")
    w(f"max |delta p|      : {dmax:.4f}  (row {dmax_row})   gate: <= 0.001")
    if top_host is not None:
        w(f"top-feature agree  : {len(scored)-len(e_mis)}/{len(scored)}"
          f"  ({100.0*(len(scored)-len(e_mis))/max(len(scored),1):.3f} %)")
        import collections as _c
        dist = _c.Counter(top_host)
        w(f"  how hard that was : the host's top-1 takes {len(dist)} distinct value"
          f"{'' if len(dist) == 1 else 's'} over these rows "
          + ", ".join(f"{k} {100.0*v/len(top_host):.1f}%" for k, v in dist.most_common(4)))
        if len(dist) <= 3:
            w("  With so few possible answers, agreement here is a weak test on its own -")
            w("  read it together with the top-2 gap column below, which says how much room")
            w("  float32 had to reorder them.")
        if gap_host is not None and len(gap_host):
            w(f"  smallest relative top-2 gap on any row: {float(min(gap_host)):.2e}"
              f"  (near-tie threshold {NEAR_TIE:g})")
    w(f"echoed label agree : {len(scored)-len(l_mis)}/{len(scored)}")
    w(f"NO_REPLY           : {len(no_reply)}")
    w(f"unparsed replies   : {len(unparsed)}")

    if v_mis:
        w("")
        w(f"--- {len(v_mis)} verdict mismatches ---")
        w(f"{'row':>6} {'type':<16} {'dev':>4} {'lab':>4} {'host p':>9} {'dev p':>7} "
          f"{'host':>7} {'device':>7}")
        for h, d, i in v_mis[:60]:
            w(f"{h['row']:>6} {h['attack_type']:<16} {h['device']:>4} {h['label']:>4} "
              f"{h['p']:>9.6f} {d['p']:>7.3f} {h['verdict']:>7} {d['verdict']:>7}")
        if len(v_mis) > 60:
            w(f"  ... and {len(v_mis)-60} more")
        near = sum(1 for h, d, i in v_mis if abs(h["p"] - 0.5) < 0.01)
        w(f"of those, {near} have a host p within 0.01 of the 0.5 boundary, which float32"
          f" rounding on the board can flip")

    if e_mis:
        w("")
        w(f"--- {len(e_mis)} top-feature mismatches ---")
        w("The relative top-2 gap is (s1 - s2) / s1 on the host. A gap at or below "
          f"{NEAR_TIE:g} is a near-tie that float32 can reorder; anything larger is a real"
          " disagreement in the explanation path.")
        w(f"{'row':>6} {'type':<16} {'host top':<22} {'device top':<22} {'top-2 gap':>10}")
        ties = 0
        for h, d, i in e_mis[:60]:
            g = float(gap_host[i])
            if g <= NEAR_TIE:
                ties += 1
            w(f"{h['row']:>6} {h['attack_type']:<16} {top_host[i]:<22} "
              f"{str(d['top']):<22} {g:>10.2e}{'  near-tie' if g <= NEAR_TIE else ''}")
        if len(e_mis) > 60:
            w(f"  ... and {len(e_mis)-60} more")
        real = sum(1 for h, d, i in e_mis if float(gap_host[i]) > NEAR_TIE)
        w(f"near-ties: {len(e_mis)-real} | real disagreements: {real}")

    if l_mis:
        w("")
        w(f"--- {len(l_mis)} echoed-label mismatches (a row was mis-parsed in transit) ---")
        for h, d, i in l_mis[:40]:
            w(f"  row {h['row']}: host label {h['label']}, board echoed {d['label']}")

    if no_reply:
        w("")
        w("--- NO_REPLY rows ---")
        for idx, src, cr in no_reply[:40]:
            w(f"  stream idx {idx}  {src}  csv row {cr}")
        if len(no_reply) > 40:
            w(f"  ... and {len(no_reply)-40} more")

    if unparsed:
        w("")
        w("--- replies that did not match the expected format ---")
        for idx, raw in unparsed[:20]:
            w(f"  idx {idx}: {raw[:120]}")

    # ---- confusion matrices ------------------------------------------------------
    def cm(which):
        TP = TN = FP = FN = 0
        for h, d, i in scored:
            pred = 1 if (d["verdict"] if which == "dev" else h["verdict"]) == "ATTACK" else 0
            lab = h["label"]
            if lab == 1 and pred == 1: TP += 1
            elif lab == 0 and pred == 0: TN += 1
            elif lab == 0 and pred == 1: FP += 1
            else: FN += 1
        return TP, TN, FP, FN

    def line(tag, tup):
        TP, TN, FP, FN = tup
        n = TP + TN + FP + FN
        acc = (TP + TN) / n if n else float("nan")
        rec = TP / (TP + FN) if TP + FN else float("nan")
        bfp = FP / (FP + TN) if FP + TN else float("nan")
        pre = TP / (TP + FP) if TP + FP else float("nan")
        f1 = 2 * pre * rec / (pre + rec) if pre + rec else float("nan")
        return (f"{tag:<8} N={n:<6} TP={TP:<6} TN={TN:<5} FP={FP:<4} FN={FN:<5} "
                f"acc={acc*100:6.2f}%  recall={rec*100:6.2f}%  "
                f"benignFPR={bfp*100:6.2f}%  F1={f1*100:6.2f}%")

    w("")
    w("--- confusion matrices on the same rows ---")
    w(line("device", cm("dev")))
    w(line("host", cm("host")))

    if os.path.exists(a.report):
        w("")
        w(f"--- the firmware's own REPORT ({a.report}) ---")
        for ln in open(a.report, encoding="utf-8").read().splitlines():
            if re.search(r"N=|accuracy=", ln):
                w(f"  {ln.strip()}")
        w("  (REPORT covers every labelled row streamed since RESET, so it includes")
        w(f"   demo_raw_labeled.csv as well as {a.source} - expect it to differ slightly)")

    # ---- retry file --------------------------------------------------------------
    retry = {}
    for h, d, i in v_mis + e_mis + l_mis:
        retry[h["row"]] = (h, d, i, [])
    for h, d, i in v_mis:
        retry[h["row"]][3].append("verdict")
    for h, d, i in e_mis:
        retry[h["row"]][3].append("top")
    for h, d, i in l_mis:
        retry[h["row"]][3].append("label")
    nr_rows = [(idx, src, cr) for idx, src, cr in no_reply if src == a.source]

    os.makedirs(os.path.dirname(a.retry_out) or ".", exist_ok=True)
    with open(a.retry_out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["host_row", "csv_row", "reason", "label", "host_p", "dev_p",
                     "host_verdict", "dev_verdict", "host_top", "dev_top", "top2_gap"])
        for row in sorted(retry):
            h, d, i, why = retry[row]
            wr.writerow([row, d["csv_row"], "+".join(sorted(set(why))), h["label"],
                         f"{h['p']:.9g}", "" if d["p"] is None else f"{d['p']:.3f}",
                         h["verdict"], d["verdict"] or "",
                         top_host[i] if top_host is not None and i < len(top_host) else "",
                         d["top"] or "",
                         f"{float(gap_host[i]):.3e}" if gap_host is not None and i < len(gap_host) else ""])
        for idx, src, cr in nr_rows:
            hi = cr - offset
            h = host[hi] if 0 <= hi < len(host) else None
            wr.writerow([h["row"] if h else "", cr, "no_reply",
                         h["label"] if h else "", f"{h['p']:.9g}" if h else "",
                         "", h["verdict"] if h else "", "", "", "", ""])
    n_retry = len(retry) + len(nr_rows)
    w("")
    w(f"wrote {a.retry_out}: {n_retry} rows to re-stream "
      f"({len(retry)} disagreements, {len(nr_rows)} unanswered)")

    # ---- the streamable companion files ------------------------------------------
    # retry_rows.csv is an 11-column report and log_stream.py rejects any row that is not
    # 18 or 19 fields, so it cannot be streamed. These three can: the raw features to send,
    # and the host reference + top-feature table to compare the retry run against, in the
    # same row order as retry_rows.csv.
    retry_csv_rows = [retry[r][1]["csv_row"] for r in sorted(retry)] + \
                     [cr for _idx, _src, cr in nr_rows]
    retry_host_idx = [cr - offset for cr in retry_csv_rows]
    n_written = 0
    if n_retry:
        raw_rows, raw_hdr = {}, None
        if os.path.exists(a.raw_csv):
            with open(a.raw_csv, newline="", encoding="utf-8") as fh:
                for n, r in enumerate(csv.reader(fh)):
                    if not r or not r[0].strip():
                        continue
                    try:
                        float(r[0])
                    except ValueError:
                        if raw_hdr is None:
                            raw_hdr = r
                        continue
                    raw_rows[n] = r                      # keyed by the csv_row index
        if not raw_rows:
            w(f"NOTE: {a.raw_csv} not readable, so {a.retry_stream_out} was not written. "
              f"Without it the retry rows cannot be re-streamed.")
        else:
            with open(a.retry_stream_out, "w", newline="", encoding="utf-8") as fs, \
                 open(a.retry_host_out, "w", newline="", encoding="utf-8") as fh2, \
                 open(a.retry_top_out, "w", newline="", encoding="utf-8") as ft:
                ws, wh, wt = csv.writer(fs), csv.writer(fh2), csv.writer(ft)
                ws.writerow(raw_hdr or (FEATURES + ["label"]))
                wh.writerow(["row", "label", "attack_type", "device", "host_p", "host_verdict"])
                wt.writerow(["row", "top1", "top2_gap_rel"])
                for cr, hi in zip(retry_csv_rows, retry_host_idx):
                    src = raw_rows.get(cr)
                    if src is None or not (0 <= hi < len(host)):
                        continue
                    h = host[hi]
                    ws.writerow(src)
                    wh.writerow([h["row"], h["label"], h["attack_type"], h["device"],
                                 f"{h['p']:.9g}", h["verdict"]])
                    wt.writerow([h["row"],
                                 top_host[hi] if top_host is not None and hi < len(top_host) else "",
                                 f"{float(gap_host[hi]):.6e}" if gap_host is not None and hi < len(gap_host) else ""])
                    n_written += 1
            w(f"wrote {a.retry_stream_out}: {n_written} rows, raw features + label, "
              f"streamable as-is")
            w(f"wrote {a.retry_host_out} and {a.retry_top_out}: the host reference for them")

    if n_retry:
        w("")
        w("To re-stream and re-check (from the glimpse_wokwi_real directory):")
        w(f"  python live\\log_stream.py --port COM5 --csv {a.retry_stream_out} "
          f"--out-dir logs\\retry")
        w(f"  python live\\compare_device_host.py --stream-log logs\\retry\\stream_log.txt "
          f"\\")
        w(f"      --host-csv {a.retry_host_out} --top-csv {a.retry_top_out} \\")
        w(f"      --raw-csv {a.retry_stream_out} "
          f"--source {os.path.basename(a.retry_stream_out)} \\")
        w(f"      --report logs\\retry\\report.txt --out logs\\retry\\device_vs_host.txt \\")
        w(f"      --retry-out logs\\retry\\retry_rows.csv "
          f"--retry-stream-out logs\\retry\\retry_stream.csv \\")
        w(f"      --retry-host-out logs\\retry\\retry_hostp.csv "
          f"--retry-top-out logs\\retry\\retry_top.csv")
        w("")
        w("The float path is deterministic, so this separates the two causes: a real")
        w("disagreement reproduces exactly, a transport glitch does not. If the retry run")
        w("comes back clean, the originals were transport and the first run's gates can be")
        w("read as passing with that explanation recorded. If the same rows disagree again,")
        w("it is the board.")

    # ---- gates -------------------------------------------------------------------
    real_e = sum(1 for h, d, i in e_mis if float(gap_host[i]) > NEAR_TIE) if e_mis else 0
    gates = [
        ("verdict agreement 100 %", not v_mis),
        ("max |delta p| <= 0.001", dmax <= 0.001),
        ("no NO_REPLY", not no_reply),
        ("no unparsed replies", not unparsed),
        ("top feature agrees (beyond near-ties)", real_e == 0),
        ("echoed labels agree", not l_mis),
    ]
    w("")
    w("=== gates ===")
    for name, ok in gates:
        w(f"{name:<40} : {'PASS' if ok else 'FAIL'}")
    w("")
    w("K3 is done when all six pass, or when every exception is explained in writing and")
    w("the explanation sits beside these logs.")

    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(txt + "\n")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
