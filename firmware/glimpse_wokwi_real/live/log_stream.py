#!/usr/bin/env python3
"""log_stream.py - K3: drive the board over serial and keep every byte it sends.

The point of this script is not the streaming, which the dashboard already does. It is the
logging. Every hardware number in the report was read off a serial console that was not
archived, so §8 of the report has to call them "measurements without a surviving artefact".
This script makes the artefact.

It does four things, in order:

  1. resets the board and captures the boot output, which is where setup() prints the
     footprint lines, arena_used_bytes() and the latency benchmark;
  2. sends RESET to zero the firmware's confusion-matrix counters;
  3. streams the CSVs you give it LOCK-STEP: one row, wait for that row's reply, then the
     next row. It never streams ahead, so a reply can always be attributed to a row;
  4. sends REPORT and captures the firmware's own confusion matrix.

Usage (Windows, from the glimpse_wokwi_real directory):

    python live\\log_stream.py --port COM5

    python live\\log_stream.py --port COM5 ^
        --csv live\\demo_raw_labeled.csv ^
        --csv live\\demo_heldout.csv

Close the Arduino Serial Monitor and the dashboard first. Only one program can hold the
port, and if the IDE has it this script will fail with "Access is denied".

Outputs, all under --out-dir (default logs/):
    boot_log.txt      the reset-to-prompt boot output, verbatim
    stream_log.txt    one line per row: index, source file, what was sent, what came back
    report.txt        the REPORT output
    session.json      machine-readable summary for compare_device_host.py
"""
import argparse
import csv
import json
import os
import sys
import time

try:
    import serial                      # pyserial
except ImportError:
    sys.exit("pyserial is missing. Install it with:  pip install pyserial")


def hard_reset(ser, verbose=True):
    """Best-effort reset over DTR/RTS. On some boards and some USB bridges this does
    nothing, which is why the caller checks whether a boot banner actually arrived.

    On the standard ESP32 auto-reset circuit RTS drives EN (reset) and DTR drives GPIO0
    (boot mode). Both must end DEASSERTED: leaving DTR asserted holds GPIO0 low, and the
    chip comes up in the ROM download stub instead of running the sketch."""
    try:
        ser.setDTR(False)          # GPIO0 released -> normal boot
        ser.setRTS(True)           # EN low -> held in reset
        time.sleep(0.12)
        ser.setRTS(False)          # EN released -> boot
        time.sleep(0.05)
        ser.setDTR(False)          # keep GPIO0 released
        if verbose:
            print("  toggled DTR/RTS (both left deasserted)")
        return True
    except Exception as e:                       # noqa: BLE001 - platform-dependent
        if verbose:
            print(f"  could not toggle DTR/RTS ({e})")
        return False


def capture(ser, seconds, sink=None):
    """Read everything that arrives for `seconds`, returning the decoded text."""
    out = []
    end = time.time() + seconds
    while time.time() < end:
        n = ser.in_waiting
        if n:
            chunk = ser.read(n).decode("utf-8", errors="replace")
            out.append(chunk)
            if sink:
                sink.write(chunk)
                sink.flush()
        else:
            time.sleep(0.02)
    return "".join(out)


def read_line(ser, timeout):
    """One line, or None on timeout. Does not consume anything past the newline."""
    end = time.time() + timeout
    buf = bytearray()
    while time.time() < end:
        c = ser.read(1)
        if not c:
            continue
        if c in b"\r\n":
            if buf:
                return buf.decode("utf-8", errors="replace")
            continue                              # swallow the pair
        buf += c
    return buf.decode("utf-8", errors="replace") if buf else None


def rows_of(path):
    """Yield CSV rows as already-formatted strings. Skips a header line if present and
    refuses a row that is not 18 or 19 fields."""
    with open(path, newline="", encoding="utf-8") as fh:
        for n, row in enumerate(csv.reader(fh)):
            if not row or not row[0].strip():
                continue
            try:
                float(row[0])
            except ValueError:
                if n == 0:
                    continue                      # header
                raise
            if len(row) not in (18, 19):
                raise SystemExit(f"{path} row {n}: {len(row)} fields, expected 18 or 19")
            yield n, ",".join(f.strip() for f in row)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="COM5 on Windows, /dev/ttyUSB0 on Linux")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--csv", action="append", default=None,
                    help="CSV to stream; repeatable, streamed in the order given")
    ap.add_argument("--out-dir", default="logs")
    ap.add_argument("--boot-seconds", type=float, default=8.0)
    ap.add_argument("--timeout", type=float, default=2.0, help="per-row reply timeout")
    ap.add_argument("--no-reset", action="store_true",
                    help="skip the DTR/RTS reset; press RST yourself when prompted")
    ap.add_argument("--limit", type=int, default=0, help="stop after N rows (for a dry run)")
    a = ap.parse_args()

    csvs = a.csv or [os.path.join("live", "demo_raw_labeled.csv"),
                     os.path.join("live", "demo_heldout.csv")]
    csvs = [c for c in csvs if os.path.exists(c)] or sys.exit(
        "none of the CSVs exist. Run K2 first, or pass --csv explicitly.")
    os.makedirs(a.out_dir, exist_ok=True)
    p = lambda *n: os.path.join(a.out_dir, *n)

    print(f"port       : {a.port} @ {a.baud}")
    print(f"streaming  : {', '.join(csvs)}")
    print(f"logs       : {a.out_dir}/")

    ser = serial.Serial(a.port, a.baud, timeout=0.05)
    time.sleep(0.3)

    # ---- 1. boot log -------------------------------------------------------------
    print(f"\n[1/4] capturing {a.boot_seconds:.0f}s of boot output")
    ser.reset_input_buffer()
    if a.no_reset:
        input("  press the RST button on the board, then Enter here: ")
    else:
        hard_reset(ser)
    with open(p("boot_log.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"# log_stream.py boot capture {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write(f"# port {a.port} @ {a.baud}\n\n")
        boot = capture(ser, a.boot_seconds, fh)
    print(f"  {len(boot.splitlines())} lines -> {p('boot_log.txt')}")
    for ln in boot.splitlines()[:14]:
        print(f"    | {ln}")

    low = boot.lower()
    if "arena_used_bytes" not in low:
        ser.close()
        print("\n" + "=" * 72)
        print("STOPPING: the boot output does not contain 'arena_used_bytes'.")
        print("setup() prints that line in every mode, so if it is missing the sketch")
        print("did not run and nothing after this point would be measuring the firmware.")
        if "waiting for download" in low or "download_mode" in low or "DOWNLOAD_BOOT" in boot:
            print("\nThe chip is in the ROM download stub ('waiting for download'). GPIO0 was")
            print("held low through the reset. Unplug and replug the board, or press RST")
            print("without holding BOOT, then re-run.")
        elif len(boot.strip()) < 40:
            print("\nAlmost nothing came back. The DTR/RTS reset did not take on this board.")
            print("Re-run with --no-reset and press RST when prompted.")
        else:
            print("\nSomething answered but it is not this sketch. Check that the board at")
            print(f"{a.port} is the ESP32-S3 with the current firmware uploaded, and that")
            print("the Arduino Serial Monitor and the dashboard are both closed.")
        print("=" * 72)
        sys.exit(1)
    print("  boot output contains arena_used_bytes -> the sketch is running")

    # ---- 2. RESET ----------------------------------------------------------------
    print("\n[2/4] RESET")
    ser.reset_input_buffer()
    ser.write(b"RESET\n")
    ser.flush()
    ack = capture(ser, 1.0)
    print(f"  board said: {ack.strip() or '(nothing)'}")

    # ---- 3. stream, lock-step ----------------------------------------------------
    print(f"\n[3/4] streaming lock-step, {a.timeout:.1f}s reply timeout")
    sent = replied = no_reply = streak = 0
    MAX_STREAK = 10
    aborted = False
    records = []
    t0 = time.time()
    with open(p("stream_log.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"# log_stream.py {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write(f"# port {a.port} @ {a.baud}; per-row timeout {a.timeout}s; lock-step\n")
        fh.write("# idx\tsource\tcsv_row\treply\n")
        for src in csvs:
            print(f"  {src}")
            for csv_row, payload in rows_of(src):
                if a.limit and sent >= a.limit:
                    print(f"  --limit {a.limit} reached")
                    break
                ser.reset_input_buffer()
                ser.write((payload + "\n").encode())
                ser.flush()
                reply = read_line(ser, a.timeout)
                if reply is None:
                    reply = "NO_REPLY"
                    no_reply += 1
                    streak += 1
                else:
                    replied += 1
                    streak = 0
                fh.write(f"{sent}\t{os.path.basename(src)}\t{csv_row}\t{reply}\n")
                records.append({"idx": sent, "source": os.path.basename(src),
                                "csv_row": csv_row, "reply": reply})
                sent += 1
                if streak >= MAX_STREAK:
                    fh.flush()
                    aborted = True
                    print(f"\n  ABORTING: {MAX_STREAK} consecutive rows with no reply, at row {sent}.")
                    print("  The board has stopped answering - reset, a crash, or the port taken")
                    print("  by another program. Partial logs are written; do not read the REPORT")
                    print("  below as covering the whole stream.")
                    break
                if sent % 250 == 0:
                    fh.flush()
                    el = time.time() - t0
                    print(f"    {sent} rows, {no_reply} NO_REPLY, "
                          f"{sent/el:.1f} rows/s, {el:.0f}s")
            if aborted or (a.limit and sent >= a.limit):
                break
    el = time.time() - t0
    print(f"  sent {sent} rows in {el:.0f}s ({sent/max(el,1e-9):.1f} rows/s)")
    print(f"  replies {replied} | NO_REPLY {no_reply}")

    # ---- 4. REPORT ---------------------------------------------------------------
    print("\n[4/4] REPORT")
    ser.reset_input_buffer()
    ser.write(b"REPORT\n")
    ser.flush()
    rep = capture(ser, 2.5)
    with open(p("report.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"# log_stream.py REPORT {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        fh.write(rep)
    for ln in rep.splitlines():
        print(f"    | {ln}")
    ser.close()

    json.dump({
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "port": a.port, "baud": a.baud, "csvs": csvs,
        "rows_sent": sent, "replies": replied, "no_reply": no_reply,
        "aborted_on_no_reply_streak": aborted,
        "seconds": round(el, 1), "boot_lines": len(boot.splitlines()),
        "report_raw": rep, "records": records,
    }, open(p("session.json"), "w", encoding="utf-8"), indent=1)

    print(f"\nwrote {p('boot_log.txt')}, {p('stream_log.txt')}, "
          f"{p('report.txt')}, {p('session.json')}")
    if no_reply:
        print(f"\n{no_reply} rows got no reply. Every one has to be explained before the")
        print("numbers are usable - see the run sheet.")
    print("\nNext: python live\\compare_device_host.py")


if __name__ == "__main__":
    main()
