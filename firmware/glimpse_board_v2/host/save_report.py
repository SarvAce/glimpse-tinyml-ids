"""Save the board's report to a file and say PASS or CHECK.

    python save_report.py --port COM5 --out ..\\logs\\run1_bench_18f.txt

Use it for the bench runs (MODE 1) and to read back energy results (MODE 3, board on USB).
At the start of a bench run the board resets itself 30 times; this script waits for that.
Close the Arduino Serial Monitor first: only one program can use the port.
"""
import argparse, re, statistics, sys, time

try:
    import serial
except ImportError:
    sys.exit("pyserial is missing: pip install pyserial")

EXPECT = {"18f": (76.9, 89.6), "20f": (80.0, 93.0)}   # warm forward / backward in us (18f: paper Table 4)


def open_port(port, baud):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, baud, 0.5
    s.dtr, s.rts = False, False            # opening the port should not reset the board
    s.open()
    return s


def value(lines, name):
    """First number after a table row label (labels are padded to 34 characters)."""
    for l in lines:
        if l.startswith(name):
            try:
                return float(l[34:].split()[0])
            except (ValueError, IndexError):
                return None
    return None


def check(lines):
    head = lines[0]
    if "GLIMPSE BENCH" in head:
        tag = re.search(r"model (\w+)", head).group(1)
        ok = True
        v = [l for l in lines if l.startswith("verdicts ")]
        if not v or not v[0].rstrip().endswith("PASS"):
            print("CHECK: the five test vectors do not match the host. Check the headers and the build before going on.")
            ok = False
        f, b = value(lines, "forward (verdict only)"), value(lines, "backward (after forward)")
        warm, cold = value(lines, "forward + backward + top-1"), value(lines, "forward + backward, cold")
        if f and b and tag in EXPECT:
            ef, eb = EXPECT[tag]
            if abs(f - ef) / ef > 0.10 or abs(b - eb) / eb > 0.10:
                print(f"CHECK: forward {f:.1f} us and backward {b:.1f} us; expected about {ef} and {eb}.")
                print("       The Arduino Tools settings probably differ from the earlier build (CPU 240 MHz?).")
                ok = False
        if not cold:
            print("CHECK: the cold-start numbers are missing (the 30 resets did not finish).")
            ok = False
        if ok:
            print(f"PASS. forward {f:.1f} us, backward {b:.1f} us, explained pass {warm:.1f} us warm, {cold:.1f} us cold.")
    elif "GLIMPSE ENERGY" in head:
        cur = {}
        for l in lines:
            p = l.split(",")
            if l.startswith("ENERGY,") and p[1] != "model":
                cur.setdefault(p[3], []).append(float(p[5]))
        ratio = [l for l in lines if l.startswith("active energy")]
        r = float(ratio[0].split(":")[1].strip().rstrip("x")) if ratio else 0.0
        i_idle, i_det, i_xai = (statistics.mean(cur.get(k, [0])) for k in ("idle", "det", "xai"))
        ok = True
        if i_det < 5:
            print("CHECK: almost no current was measured. The INA219 was not between the battery and the board.")
            ok = False
        elif abs(i_xai - i_det) / i_det > 0.03:
            print(f"CHECK: current with explanation {i_xai:.1f} mA vs without {i_det:.1f} mA; expected nearly equal.")
            ok = False
        if not 1.8 <= r <= 2.6:
            print(f"CHECK: energy ratio {r:.2f}x; expected about 2.1 to 2.2.")
            ok = False
        if ok:
            print(f"PASS. idle {i_idle:.1f} mA, verdict {i_det:.1f} mA, verdict+explanation {i_xai:.1f} mA, energy ratio {r:.2f}x.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. COM5")
    ap.add_argument("--out", required=True, help="file to write, e.g. ..\\logs\\run1_bench_18f.txt")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--wait", type=int, default=150, help="seconds to wait for the report")
    a = ap.parse_args()

    print(f"waiting for the board on {a.port} (up to {a.wait} s) ...")
    ser, lines, inside, done = None, [], False, False
    end, last_rx = time.time() + a.wait, time.time()
    while time.time() < end and not done:
        try:
            if ser is None:
                ser = open_port(a.port, a.baud)
            raw = ser.readline()
        except (serial.SerialException, OSError):
            try:
                if ser:
                    ser.close()
            except Exception:
                pass
            ser = None
            time.sleep(1.0)                 # the port can vanish for a moment while the board resets
            continue
        if raw:
            last_rx = time.time()
            t = raw.decode("ascii", "replace").rstrip("\r\n")
            if "no stored energy results" in t:
                sys.exit("The board has no saved energy results yet. Do the battery part of the run first.")
            if t.startswith("=== GLIMPSE"):
                inside, lines = True, []
            if inside:
                lines.append(t)
                done = t.startswith("=== END")
        elif not inside and time.time() - last_rx > 4:
            try:
                ser.write(b"\n")            # asks the board to print its report again
            except (serial.SerialException, OSError):
                ser = None
            last_rx = time.time()
    if ser:
        ser.close()
    if not done:
        sys.exit("No complete report arrived. Close the Serial Monitor, check the COM port, "
                 "press the RST button on the board and run this command again.")
    with open(a.out, "w") as f:
        f.write(f"# saved {time.strftime('%Y-%m-%d %H:%M:%S')} from {a.port}\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved to {a.out}\n")
    check(lines)


if __name__ == "__main__":
    main()
