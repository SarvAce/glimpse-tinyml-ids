#!/usr/bin/env python3
"""Stage 2 - LIVE capture -> AfterImage-style features -> stream to the ESP32 (the dynamic demo).

Uses the bundled afterimage.py, so this needs only scapy + pyserial (+ Npcap on Windows).
No Kitsune-py clone, no feature-signature guessing.

  python live_capture.py --list-ifaces
  python live_capture.py --port COM5 --iface "Wi-Fi" --rate 20       # live sniff (run as Administrator)
  python live_capture.py --port COM5 --pcap capture.pcap --rate 50   # replay a pcap in real packet order

HONESTY: live-wire verdicts are QUALITATIVE - live laptop/nmap traffic is out-of-distribution for
an N-BaIoT model. This segment proves the end-to-end capture -> extract -> infer -> display path
runs live; the quantitative accuracy number comes from Stage-1 eval on the real N-BaIoT test rows.
"""
import argparse, sys, time
try:
    import serial
except ImportError:
    sys.exit("pip install pyserial")
try:
    from scapy.all import sniff, PcapReader, IP, TCP, UDP, get_if_list
except ImportError:
    sys.exit("pip install scapy   (Windows also needs Npcap: https://npcap.com)")
try:
    from afterimage import AfterImage
except ImportError:
    sys.exit("afterimage.py must sit next to this script (it ships in the live/ folder).")

def pkt_fields(pkt):
    if IP not in pkt:
        return None
    ip = pkt[IP]
    if TCP in pkt:
        sp, dp = int(pkt[TCP].sport), int(pkt[TCP].dport)
    elif UDP in pkt:
        sp, dp = int(pkt[UDP].sport), int(pkt[UDP].dport)
    else:
        sp, dp = 0, 0
    ts = float(getattr(pkt, "time", time.time()))
    return ip.src, ip.dst, sp, dp, len(pkt), ts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="e.g. COM5")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--iface", help="interface to sniff (see --list-ifaces)")
    ap.add_argument("--pcap", help="replay a .pcap file instead of live sniffing")
    ap.add_argument("--rate", type=float, default=20.0, help="max vectors/second sent to the board")
    ap.add_argument("--list-ifaces", action="store_true")
    a = ap.parse_args()

    if a.list_ifaces:
        try:
            from scapy.all import get_windows_if_list
            for d in get_windows_if_list():
                print(f'  {d.get("name")!r:38} {d.get("description","")}')
        except Exception:
            for n in get_if_list():
                print("  ", n)
        return

    if not a.port:
        sys.exit("--port is required (e.g. --port COM5). Use --list-ifaces to find your interface.")
    ai = AfterImage()
    ser = serial.Serial(a.port, a.baud, timeout=1); time.sleep(2)
    iv = 1.0 / a.rate if a.rate > 0 else 0.0
    last = [0.0]; n = [0]

    def emit(pkt):
        pf = pkt_fields(pkt)
        if pf is None:
            return
        feats = ai.update(*pf)                      # always update stats (keeps them consistent)
        now = time.time()
        if iv and now - last[0] < iv:               # but rate-limit what we send to the board
            return
        last[0] = now; n[0] += 1
        ser.write((",".join(f"{x:.6f}" for x in feats) + "\n").encode())
        if ser.in_waiting:
            ser.read(ser.in_waiting)

    try:
        if a.pcap:
            print(f"Replaying {a.pcap} -> {a.port} (<= {a.rate}/s, real packet order). Ctrl-C to stop.")
            t0 = None; wall0 = time.time()
            for pkt in PcapReader(a.pcap):
                pf = pkt_fields(pkt)
                if pf is None:
                    continue
                if t0 is None:
                    t0 = pf[5]
                dtw = (wall0 + (pf[5] - t0)) - time.time()   # pace to the capture's own timing
                if dtw > 0:
                    time.sleep(min(dtw, 0.5))
                emit(pkt)
            print(f"done ({n[0]} vectors sent).")
        else:
            if not a.iface:
                sys.exit("--iface required for live sniff (run --list-ifaces first).")
            print(f"Sniffing {a.iface!r} -> {a.port} (<= {a.rate}/s). Run as Administrator. Ctrl-C to stop.")
            sniff(iface=a.iface, prn=emit, store=False)
    except KeyboardInterrupt:
        print(f"\nstopped ({n[0]} vectors sent).")
    finally:
        ser.close()

if __name__ == "__main__":
    main()
