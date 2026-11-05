# GLIMPSE — live laptop dashboard (`live_dashboard.py`)

A projector-ready view of the ESP32-S3 flagging malicious packets in real time. One tool, **two
sources**, same screen:

- **Tier A — labeled replay:** real N-BaIoT rows streamed as "packets", scored against ground
  truth on-device (true accuracy / recall / benign-FPR).
- **Tier B — live wire:** real packets sniffed off an interface (or replayed from a `.pcap`),
  turned into the 18 features by `afterimage.py`, and classified live.

**The board does the detection and explanation; this script is only the network-tap + screen.**
That split is honest: in Kitsune (where N-BaIoT's features come from) feature extraction runs on
the gateway and the detector sits downstream — so extracting features off-board and keeping
inference + XAI on the ESP32 is the real architecture, not a shortcut.

## Quick start — double-click launchers (for the professor)
Two clean entry points (both open the browser and use rate 3–5/s so the board is watchable):
- **`demo_replay.bat`** — Tier A, labeled N-BaIoT replay: correct benign→attack with a live accuracy scorecard. *Lead with this.*
- **`demo_live.bat`** — Tier B, live wire capture (run as Administrator; defaults to the Ethernet interface).
- **`demo_synth.bat`** — Tier B fallback: self-contained synthetic benign→scan, no network/admin.

Each takes an optional COM port: `demo_replay.bat COM7` (default COM5); `demo_live.bat COM5 Ethernet`.

## One-time prep
1. Flash the firmware with `STREAM_MODE 1`, `ENERGY_MODE 0`, `OPTIMIZED 1` (see `../README.md`).
2. `pip install pyserial` (Tier A). For Tier B also `pip install scapy` (Windows also needs **Npcap**: https://npcap.com — install with "WinPcap API-compatible mode").
3. Tier A stream: `demo_heldout.csv` is already in this `live/` folder. It is 4,000 rows drawn
   from NB 11's own test split, stratified over device x attack_type (9 devices, 11 classes,
   402 benign / 3,598 attack), exported by `26-deployed-model-check.ipynb`. Every row is
   provably outside the training sample, which the older `demo_stream.csv` was not.
   `demo_heldout_hostp.csv` beside it carries the host's verdict for each row.

---

## Tier A — labeled replay

Rehearse the UI with no board (synthetic verdicts):
```
python live_dashboard.py --csv demo_heldout.csv --fake-serial --narrative --loop
```
The real thing:
```
python live_dashboard.py --port COM5 --csv demo_heldout.csv --rate 8 --narrative
```
Open http://127.0.0.1:8000 full-screen. Calm green BENIGN run → attack block flips it red, with
accuracy / recall / benign-FPR filling in and each flag naming the feature that gave it away.

---

## Tier B — live wire (the dynamic demo)

> **Only ever scan/flood a network you own.** Use an isolated test LAN — a spare router or a phone
> hotspot with one or two devices on it — never campus/home Wi-Fi or anything you don't control.
> This is the point your cybersecurity supervisor will check first.

**1. Find your interface:**
```
python live_dashboard.py --list-ifaces
```

**2a. Live sniff (the "watch it react" version).** Run the terminal **as Administrator** (Windows)
or with `sudo` (Linux/Mac):
```
python live_dashboard.py --port COM5 --capture --iface "Wi-Fi" --rate 20
```
Open http://127.0.0.1:8000. Generate traffic on the test LAN:
- benign phase: browse / ping between devices → mostly BENIGN.
- attack phase from a second machine against a target on that LAN:
  - `nmap -sS <target-ip>`              (SYN scan — bursty, many ports)
  - `hping3 -S --flood -p 80 <target>`  (SYN flood; Linux)
  The dashboard should light up with red ATTACK flags as the scan/flood hits.

**2b. Pcap replay (the reproducible version — recommended for demo day).** Capture once with
Wireshark (start capture → browse a little → run the nmap scan above → stop → Save As `scan.pcap`),
then replay it in real packet order:
```
python live_dashboard.py --port COM5 --pcap scan.pcap --rate 50
```
No admin, no driver surprises, identical every time — safer in front of a room.

**Honesty (say it to the reviewer):** live-wire verdicts are **qualitative** — laptop/nmap traffic
is off-distribution for an N-BaIoT model, so Tier B proves the end-to-end *capture → extract →
infer → flag* path runs live, while the quantitative accuracy comes from the Tier A N-BaIoT replay.
The dashboard shows a "LIVE WIRE — qualitative" badge and dims the accuracy panel in this mode, so
you're never implying a number you can't defend.

---

## If live capture shows no packets (common on Windows Wi-Fi)

Windows + Npcap frequently captures **nothing** on a Wi-Fi adapter in promiscuous mode — a driver
limitation, not a bug here. Confirm with a 8-second test (terminal **as Administrator**), browsing
a little while it runs:
```
python -c "from scapy.all import sniff; print(len(sniff(iface='WiFi', timeout=8)))"
```
If it prints `0`, Wi-Fi capture won't work on this machine. Use one of these instead:
- **`--synth`** — a self-contained benign→scan stream, no network/admin/Npcap at all (guaranteed to run):
  ```
  python live_dashboard.py --port COM5 --synth --rate 10
  ```
- **Ethernet** — wired capture is reliable on Windows: `--iface "Ethernet"`.
- **pcap replay** — capture once in Wireshark (own-host traffic captures fine), then `--pcap scan.pcap`.

Always pass the exact **NAME** from `--list-ifaces` (e.g. `"WiFi"`, not `"Wi-Fi"` — the hyphen can
match a dead Wi-Fi-Direct virtual adapter) or the full `\Device\NPF_{...}` string.

> Note: live/synth verdicts are qualitative (off-distribution). The demo that shows *correct*
> benign→attack flagging is Tier A (`--csv demo_heldout.csv --narrative`), on real N-BaIoT rows
> from NB 11's test split. Host-side figures on that stream: accuracy 0.9925, recall 0.9969,
> benign-FPR 4.7 % (19 false positives on 402 benign rows — small denominator, read it against
> the 3.20 % measured on the full 81,000-row split).

## Flags
- `--synth` — self-contained synthetic benign→scan stream (no network/admin/Npcap).
- `--narrative` — Tier A only: play all benign first, then the attack burst.
- `--rate N` — rows/packets per second (8–12 reads well on a projector; 50 for pcap replay).
- `--loop` — Tier A: repeat forever (kiosk).
- `--fake-serial` — no board; synthetic verdicts for rehearsal only.
- `--iface` / `--pcap` / `--capture` — Tier B sources. `--list-ifaces` to find the interface.
- `--http-port` / `--host` — change where the page is served.
