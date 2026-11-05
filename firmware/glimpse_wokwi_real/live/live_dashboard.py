#!/usr/bin/env python3
"""
GLIMPSE live demo dashboard  (host side, pairs with glimpse_wokwi_real STREAM_MODE)

Streams RAW 18-feature vectors to the ESP32-S3 over USB serial, reads back the board's
verdict + Gradient-saliency top-feature, and serves a live web dashboard on the laptop.
The board does the real work (standardize -> FP32 forward pass -> saliency); this is the
"network tap + screen".

SOURCES (same dashboard):
  Tier A labeled replay : --csv demo_stream.csv --narrative     real N-BaIoT rows, scored vs truth
  Tier B live wire      : --capture --iface "Ethernet"          sniff live packets -> AfterImage
                          --pcap scan.pcap                        replay a capture
  Tier B self-contained : --synth                                 generated benign->scan, no network

USAGE
  python live_dashboard.py --csv demo_stream.csv --fake-serial --narrative     # rehearse, no board
  python live_dashboard.py --port COM5 --csv demo_stream.csv --narrative        # Tier A (labeled)
  python live_dashboard.py --port COM5 --capture --iface "Ethernet"             # Tier B (live, admin)
  python live_dashboard.py --port COM5 --synth                                  # Tier B (no network)
  python live_dashboard.py --list-ifaces
Then open http://127.0.0.1:8000 (full-screen for the projector).  Deps: pyserial; scapy for --capture/--pcap.
"""
import argparse, csv, json, queue, sys, threading, time, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FEATURES = ["H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
 "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance","HH_L0.1_radius",
 "HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance","HH_L1_pcc","H_L1_variance",
 "HpHp_L3_radius","HH_jit_L0.01_variance","HH_L3_covariance","HH_jit_L3_variance"]
N_IN = len(FEATURES)
VERDICT_RE = re.compile(r"^(ATTACK|BENIGN)\s+p=([0-9.]+)\s+top=(\S+)")

_subs=[]; _subs_lock=threading.Lock(); _history=[]
STATE={"sent":0,"atk":0,"ben":0,"tp":0,"tn":0,"fp":0,"fn":0,"labeled":0,"done":False,
       "phase":"idle","mode":"replay","t0":None,"feat":{},"fake":False}

def broadcast(ev):
    _history.append(ev); del _history[:-400]
    with _subs_lock:
        for q in _subs:
            try: q.put_nowait(ev)
            except queue.Full: pass

def _derived_stats():
    tp,tn,fp,fn=STATE["tp"],STATE["tn"],STATE["fp"],STATE["fn"]; n=tp+tn+fp+fn
    el=(time.time()-STATE["t0"]) if STATE["t0"] else 0.0
    top=sorted(STATE["feat"].items(), key=lambda kv:-kv[1])[:5]
    return {"tp":tp,"tn":tn,"fp":fp,"fn":fn,"labeled":n,
            "acc":100*(tp+tn)/n if n else None,
            "recall":100*tp/(tp+fn) if (tp+fn) else None,
            "benign_fpr":100*fp/(fp+tn) if (fp+tn) else None,
            "atk":STATE["atk"],"ben":STATE["ben"],"sent":STATE["sent"],
            "phase":STATE["phase"],"mode":STATE["mode"],"fake":STATE["fake"],
            "elapsed":round(el,1),"rate":round(STATE["sent"]/el,1) if el>0.5 else None,
            "top_feats":top}

# ---- serial backends ----
class RealSerial:
    def __init__(self,port,baud):
        import serial
        self.s=serial.Serial(port,baud,timeout=2.0); time.sleep(2.0)
        try: self.s.reset_input_buffer()
        except Exception: pass
    def send(self,line): self.s.write((line+"\n").encode()); self.s.flush()
    def read_verdict(self,deadline=1.0):
        t0=time.time()
        while time.time()-t0<deadline:
            raw=self.s.readline().decode(errors="replace").strip()
            if VERDICT_RE.match(raw): return raw
        return None
    def close(self):
        try: self.s.close()
        except Exception: pass

class FakeSerial:
    def __init__(self): import random; self._r=random; self._a=0; self._b=0; self._last=None
    def send(self,line): p=line.split(","); self._last=int(p[N_IN]) if len(p)>N_IN else None
    def read_verdict(self,deadline=0):
        lab=self._last; base=lab if lab in (0,1) else (1 if self._r.random()<0.5 else 0)
        pred=base if self._r.random()<0.95 else 1-base
        p=self._r.uniform(0.55,0.999) if pred else self._r.uniform(0.001,0.45)
        if pred: self._a+=1
        else: self._b+=1
        tail=f" | label={lab} {'OK' if pred==lab else 'MISS'}" if lab in (0,1) else ""
        return f"{'ATTACK' if pred else 'BENIGN'} p={p:.3f} top={self._r.choice(FEATURES)}{tail} | A={self._a} B={self._b}"
    def close(self): pass

# ---- one vector -> board -> dashboard ----
def handle_vector(ser,vals,lab):
    ser.send(",".join(f"{v:.6f}" for v in vals)+("" if lab is None else f",{lab}"))
    raw=ser.read_verdict(); m=VERDICT_RE.match(raw) if raw else None
    STATE["sent"]+=1
    if STATE["t0"] is None: STATE["t0"]=time.time()
    if not m: broadcast({"type":"miss","idx":STATE["sent"]}); return
    verdict,p,top=m.group(1),float(m.group(2)),m.group(3); pred=1 if verdict=="ATTACK" else 0
    if pred: STATE["atk"]+=1
    else: STATE["ben"]+=1
    STATE["feat"][top]=STATE["feat"].get(top,0)+1
    correct=None
    if lab in (0,1):
        STATE["labeled"]+=1; correct=(pred==lab)
        if lab==1 and pred==1: STATE["tp"]+=1
        elif lab==0 and pred==0: STATE["tn"]+=1
        elif lab==0 and pred==1: STATE["fp"]+=1
        else: STATE["fn"]+=1
    if pred==1 and STATE["phase"]!="under attack": STATE["phase"]="under attack"
    broadcast({"type":"row","idx":STATE["sent"],"verdict":verdict,"p":p,"top":top,
               "label":lab,"correct":correct,"stats":_derived_stats()})

# ---- CSV source (Tier A) ----
def load_rows(path):
    with open(path,newline="") as f:
        head=f.readline(); f.seek(0); rows=[]
        if any(c.isalpha() for c in head):
            r=csv.DictReader(f); miss=[c for c in FEATURES if c not in (r.fieldnames or [])]
            if miss: sys.exit(f"CSV missing feature columns e.g. {miss[:3]}")
            has=("label" in r.fieldnames)
            for d in r:
                rows.append(([float(d[c]) for c in FEATURES],
                             int(float(d["label"])) if has and d.get("label","")!="" else None))
        else:
            for parts in csv.reader(f):
                if not parts: continue
                nums=[float(x) for x in parts]
                if len(nums)<N_IN: continue
                rows.append((nums[:N_IN], int(nums[N_IN]) if len(nums)>N_IN else None))
    return rows

def csv_worker(ser,path,rate,narrative,loop):
    rows=load_rows(path)
    if not rows: STATE["done"]=True; return
    if narrative and any(l is not None for _,l in rows):
        rows=sorted(rows,key=lambda rl:(rl[1] if rl[1] is not None else 0))
    STATE["mode"]="replay"; broadcast({"type":"meta","mode":"replay","src":path.split("/")[-1].split("\\")[-1]})
    try: ser.send("RESET")
    except Exception: pass
    time.sleep(0.2); period=1.0/rate if rate>0 else 0
    while True:
        for vals,lab in rows:
            handle_vector(ser,vals,lab)
            if period: time.sleep(period)
        if not loop: break
    STATE["done"]=True; broadcast({"type":"done","stats":_derived_stats()})

# ---- live capture (Tier B) ----
def _iface_objs():
    from scapy.all import conf
    try: return list(conf.ifaces.values())
    except Exception: return []
def list_ifaces():
    objs=_iface_objs()
    if not objs:
        from scapy.all import get_if_list
        for n in get_if_list(): print("  ",n)
        return
    print(f"  {'NAME':22} {'DESCRIPTION':40} DEVICE")
    for it in objs:
        print(f"  {str(getattr(it,'name',''))[:22]:22} {str(getattr(it,'description',''))[:40]:40} {getattr(it,'network_name','')}")
    print('\nPass any column to --iface (NAME e.g. "Ethernet", or the DEVICE \\Device\\NPF_{...}).')
def resolve_iface(user):
    objs=_iface_objs()
    if not objs: return user
    def real(it):
        d=(str(getattr(it,'description',''))+" "+str(getattr(it,'name',''))).lower()
        return not any(w in d for w in ("virtual","miniport","loopback","pseudo","direct"))
    for it in objs:
        if user==getattr(it,'network_name','') or user.lower()==str(getattr(it,'name','')).lower(): return it
    u=user.lower(); cand=[it for it in objs if u in " ".join(str(getattr(it,a,'')) for a in ('name','description','network_name')).lower()]
    rc=[it for it in cand if real(it)]
    return (rc or cand or [None])[0]

def capture_worker(ser,rate,iface,pcap):
    try: from scapy.all import sniff,PcapReader,IP,TCP,UDP
    except ImportError: broadcast({"type":"error","msg":"scapy not installed (pip install scapy; Windows needs Npcap)"}); return
    from afterimage import AfterImage
    ai=AfterImage(); STATE["mode"]="live"; STATE["phase"]="monitoring"
    broadcast({"type":"meta","mode":"live","src":(pcap or iface or "live")})
    iv=1.0/rate if rate>0 else 0.0; last=[0.0]
    def fields(pkt):
        if IP not in pkt: return None
        ip=pkt[IP]
        if TCP in pkt: sp,dp=int(pkt[TCP].sport),int(pkt[TCP].dport)
        elif UDP in pkt: sp,dp=int(pkt[UDP].sport),int(pkt[UDP].dport)
        else: sp,dp=0,0
        return ip.src,ip.dst,sp,dp,len(pkt),float(getattr(pkt,"time",time.time()))
    def emit(pkt):
        pf=fields(pkt)
        if pf is None: return
        feats=ai.update(*pf); now=time.time()
        if iv and now-last[0]<iv: return
        last[0]=now; handle_vector(ser,feats,None)
    try:
        if pcap:
            t0=None; wall0=time.time()
            for pkt in PcapReader(pcap):
                pf=fields(pkt)
                if pf is None: continue
                if t0 is None: t0=pf[5]
                dtw=(wall0+(pf[5]-t0))-time.time()
                if dtw>0: time.sleep(min(dtw,0.5))
                emit(pkt)
            STATE["done"]=True; broadcast({"type":"done","stats":_derived_stats()})
        else:
            tgt=resolve_iface(iface) if iface else None
            if iface and tgt is None:
                msg=f"interface '{iface}' not found — run --list-ifaces"; print("[capture]",msg); broadcast({"type":"error","msg":msg}); return
            print(f"[capture] sniffing {getattr(tgt,'name',tgt)!r} (Ctrl+C to stop)")
            sniff(iface=tgt if tgt is not None else iface,prn=emit,store=False)
    except Exception as e:
        broadcast({"type":"error","msg":str(e)[:160]})

# ---- synthetic source (self-contained: no network/admin/Npcap) ----
def synth_worker(ser,rate):
    import random
    from afterimage import AfterImage
    ai=AfterImage(); rnd=random.Random(0); STATE["mode"]="live"; STATE["phase"]="monitoring"
    broadcast({"type":"meta","mode":"live","src":"synthetic traffic (benign -> scan)"})
    pkts=[]; t=1000.0
    for _ in range(120):
        t+=rnd.uniform(0.05,0.25); pkts.append(("192.168.1.50","192.168.1.1",rnd.choice([443,80,53]),rnd.randint(1024,65000),rnd.randint(80,1200),t))
    for i in range(300):
        t+=0.001; pkts.append(("192.168.1.50","192.168.1.77",rnd.randint(1024,65000),1+i,60,t))
    period=1.0/rate if rate>0 else 0
    for src,dst,sp,dp,sz,tt in pkts:
        handle_vector(ser,ai.update(src,dst,sp,dp,sz,tt),None)
        if period: time.sleep(period)
    STATE["done"]=True; broadcast({"type":"done","stats":_derived_stats()})

# ---- web page ----
PAGE = r"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>GLIMPSE Live</title>
<style>
:root{--bg:#0b0f14;--card:#121a24;--line:#243445;--tx:#e6edf3;--mut:#8aa0b4;--ben:#2ea043;--atk:#f85149;--acc:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:16px/1.4 system-ui,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;gap:12px;padding:13px 20px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:18px;margin:0}.pill{font-size:12px;color:var(--mut);border:1px solid var(--line);border-radius:999px;padding:3px 10px}
#fakebadge{color:#000;background:#f5b301;border-color:#f5b301;font-weight:700;letter-spacing:.3px}
#mode{color:var(--tx)}#phase{margin-left:auto;font-weight:700}
.wrap{display:grid;grid-template-columns:400px 1fr;gap:16px;padding:16px;max-width:1240px;margin:0 auto}
@media(max-width:860px){.wrap{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:16px}
.lbl{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px}
.big{font-size:52px;font-weight:800;letter-spacing:1px;transition:color .15s}.big.ATTACK{color:var(--atk)}.big.BENIGN{color:var(--ben)}
.sub{color:var(--mut);font-size:13px;margin-top:2px}.topfeat{margin-top:10px;font-size:15px}.topfeat code{background:#0b1220;border:1px solid var(--line);border-radius:6px;padding:2px 7px;color:var(--acc)}
.bar{height:9px;background:#0b1220;border-radius:6px;overflow:hidden;margin-top:7px}.bar>i{display:block;height:100%;background:var(--atk);width:0;transition:width .2s}
.tiles{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:14px}.tile{background:#0b1220;border:1px solid var(--line);border-radius:10px;padding:10px}
.tile .n{font-size:22px;font-weight:800;font-variant-numeric:tabular-nums}.tile .l{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.4px}
.cm{display:grid;grid-template-columns:70px 1fr 1fr;gap:6px;align-items:center}
.cm .h{font-size:11px;color:var(--mut);text-align:center}.cm .rh{font-size:11px;color:var(--mut)}
.cell{border:1px solid var(--line);border-radius:8px;padding:10px 6px;text-align:center;font-variant-numeric:tabular-nums}
.cell .cn{font-size:22px;font-weight:800}.cell .cl{font-size:10px;color:var(--mut)}
.cell.good{background:rgba(46,160,67,.14);border-color:rgba(46,160,67,.4)}.cell.bad{background:rgba(248,81,73,.14);border-color:rgba(248,81,73,.4)}
.metrics{display:flex;gap:14px;margin-top:10px;flex-wrap:wrap}.metrics div{font-variant-numeric:tabular-nums}.metrics b{color:var(--acc)}
#scorecard.dim{opacity:.35}#livenote{display:none;color:var(--mut);font-size:12px;margin-top:8px}
.fr{display:flex;align-items:center;gap:8px;margin:5px 0;font-size:13px}.fr .fn{width:150px;color:var(--mut);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.fr .fb{flex:1;height:10px;background:#0b1220;border-radius:5px;overflow:hidden}.fr .fb>i{display:block;height:100%;background:var(--acc)}.fr .fc{width:30px;text-align:right;font-variant-numeric:tabular-nums}
.feed{height:46vh;overflow:auto;display:flex;flex-direction:column-reverse}
.row{display:grid;grid-template-columns:76px 56px 1fr 56px;gap:8px;align-items:center;padding:6px 10px;border-bottom:1px solid #18222e;font-variant-numeric:tabular-nums}
.tag{font-weight:700;font-size:12px;padding:2px 6px;border-radius:5px;text-align:center}.tag.ATTACK{background:#3d1416;color:var(--atk)}.tag.BENIGN{background:#10261a;color:var(--ben)}
.row .top{color:var(--mut);font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ok{color:var(--ben);font-size:12px;text-align:right}.miss{color:var(--atk);font-size:12px;text-align:right}
.foot{color:var(--mut);font-size:12px;padding:0 20px 18px}
</style></head><body>
<header><h1>GLIMPSE — on-device IDS</h1><span class=pill>ESP32-S3 · FP32 · 18 features</span>
<span class=pill>saliency XAI</span><span class=pill id=mode>source: —</span><span class=pill id=fakebadge style="display:none">FAKE — NO BOARD · synthetic verdicts</span><span id=phase>● waiting for data</span></header>
<div class=wrap>
  <div>
    <div class=card>
      <div class=lbl>live decision</div>
      <div id=verdict class="big">—</div><div class=sub>p(attack) = <b id=p>—</b></div>
      <div class=bar><i id=pbar></i></div>
      <div class=topfeat>flagged by <code id=top>—</code></div>
      <div class=tiles>
        <div class=tile><div class=n id=t_atk>0</div><div class=l>attacks</div></div>
        <div class=tile><div class=n id=t_ben>0</div><div class=l>benign</div></div>
        <div class=tile><div class=n id=t_rate>—</div><div class=l>pkts/sec</div></div>
      </div>
      <div class=sub style="margin-top:10px">processed <b id=t_sent>0</b> · elapsed <b id=t_el>0</b>s</div>
    </div>
    <div class=card id=scorecard>
      <div class=lbl>scorecard (vs ground truth)</div>
      <div class=cm>
        <div></div><div class=h>pred BENIGN</div><div class=h>pred ATTACK</div>
        <div class=rh>actual BENIGN</div><div class="cell good" id=c_tn><div class=cn>0</div><div class=cl>TN</div></div><div class="cell bad" id=c_fp><div class=cn>0</div><div class=cl>FP (false alarm)</div></div>
        <div class=rh>actual ATTACK</div><div class="cell bad" id=c_fn><div class=cn>0</div><div class=cl>FN (missed)</div></div><div class="cell good" id=c_tp><div class=cn>0</div><div class=cl>TP (caught)</div></div>
      </div>
      <div class=metrics><div>accuracy <b id=m_acc>—</b></div><div>recall <b id=m_rec>—</b></div><div>benign-FPR <b id=m_fpr>—</b></div></div>
      <div id=livenote>LIVE WIRE — no ground-truth labels, so the scorecard is N/A here (it's qualitative). Hard accuracy comes from the labeled N-BaIoT replay (Tier A).</div>
    </div>
  </div>
  <div>
    <div class=card>
      <div class=lbl>top flagged features (what the model keys on)</div>
      <div id=feats></div>
    </div>
    <div class=card>
      <div class=lbl>live packet feed</div>
      <div id=feed class=feed></div>
    </div>
  </div>
</div>
<div class=foot>On silicon: ~76 µs detection · ~165 µs with explanation · 13.3 KB of float weights serve both. Excludes the firmware; see report &sect;8.1. The board decides; this screen only displays.</div>
<script>
const $=id=>document.getElementById(id);
const fmt=(x,s="")=>x==null?"—":(x.toFixed?x.toFixed(1):x)+s;
function setFake(f){const b=$("fakebadge");if(b)b.style.display=f?"inline-block":"none";
  if(f)document.title="FAKE — GLIMPSE (no board)";}
function setMode(mode,src){
  $("mode").textContent="source: "+(mode==="live"?"LIVE WIRE":"N-BaIoT replay")+(src?(" · "+src):"");
  const live=mode==="live";$("scorecard").classList.toggle("dim",live);$("livenote").style.display=live?"block":"none";
}
function cm(s){
  $("c_tn").firstChild.textContent=s.tn;$("c_fp").firstChild.textContent=s.fp;
  $("c_fn").firstChild.textContent=s.fn;$("c_tp").firstChild.textContent=s.tp;
  $("m_acc").textContent=fmt(s.acc,"%");$("m_rec").textContent=fmt(s.recall,"%");$("m_fpr").textContent=fmt(s.benign_fpr,"%");
}
function feats(tf){
  if(!tf||!tf.length)return;const max=tf[0][1]||1;
  $("feats").innerHTML=tf.map(([n,c])=>`<div class=fr><span class=fn title="${n}">${n}</span><span class=fb><i style="width:${100*c/max}%"></i></span><span class=fc>${c}</span></div>`).join("");
}
function apply(e){
  if(e.type==="meta"){setMode(e.mode,e.src);if(e.fake!==undefined)setFake(e.fake);return}
  if(e.type==="error"){$("phase").textContent="⚠ "+e.msg;return}
  if(e.type==="done"){$("phase").textContent="✓ complete";return}
  if(e.type!=="row")return;
  $("verdict").textContent=e.verdict;$("verdict").className="big "+e.verdict;
  $("p").textContent=e.p.toFixed(3);$("top").textContent=e.top;$("pbar").style.width=(e.p*100)+"%";
  const s=e.stats;if(s.fake!==undefined)setFake(s.fake);
  $("t_atk").textContent=s.atk;$("t_ben").textContent=s.ben;$("t_sent").textContent=s.sent;
  $("t_rate").textContent=fmt(s.rate);$("t_el").textContent=fmt(s.elapsed);
  cm(s);feats(s.top_feats);
  $("phase").textContent=(s.phase==="under attack"?"🔴 under attack":(s.mode==="live"?"● monitoring (live)":"● monitoring"));
  const f=$("feed"),d=document.createElement("div");d.className="row";
  const lab=e.label==null?"<span></span>":(e.correct?"<span class=ok>OK</span>":"<span class=miss>MISS</span>");
  d.innerHTML=`<span class="tag ${e.verdict}">${e.verdict}</span><span>${e.p.toFixed(3)}</span><span class=top title="${e.top}">${e.top}</span>${lab}`;
  f.insertBefore(d,f.firstChild);while(f.children.length>120)f.removeChild(f.lastChild);
}
new EventSource("/events").onmessage=m=>{try{apply(JSON.parse(m.data))}catch(_){}}
</script></body></html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_GET(self):
        if self.path.startswith("/events"):
            self.send_response(200); self.send_header("Content-Type","text/event-stream")
            self.send_header("Cache-Control","no-cache"); self.end_headers()
            q=queue.Queue(maxsize=2000)
            with _subs_lock: _subs.append(q)
            try:
                for ev in _history[-120:]: self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
                while True:
                    try: ev=q.get(timeout=10)
                    except queue.Empty: ev=None
                    self.wfile.write(b": ping\n\n" if ev is None else f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
            except OSError: pass
            finally:
                with _subs_lock:
                    if q in _subs: _subs.remove(q)
        else:
            body=PAGE.encode()
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--capture",action="store_true"); ap.add_argument("--pcap")
    ap.add_argument("--synth",action="store_true",help="self-contained benign->scan stream (no network/admin)")
    ap.add_argument("--iface"); ap.add_argument("--list-ifaces",action="store_true")
    ap.add_argument("--port"); ap.add_argument("--baud",type=int,default=115200)
    ap.add_argument("--rate",type=float,default=3.0,help="rows/packets per second (default 3 — slow enough to watch the board)")
    ap.add_argument("--narrative",action="store_true"); ap.add_argument("--loop",action="store_true")
    ap.add_argument("--fake-serial",action="store_true")
    ap.add_argument("--host",default="127.0.0.1"); ap.add_argument("--http-port",type=int,default=8000)
    a=ap.parse_args()
    if a.list_ifaces:
        try: list_ifaces()
        except ImportError: sys.exit("pip install scapy  (Windows also needs Npcap)")
        return
    live=a.capture or a.pcap or a.synth
    if not a.csv and not live: sys.exit("give --csv FILE (Tier A), --capture/--pcap (Tier B), or --synth")
    if a.fake_serial:
        ser=FakeSerial(); mode="FAKE (no board)"; STATE["fake"]=True
    else:
        if not a.port: sys.exit("--port required unless --fake-serial (e.g. --port COM5 or /dev/ttyUSB0)")
        try: ser=RealSerial(a.port,a.baud)
        except Exception as e: sys.exit(f"serial open failed: {e}")
        mode=f"{a.port}@{a.baud}"
    if a.csv: tgt,args=(csv_worker,(ser,a.csv,a.rate,a.narrative,a.loop))
    elif a.synth: tgt,args=(synth_worker,(ser,a.rate))
    else: tgt,args=(capture_worker,(ser,a.rate,a.iface,a.pcap))
    srv=ThreadingHTTPServer((a.host,a.http_port),Handler)
    threading.Thread(target=tgt,args=args,daemon=True).start()
    print(f"[dashboard] source={'live' if live else a.csv} serial={mode} rate={a.rate}/s | open http://{a.host}:{a.http_port}")
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: ser.close()

if __name__=="__main__": main()
