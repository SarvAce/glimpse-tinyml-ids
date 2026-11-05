#!/usr/bin/env python3
"""AfterImage-style online feature extractor for the GLIMPSE live demo.

Produces GLIMPSE's 18 raw features directly from live packets, so the Stage-2
live demo needs only scapy + pyserial (no Kitsune-py clone, no signature
guessing). It implements the same damped-incremental-statistics idea as
Kitsune/AfterImage (Mirsky et al., NDSS 2018): per-stream decayed count/mean/
variance, and 2D magnitude/radius/covariance/PCC between the two directions of
a channel.

SCOPE / HONESTY: this is an AfterImage-*style* extractor for the LIVE, off-
distribution demo (watch the board react to a scan). It is not bit-identical to
the extractor that produced the N-BaIoT CSVs, so live-wire verdicts are
qualitative. All quantitative accuracy numbers come from streaming the real
N-BaIoT feature rows (Stage-1 eval). See HARDWARE_PROOF.md.
"""
import math

# GLIMPSE's 18 features, in the exact scaler.h / firmware order.
SELECTED = ["H_L0.01_weight","HH_L0.1_weight","HH_L0.01_magnitude","HpHp_L0.1_weight",
 "HH_L0.01_std","HpHp_L0.1_std","HH_L0.01_pcc","HH_L0.01_covariance","HH_L0.1_radius",
 "HH_L0.1_covariance","HpHp_L0.01_pcc","HpHp_L0.01_covariance","HH_L1_pcc","H_L1_variance",
 "HpHp_L3_radius","HH_jit_L0.01_variance","HH_L3_covariance","HH_jit_L3_variance"]

LAMBDAS = {0.01, 0.1, 1.0, 3.0}


class IncStat:
    """1D damped incremental statistic. isdiff=True => value is inter-arrival dt (jitter)."""
    __slots__ = ("lam", "CF1", "CF2", "w", "last", "isdiff", "lastraw")
    def __init__(self, lam, t0, isdiff=False):
        self.lam = lam; self.CF1 = 0.0; self.CF2 = 0.0; self.w = 1e-20
        self.last = t0; self.isdiff = isdiff; self.lastraw = t0
    def _decay(self, t):
        dt = t - self.last
        if dt > 0:
            f = 2.0 ** (-self.lam * dt)
            self.CF1 *= f; self.CF2 *= f; self.w *= f
        self.last = t
    def insert(self, v, t):
        if self.isdiff:
            d = t - self.lastraw; self.lastraw = t
            v = d if d > 0 else 0.0
        self._decay(t)
        self.CF1 += v; self.CF2 += v * v; self.w += 1.0
    def weight(self): return self.w
    def mean(self): return self.CF1 / self.w if self.w else 0.0
    def var(self):
        m = self.mean(); v = (self.CF2 / self.w - m * m) if self.w else 0.0
        return v if v > 0 else 0.0
    def std(self): return math.sqrt(self.var())


class IncStat2D:
    """Two linked 1D streams (the two directions of a channel) -> magnitude/radius/cov/pcc."""
    __slots__ = ("lam", "a", "b", "CF3", "w3", "last", "resA", "resB")
    def __init__(self, lam, t0):
        self.lam = lam; self.a = IncStat(lam, t0); self.b = IncStat(lam, t0)
        self.CF3 = 0.0; self.w3 = 1e-20; self.last = t0; self.resA = 0.0; self.resB = 0.0
    def _decay(self, t):
        dt = t - self.last
        if dt > 0:
            f = 2.0 ** (-self.lam * dt); self.CF3 *= f; self.w3 *= f
        self.last = t
    def update(self, side, v, t):
        s = self.a if side == 0 else self.b
        s.insert(v, t)
        res = v - s.mean()
        self._decay(t)
        if side == 0:
            self.CF3 += res * self.resB; self.resA = res
        else:
            self.CF3 += res * self.resA; self.resB = res
        self.w3 += 1.0
    def src(self, side): return self.a if side == 0 else self.b
    def magnitude(self): return math.sqrt(self.a.mean() ** 2 + self.b.mean() ** 2)
    def radius(self): return math.sqrt(self.a.var() + self.b.var())
    def cov(self): return self.CF3 / self.w3 if self.w3 else 0.0
    def pcc(self):
        d = self.a.std() * self.b.std()
        return self.cov() / d if d > 0 else 0.0


class AfterImage:
    """Maintains H / HH / HpHp / HH_jit streams and emits the 18 features per packet."""
    def __init__(self):
        self.H = {}       # srcIP -> {lam: IncStat}
        self.HH = {}      # frozenset{srcIP,dstIP} -> {lam: IncStat2D}
        self.HpHp = {}    # frozenset{src:sp, dst:dp} -> {lam: IncStat2D}
        self.HHj = {}     # frozenset{srcIP,dstIP} -> {lam: IncStat(isdiff)}

    @staticmethod
    def _side(key_pair, a):
        # deterministic ordering so 'a' side is stable across both directions
        lo = min(key_pair); return (0 if a == lo else 1), (lo, max(key_pair))

    def update(self, src_ip, dst_ip, sport, dport, size, t):
        size = float(size)
        # H (host, by source IP)
        h = self.H.setdefault(src_ip, {l: IncStat(l, t) for l in (0.01, 1.0)})
        for s in h.values(): s.insert(size, t)

        # HH (channel between the two IPs), 2D over the two directions
        side, key = self._side((src_ip, dst_ip), src_ip)
        hh = self.HH.setdefault(frozenset((src_ip, dst_ip)),
                                {l: IncStat2D(l, t) for l in (0.01, 0.1, 1.0, 3.0)})
        for s in hh.values(): s.update(side, size, t)

        # HH_jit (per-channel inter-arrival jitter)
        hj = self.HHj.setdefault(frozenset((src_ip, dst_ip)),
                                 {l: IncStat(l, t, isdiff=True) for l in (0.01, 3.0)})
        for s in hj.values(): s.insert(0.0, t)   # value ignored; dt used internally

        # HpHp (channel between src:sport and dst:dport), 2D
        pa, pb = f"{src_ip}:{sport}", f"{dst_ip}:{dport}"
        pside, _ = self._side((pa, pb), pa)
        hp = self.HpHp.setdefault(frozenset((pa, pb)),
                                  {l: IncStat2D(l, t) for l in (0.01, 0.1, 3.0)})
        for s in hp.values(): s.update(pside, size, t)

        # read features (current-source-side 1D stats for weight/std)
        hh_src = {l: hh[l].src(side) for l in hh}
        hp_src = {l: hp[l].src(pside) for l in hp}
        f = {
            "H_L0.01_weight":        h[0.01].weight(),
            "HH_L0.1_weight":        hh_src[0.1].weight(),
            "HH_L0.01_magnitude":    hh[0.01].magnitude(),
            "HpHp_L0.1_weight":      hp_src[0.1].weight(),
            "HH_L0.01_std":          hh_src[0.01].std(),
            "HpHp_L0.1_std":         hp_src[0.1].std(),
            "HH_L0.01_pcc":          hh[0.01].pcc(),
            "HH_L0.01_covariance":   hh[0.01].cov(),
            "HH_L0.1_radius":        hh[0.1].radius(),
            "HH_L0.1_covariance":    hh[0.1].cov(),
            "HpHp_L0.01_pcc":        hp[0.01].pcc(),
            "HpHp_L0.01_covariance": hp[0.01].cov(),
            "HH_L1_pcc":             hh[1.0].pcc(),
            "H_L1_variance":         h[1.0].var(),
            "HpHp_L3_radius":        hp[3.0].radius(),
            "HH_jit_L0.01_variance": hj[0.01].var(),
            "HH_L3_covariance":      hh[3.0].cov(),
            "HH_jit_L3_variance":    hj[3.0].var(),
        }
        return [float(f[name]) for name in SELECTED]


if __name__ == "__main__":
    # self-test: idle heartbeat vs a scan-like burst; features must stay finite and move.
    import random
    ai = AfterImage()
    t = 1000.0
    def ok(v): return all(math.isfinite(x) for x in v) and len(v) == 18
    # idle: one small packet/sec between two hosts
    for _ in range(20):
        v_idle = ai.update("10.0.0.5", "10.0.0.1", 40000, 80, 64, t); t += 1.0
    # burst: many packets to many ports (scan) in a short window
    for i in range(200):
        v_burst = ai.update("10.0.0.5", "10.0.0.9", 40000 + i, 1 + i, 60, t); t += 0.001
    assert ok(v_idle) and ok(v_burst), "non-finite or wrong-length feature vector"
    wi = v_idle[SELECTED.index("HH_L0.1_weight")]
    wb = v_burst[SELECTED.index("HpHp_L0.1_weight")]
    print("idle  HH_L0.1_weight   =", round(wi, 3))
    print("burst HpHp_L0.1_weight =", round(wb, 3))
    print("all 18 finite:", ok(v_idle) and ok(v_burst))
    print("SELF-TEST PASS")
