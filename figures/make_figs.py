"""Draws the paper's figures (vector PDF) from the result files in ../results.
Every plotted value is read from a CSV/JSON there, except the on-board latency and
charge figures, which are typed in below from the board logs in ../firmware.
Usage: python make_figs.py   (writes the PDFs next to this script)"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.normpath(os.path.join(HERE, "..", "results"))
OUT = HERE
os.makedirs(OUT, exist_ok=True)

# validated categorical slots (light mode), fixed order
# Okabe-Ito colour-blind-safe palette (chosen by Sarvesh, 5 Nov 2026)
C1, C2, C3, C4 = "#0072B2", "#D55E00", "#009E73", "#E69F00"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
W = 5.1  # inches, sn-jnl text width is 372pt = 5.15in

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "text.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "axes.titleweight": "normal",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
})

def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

def check_overlaps(fig, name):
    """Report every pair of visible text boxes (ticks, labels, titles, annotations, legends) that intersect by > 1 px."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0:
            bb = t.get_window_extent(r)
            if bb.width > 0 and bb.height > 0: boxes.append((t.get_text().strip()[:18], bb))
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            w = min(a.x1, b.x1) - max(a.x0, b.x0); h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 1 and h > 1: hits.append((boxes[i][0], boxes[j][0]))
    print(f"   overlap check {name}: {len(hits)} overlapping text pair(s)" + (f": {hits[:6]}" if hits else ""))
    return hits

def save(fig, name):
    check_overlaps(fig, name)
    p = os.path.join(OUT, name)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(p[:-4] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)   # PNG copy for the README
    plt.close(fig)
    print("wrote", p)

# ---------------------------------------------------------------- Fig. latency/energy
def fig_cost():
    # Board logs of 5 Nov 2026 (firmware/glimpse_board_v2/logs): warm = mean of 1,000 cycle-counted calls;
    # cold = first explained pass after each of 30 resets; charge = INA219 V and I integrated over 10 s windows.
    # The INT8 interpreter and the naive path (marked *) come from the earlier session of 19 Oct 2026.
    fig = plt.figure(figsize=(W, 3.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.2, 1], hspace=0.75, wspace=0.55)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    fwd, uni = 75.98, 166.13
    rows = [("Detection, INT8 interpreter*", [(83.1, C4)], 83.1),
            ("Detection, float", [(fwd, C1)], fwd),
            ("Explained, naive path*", [(83.1, C4), (76.9, C1), (89.6, C2)], 249.5),
            ("Explained, unified path", [(fwd, C1), (uni - fwd, C2)], uni)]
    for i, (lab, segs, tot) in enumerate(rows[::-1]):
        left = 0
        for v, col in segs:
            a.barh(i, v - 1.2, left=left, height=0.52, color=col, zorder=3); left += v
        a.text(left + 4, i, f"{tot:.1f} µs", va="center", fontsize=7, color=INK)
    a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows[::-1]])
    a.set_xlim(0, 300); a.set_xlabel("Latency per row, warm (µs); * earlier measurement session")
    grid(a, "x")
    a.legend(handles=[Patch(color=C4, label="INT8 forward (TFLM)"), Patch(color=C1, label="Float forward"),
                      Patch(color=C2, label="Backward pass + top-1")], loc="upper right", handlelength=1.0)
    a.set_title("(a) One row, deployed 18-feature model")
    m = [("18 f., warm", fwd, uni - fwd), ("18 f., cold", 587.74, 99.08),
         ("20 f., warm", 78.65, 172.36 - 78.65), ("20 f., cold", 610.43, 102.79)]
    for i, (lab, f_, b_) in enumerate(m[::-1]):
        b.barh(i, f_ - 5, height=0.52, color=C1, zorder=3); b.barh(i, b_ - 5, left=f_, height=0.52, color=C2, zorder=3)
        b.text(f_ + b_ + 15, i, f"{f_ + b_:.0f}", va="center", fontsize=7, color=INK)
    b.set_yticks(range(len(m))); b.set_yticklabels([x[0] for x in m[::-1]]); b.set_xlim(0, 860)
    b.set_xlabel("Explained verdict (µs)"); grid(b, "x"); b.set_title("(b) First pass after a reset")
    # charge per inference: mean of three rounds (20 f.: mean of two battery runs, which differ by < 0.5 %)
    q = {"18 features": dict(det=(6.030, 2.135), xai=(12.839, 4.380)),
         "20 features": dict(det=(6.219, 2.203), xai=(13.326, 4.583))}
    x = np.arange(2); w = 0.36
    for k, (key, col) in enumerate((("det", C1), ("xai", C2))):
        tot = np.array([q[m_][key][0] for m_ in q]); act = np.array([q[m_][key][1] for m_ in q])
        xs = x + (k - 0.5) * (w + 0.03)
        c.bar(xs, act, w, color=col, zorder=3)
        c.bar(xs, tot - act, w, bottom=act, color=col, alpha=0.35, zorder=3)
    for xi, m_ in zip(x, q):
        c.text(xi + 0.2, q[m_]["xai"][0] + 0.6, f"×{q[m_]['xai'][0] / q[m_]['det'][0]:.2f}", ha="center", fontsize=7, color=INK)
    c.set_xticks(x); c.set_xticklabels(list(q)); c.set_ylabel("Charge per inference (µC)"); c.set_ylim(0, 16.5); grid(c)
    c.legend(handles=[Patch(color=C1, label="Verdict"), Patch(color=C2, label="Verdict + saliency"),
                      Patch(color=MUTED, label="Above idle (darker)"), Patch(color=MUTED, alpha=0.35, label="Idle share (lighter)")],
             loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=2, handlelength=1.0, columnspacing=0.9)
    c.set_title("(c) Supply charge")
    save(fig, "fig_cost.pdf")

# ---------------------------------------------------------------- Fig. setup
def fig_setup():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(W, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    def box(x, y, w, h, title, body):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", linewidth=0.8,
                                    edgecolor=INK2, facecolor="#f4f4f1", zorder=2))
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=7.3, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + h - 5.4, body, ha="center", va="top", fontsize=6.0, color=INK2, linespacing=1.3, zorder=3)
    box(0.5, 26, 22, 18, "Host PC", "stream_compare.py\nsave_report.py")
    box(34, 20, 34, 24, "ESP32-S3-DevKitC-1", "240 MHz, Wi-Fi off\nfloat MLP + backward\npass (saliency)\ndepth-10 tree")
    box(78.5, 34, 21, 10, "OLED", "SH1106, 128×64")
    box(78.5, 12, 21, 12, "INA219", "bus voltage and\ncurrent, 0.1 Ω")
    box(0.5, 2, 22, 12, "Battery", "energy runs only\nUSB unplugged")
    kw = dict(color=C1, linewidth=1.1, zorder=1, solid_capstyle="butt")
    ax.annotate("", xy=(33.4, 36), xytext=(23.1, 36), arrowprops=dict(arrowstyle="<->", color=C1, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text(28.2, 37.1, "USB", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.text(28.2, 34.8, "data, 5 V", ha="center", va="top", fontsize=6, color=INK2)
    ax.plot([68.6, 73.2], [32, 32], **kw); ax.plot([73.2, 73.2], [20, 39], **kw)
    ax.plot([73.2, 77.9], [39, 39], **kw); ax.plot([73.2, 77.9], [20, 20], **kw)
    ax.text(70.9, 33.0, "I²C", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.text(70.9, 30.9, "GPIO\n8, 9", ha="center", va="top", fontsize=5.8, color=INK2, linespacing=1.15)
    pk = dict(color=C2, linewidth=1.6, zorder=1, solid_capstyle="butt")
    ax.plot([23.1, 89], [7.5, 7.5], **pk); ax.plot([89, 89], [7.5, 11.6], **pk)
    ax.annotate("", xy=(51, 19.6), xytext=(77.9, 15.5), arrowprops=dict(arrowstyle="-|>", color=C2, lw=1.6,
                connectionstyle="angle,angleA=180,angleB=90,rad=0", shrinkA=0, shrinkB=0))
    ax.text(56, 8.3, "battery +  to  VIN+", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.text(64.5, 16.3, "VIN−  to  5 V pin", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.text(25, 2.6, "battery −  to  board GND", ha="left", va="bottom", fontsize=6.3, color=INK2)
    ax.legend(handles=[Line2D([], [], color=C1, lw=1.1, label="data (USB, I²C)"),
                       Line2D([], [], color=C2, lw=1.6, label="supply path, energy runs")],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=1.8)
    save(fig, "fig_setup.pdf")

# ---------------------------------------------------------------- Fig. validity
def fig_validity():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.9), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.38})
    # NB17 validity battery (report Table 'validity battery') and NB27 on the flashed weights
    xai = json.load(open(os.path.join(R, "nb27", "deployed_xai_validity.json")))
    labels = ["Gradient\n×Input", "Integrated\nGradients", "Saliency", "Saliency,\nflashed"]
    model = [0.793, 0.692, -0.056, xai["model_randomisation"]["spearman_mean"]]
    data = [0.780, 0.610, -0.110, xai["data_randomisation"]["spearman_mean"]]
    x = np.arange(4); w = 0.36
    a.axhspan(-0.15, 0.15, color="#f0efec", zorder=0)
    a.text(-0.45, -0.21, "passes: ≈ 0", fontsize=6.5, color=INK2, ha="left", va="bottom")
    a.bar(x - w / 2 - 0.01, model, w, color=C1, zorder=3, label="Model randomisation")
    a.bar(x + w / 2 + 0.01, data, w, color=C2, zorder=3, label="Data randomisation")
    a.axhline(0, color=AXIS, linewidth=0.6, zorder=2)
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=6.5)
    a.set_ylabel("Spearman ρ, randomised vs trained"); a.set_ylim(-0.25, 0.95)
    grid(a); a.legend(loc="upper right", handlelength=1.0)
    a.set_title("(a) Randomisation tests")
    s = pd.read_csv(os.path.join(R, "nb26", "deployed_saliency_stability.csv"))["rho"].to_numpy()
    n1 = int((s >= 0.999999).sum())
    bins = np.linspace(0.6, 1.0, 21)
    b.hist(s[s < 0.999999], bins=bins, color=C1, zorder=3, rwidth=0.88)
    b.bar(1.0 + 0.01, n1, width=0.016, color=C2, zorder=3)
    b.text(1.0 + 0.01, n1 + 12, f"ρ = 1\n{n1} rows", ha="center", fontsize=6.5, color=INK)
    b.set_xlim(0.6, 1.035); b.set_ylim(0, n1 * 1.3)
    b.set_xlabel("Spearman ρ under 1 % input noise"); b.set_ylabel("Rows (of 1,000)"); grid(b)
    b.set_title("(b) Stability, flashed weights")
    b.text(0.62, n1 * 1.18, f"mean {s.mean():.3f}\nmedian {np.median(s):.3f}", fontsize=6.5, color=INK2, va="top")
    save(fig, "fig_validity.pdf")

# ---------------------------------------------------------------- Fig. duplicates
def fig_duplicates():
    rs = pd.read_csv(os.path.join(R, "nb28", "rescore_results.csv"))
    ig = pd.read_csv(os.path.join(R, "nb28", "integrity_results.csv"))
    spec = [("N-BaIoT", "NB16 random split", "test", "15% test", "N-BaIoT, random split"),
            ("N-BaIoT", "NB16 temporal split", "test", "last 15% of each stream", "N-BaIoT, temporal split"),
            ("N-BaIoT", "NB11 deployed model", "random 15% test", "random 15% test", "N-BaIoT, deployed model"),
            ("CICIoT2023", "NB21 in-distribution", "random 15% test", "random 15% test", "CICIoT2023"),
            ("NF-BoT-IoT-v2", "NB22 in-distribution", "random 15% test", "random 15% test", "NF-BoT-IoT-v2 (1M sample)"),
            ("NF-v2 (shared schema)", "NB23 in-distribution", "NF-BoT-IoT-v2", "NF-BoT-IoT-v2 15% test", "NF-BoT-IoT-v2 (shared schema)"),
            ("NF-v2 (shared schema)", "NB23 in-distribution", "NF-CSE-CIC-IDS2018-v2", "NF-CSE-CIC-IDS2018-v2 15% test", "NF-CSE-CIC-IDS2018-v2"),
            ("NF-v2 (shared schema)", "NB23 in-distribution", "NF-ToN-IoT-v2", "NF-ToN-IoT-v2 15% test", "NF-ToN-IoT-v2"),
            ("NF-v2 (shared schema)", "NB23 in-distribution", "NF-UNSW-NB15-v2", "NF-UNSW-NB15-v2 15% test", "NF-UNSW-NB15-v2")]
    rows = []
    for ds, prot, part_r, part_i, lab in spec:
        r = rs[(rs.dataset == ds) & (rs.protocol == prot) & (rs.part == part_r)].set_index("test_subset")
        i = ig[(ig.dataset == ds) & (ig.protocol == prot) & (ig.part == part_i) & (ig.space == "full")].iloc[0]
        rows.append(dict(lab=f"{lab}  ({i.test_seen_pct:.1f} %)", ra=r.loc["all", "recall"], ru=r.loc["unseen_full", "recall"],
                         fa=r.loc["all", "benign_fpr"], fu=r.loc["unseen_full", "benign_fpr"]))
    d = pd.DataFrame(rows)[::-1].reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True, gridspec_kw={"wspace": 0.30})
    for ax, ca, cu, xl in ((a, "ra", "ru", "Attack recall"), (b, "fa", "fu", "Benign false-positive rate (log)")):
        for y, row in d.iterrows():
            ax.plot([row[ca], row[cu]], [y + 0.13, y - 0.13], color=AXIS, linewidth=1.2, zorder=2)
        ax.scatter(d[ca], d.index + 0.13, s=20, marker="o", color=C1, zorder=3, edgecolor="white", linewidth=0.6, label="All test rows")
        ax.scatter(d[cu], d.index - 0.13, s=24, marker="^", color=C2, zorder=4, edgecolor="white", linewidth=0.6, label="Never-seen test rows")
        ax.set_xlabel(xl); grid(ax, "x")
    a.set_yticks(d.index); a.set_yticklabels(d.lab, fontsize=7)
    a.set_xlim(0.83, 1.004); a.set_xticks([0.85, 0.90, 0.95, 1.00])
    b.set_xscale("log"); b.set_xlim(3e-4, 0.2)
    a.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.07), ncol=2, handletextpad=0.3)
    a.set_title("(a) Recall", loc="left"); b.set_title("(b) Benign FPR", loc="left")
    save(fig, "fig_duplicates.pdf")
    return d

# ---------------------------------------------------------------- Fig. unseen families
def fig_lofo():
    arms = pd.read_csv(os.path.join(R, "nb25", "ciciot2023_shortcut_arms.csv"))
    A = arms[arms.arm == "A_baseline"]
    fams = ["ddos", "dos", "mirai", "recon", "spoofing", "web", "bruteforce"]
    names = {"ddos": "DDoS", "dos": "DoS", "mirai": "Mirai", "recon": "Recon.", "spoofing": "Spoof.", "web": "Web", "bruteforce": "Brute\nforce"}
    vol = {"ddos", "dos", "mirai"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.85), gridspec_kw={"width_ratios": [7, 3.3], "wspace": 0.25}, sharey=True)
    for i, f in enumerate(fams):
        v = A[A.held == f].unseen_recall.to_numpy(); col = C1 if f in vol else C2
        a.bar(i, v.mean(), 0.56, color=col, zorder=3, alpha=0.9)
        a.scatter(np.full(len(v), i) + np.array([-0.12, 0, 0.12])[:len(v)], v, s=9, color=INK, zorder=4)
        a.text(i, max(v.max(), v.mean()) + 0.035, f"{v.mean():.3f}", ha="center", fontsize=6.5)
    a.set_xticks(range(7)); a.set_xticklabels([names[f] for f in fams], fontsize=6.4); a.set_ylim(0, 1.12)
    a.set_ylabel("Recall on the withheld family"); grid(a)
    a.set_title("(a) CICIoT2023, 7 folds × 3 seeds")
    # NF-BoT-IoT-v2: original NB22 run (report), NB22-fix re-run (CSV), NB28 retrain (CSV)
    e1b = pd.read_csv(os.path.join(R, "nb29", "e1b_nfbot_lofo.csv"))      # NB29: five seeds
    for i, f in enumerate(["ddos", "dos", "recon"]):
        v = e1b[e1b.held == f].withheld_recall.to_numpy(); col = C1 if f in vol else C2
        b.bar(i, v.mean(), 0.56, color=col, zorder=3, alpha=0.9)
        b.scatter(np.full(len(v), i) + np.linspace(-0.16, 0.16, len(v)), v, s=9, color=INK, zorder=4)
        b.text(i, max(v.max(), v.mean()) + 0.035, f"{v.mean():.3f}", ha="center", fontsize=6.5)
    b.set_xticks(range(3)); b.set_xticklabels(["DDoS", "DoS", "Recon"]); grid(b)
    b.set_title("(b) NF-BoT-IoT-v2, 5 seeds")
    a.legend(handles=[Patch(color=C1, label="Volumetric family"), Patch(color=C2, label="Stealthy family"),
                      Line2D([], [], marker="o", linestyle="", color=INK, markersize=3, label="One seed / run")],
             loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=1.0)
    save(fig, "fig_lofo.pdf")

# ---------------------------------------------------------------- Fig. remedies
def fig_remedies():
    arms = pd.read_csv(os.path.join(R, "nb25", "ciciot2023_shortcut_arms.csv"))
    g = arms.groupby(["group", "arm"])[["unseen_recall", "benign_fpr"]].mean()
    style = {"A_baseline": ("A", C1, False), "A1_fpr_matched": ("A1", C1, True),
             "C_ablate_top5": ("C", C2, False), "C1_ablate_fpr_matched": ("C1", C2, True),
             "B_mahal_fpr0.5": ("B", C3, True), "B2_mahal_fpr5": ("B2", C3, True),
             "D_fam_balanced": ("D", C4, False), "D1_balanced_fpr_matched": ("D1", C4, True)}
    off = {("stealthy", "A1"): (6, -3), ("stealthy", "D1"): (-11, -11), ("stealthy", "C1"): (4, 3), ("stealthy", "C"): (-10, 2),
           ("volumetric", "C1"): (5, -4), ("volumetric", "A1"): (-14, 2), ("volumetric", "D1"): (5, -7)}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"wspace": 0.3})
    for ax, grp, ttl in ((axes[0], "stealthy", "(a) Stealthy families (4 folds)"), (axes[1], "volumetric", "(b) Volumetric families (3 folds)")):
        gg = g.loc[grp]
        ra, fa = gg.loc["A1_fpr_matched", "unseen_recall"], gg.loc["A1_fpr_matched", "benign_fpr"]
        ax.fill_between([5e-4, fa], [ra, ra], [1.05, 1.05], color="#E6E6E6", zorder=0, linewidth=0)
        for arm, (lab, col, filled) in style.items():
            x, y = gg.loc[arm, "benign_fpr"], gg.loc[arm, "unseen_recall"]
            ax.scatter(x, y, s=34, facecolor=col if filled else "white", edgecolor=col, linewidth=1.4, zorder=4)
            dx, dy = off.get((grp, lab), (5, 2))
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=INK)
        ax.set_xscale("log"); ax.set_xlim(5e-4, 0.25)
        ax.set_xlabel("Benign false-positive rate (log)"); grid(ax, "both"); ax.set_title(ttl)
    axes[0].set_ylim(0, 0.55); axes[1].set_ylim(0.8, 1.01)
    axes[0].set_ylabel("Recall on the withheld family")
    axes[0].text(6e-4, 0.53, "dominates A1", fontsize=6.5, color=INK2, va="top")
    fig.legend(handles=[Line2D([], [], marker="o", linestyle="", markerfacecolor=c, markeredgecolor=c, markersize=5, label=l)
                        for c, l in ((C1, "Baseline (A, A1)"), (C2, "Top-5 ablation (C, C1)"), (C3, "Novelty gate (B, B2)"), (C4, "Family-balanced (D, D1)"))]
               + [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, markersize=5, label="threshold 0.5"),
                  Line2D([], [], marker="o", linestyle="", markerfacecolor=INK2, markeredgecolor=INK2, markersize=5, label="matched budget")],
               loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig_remedies.pdf")

# ---------------------------------------------------------------- Fig. zero-shot
def fig_zeroshot():
    z = pd.read_csv(os.path.join(R, "nb23", "nfv2_zeroshot_transfer.csv"))
    order = ["NF-BoT-IoT-v2", "NF-CSE-CIC-IDS2018-v2", "NF-ToN-IoT-v2", "NF-UNSW-NB15-v2"]
    short = ["BoT-\nIoT", "CSE-CIC-\nIDS2018", "ToN-\nIoT", "UNSW-\nNB15"]
    rec = z.pivot(index="source", columns="target", values="recall").loc[order, order].to_numpy()
    fpr = z.pivot(index="source", columns="target", values="benign_fpr").loc[order, order].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"wspace": 0.45})
    for ax, M, cmap, ttl in ((axes[0], rec, "Blues", "(a) Attack recall"), (axes[1], fpr, "Oranges", "(b) Benign false-positive rate")):
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}" if v >= 0.01 else f"{v:.3f}", ha="center", va="center", fontsize=6.8,
                        color="white" if v > 0.55 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(short, fontsize=6.4); ax.set_yticklabels(short, fontsize=6.4)
        ax.set_xlabel("Tested on"); ax.set_title(ttl)
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Trained on")
    save(fig, "fig_zeroshot.pdf")

# ---------------------------------------------------------------- Fig. adversarial
def fig_adversarial():
    d = pd.read_csv(os.path.join(R, "nb20", "adversarial_robustness_seeded.csv"))
    fig, ax = plt.subplots(figsize=(W * 0.66, 1.95))
    for model, col in (("standard", C1), ("adv-trained", C2)):
        for attack, ls, mk in (("fgsm", "--", "s"), ("pgd", "-", "o")):
            s = d[(d.model == model) & (d.attack == attack)].groupby("eps").attack_recall
            m, lo, hi = s.mean(), s.min(), s.max()
            ax.fill_between(m.index, lo, hi, color=col, alpha=0.12, linewidth=0, zorder=2)
            ax.plot(m.index, m.values, ls, color=col, linewidth=1.4, marker=mk, markersize=3.2, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.6)
    ax.axvline(0.2, color=MUTED, linewidth=0.7, linestyle=":", zorder=1)
    ax.text(0.205, 0.53, "training\nbudget", fontsize=6.5, color=INK2, va="bottom")
    ax.set_xlabel("L∞ budget ε (standardised feature units)"); ax.set_ylabel("Attack recall under evasion")
    ax.set_ylim(0.5, 1.02); grid(ax, "both")
    ax.legend(handles=[Line2D([], [], color=C1, linewidth=2.2, label="Standard"), Line2D([], [], color=C2, linewidth=2.2, label="Adversarially trained"),
                       Line2D([], [], color=INK2, linestyle="--", marker="s", markersize=3, label="FGSM"),
                       Line2D([], [], color=INK2, linestyle="-", marker="o", markersize=3, label="PGD-10")],
              loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=1, handlelength=1.8)
    save(fig, "fig_adversarial.pdf")

if __name__ == "__main__":
    fig_setup(); fig_cost(); fig_validity(); d = fig_duplicates(); fig_lofo(); fig_remedies(); fig_zeroshot(); fig_adversarial()
    print(d.round(4).to_string())
