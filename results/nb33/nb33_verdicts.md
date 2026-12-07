# NB33 verdicts (2026-12-06 10:19, QUICK=False, SMOKE=False, TF 2.21.0)

| id | question | verdict | evidence | paper action |
|---|---|---|---|---|
| VR | Do the original-loop models reproduce NB32/NB29? | **REPRODUCED** | 18f 0.0318 (ref 0.0318); 20f 0.0028 (ref 0.0034) | None. |
| VA | Is the deployed 18-feature set an unlucky draw? | **TYPICAL** | deployed FPR 0.0316; re-drawn sets 0.0190–0.0315 (median 0.0198); deployed worse than 6/10 by the rule; 10/10 draws contain HpHp_L0.01_weight | Report the FPR range across draws; the 3.2% is representative of the recipe. |
| VB | Does one missing feature explain the 18f→20f gap? | **YES** | best: +HH_jit_L0.01_mean → FPR 0.0034, closes 98% of the gap (0.0316 → 0.0028) | State the mechanism: the deployed set lacks HH_jit_L0.01_mean; pruning at 0.70 dropped it in favour of a correlated window. |
| VC | Does dropout dominate the fixed loop at matched FPR (18f)? | **NO DIFFERENCE** | @0.5%: Δrecall +0.1310 (thr 0.3109); @1.0%: Δrecall +0.0002 (thr 0.0010); @2.0%: Δrecall +0.0004 (thr 0.0010); ΔpAUC +0.0065 | Dropout only moves the operating point; report the natural-threshold gain as an operating-point effect. |
| VD-fixed | Does 'fixed' improve the 20f revision? | **NO EFFECT** | FPR 0.0028 → 0.0026 (Δ -0.0001, thr 0.0010); recall Δ +0.0001 (thr 0.0010); @1% budget recall 1.0000 vs 0.9999 | Keep the measured 20f weights; one sentence in Appendix C. |
| VD-fixed_dropout | Does 'fixed_dropout' improve the 20f revision? | **IMPROVES** | FPR 0.0028 → 0.0012 (Δ -0.0015, thr 0.0010); recall Δ +0.0000 (thr 0.0010); @1% budget recall 1.0000 vs 0.9999 | Candidate replacement for the board's 20f weights: board-vs-host stream only (same architecture). |
| VE | Does dropout spread reliance across inputs (18f)? | **NOT SHOWN** | top-1 saliency share fixed 0.231 → dropout 0.235 | Leave the mechanism open. |

Hardware: optional board-vs-host stream for the improved 20f model
