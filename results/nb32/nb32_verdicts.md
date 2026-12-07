# NB32 verdicts (2026-12-06 06:07, QUICK=False, SMOKE=False, TF 2.21.0)

| id | question | verdict | evidence | paper action |
|---|---|---|---|---|
| V0 | Does F1 hide the FPR cost of pruning at 0.70? | **YES** | FPR 0.0018 (0.95, 30 f) → 0.0316 (0.70, 18 f), ×17.1; ΔF1 0.0016 | Replace 'costs 0.0016 F1' with the FPR cost; add the threshold-vs-FPR table (E0). |
| V1a | Does the original loop reproduce NB29's 18-feature FPR? | **REPRODUCED** | FPR 0.0318 ± 0.0004 vs reference 0.0314 | None. |
| V1b | Does the 40-epoch cap bind in the original loop? | **YES** | cap binds in 60% of seeds; best epoch 34.0 of 37.0 run | Appendix C: report epochs run and best epoch; describe stopping as 'best-validation epoch within 40'. |
| V1-zero_bias | Does 'zero_bias' change the deployed model? | **NO EFFECT** | ΔFPR -0.0000 (thr 0.0020); Δrecall -0.0000 (thr 0.0010); epochs 33, best 30 | One line in Appendix C: tested, no effect (give Δ); shipped weights stand. |
| V1-weighted_val | Does 'weighted_val' change the deployed model? | **NO EFFECT** | ΔFPR -0.0005 (thr 0.0020); Δrecall +0.0000 (thr 0.0010); epochs 40, best 39 | One line in Appendix C: tested, no effect (give Δ); shipped weights stand. |
| V1-long | Does 'long' change the deployed model? | **NO EFFECT** | ΔFPR -0.0006 (thr 0.0020); Δrecall +0.0001 (thr 0.0010); epochs 71, best 56 | One line in Appendix C: tested, no effect (give Δ); shipped weights stand. |
| V1-he_init | Does 'he_init' change the deployed model? | **NO EFFECT** | ΔFPR -0.0002 (thr 0.0020); Δrecall -0.0001 (thr 0.0010); epochs 40, best 38 | One line in Appendix C: tested, no effect (give Δ); shipped weights stand. |
| V1-fixed | Does 'fixed' change the deployed model? | **IMPROVES** | ΔFPR -0.0057 (thr 0.0042); Δrecall +0.0004 (thr 0.0010); epochs 140, best 128 | Fixed loop is better: flash the E11 headers, re-run the NB30 board stream and the NB31 unused-row FPR test, update the paper's deployed numbers. |
| V2 | Is the FPR bias from the feature set (not variance / training)? | **NOT SHOWN** | |train−test FPR| 0.0010; test FPR at 30% vs 100% data 0.0324 vs 0.0244; 0.0% of FPs are opposite-label twins; 0.00% of benign test rows have an attack twin | Do not claim the FPR is representational; report E2 numbers as they are. |
| V3 | Do width, dropout or L2 change FPR? | **NOT FLAT** | mean FPR across configs 0.0134–0.0309; smallest config within the rule of (64,32): ('(32, 16) do=0 l2=0', 1153) | Report the E3 table; the configuration with the lowest FPR is a candidate revision. |
| V4 | Does the MLP beat logistic regression in distribution? | **YES** | MLP FPR 0.0318 recall 0.9991 | LR FPR 0.0418 recall 0.9974 | Add LR row to the in-distribution comparison. |
| V5 | Is the displayed probability miscalibrated enough to ship a temperature? | **SHIP T** | ECE raw 0.0200 → temperature 0.0006 (T≈0.57); prior-corrected FPR 0.0403 | Divide the logit by T on the board before the sigmoid (verdicts unchanged); report ECE before/after. |
| V6 | How many explanations can the deployed network give? | **REPORT** | 3739 activation patterns on test rows (top-5 cover 36.8%); 2.6 distinct top features, modal 'H_L0.01_weight' on 61.0%; dead units h1/h2 0.0/0.0 | Explains the board's two-valued top feature (Limitations, Explanations). |
| V7 | How stable is the feature selection? | **MODERATE** | Φ 0.678, mean Jaccard 0.583, in every draw: 9 features | Report Φ in Features and feature selection. |
| V8 | Do Pearson and Spearman pruning agree? | **DISAGREE** | Jaccard 0.179 | Limitation: selection depends on the correlation measure. |
| V9 | Is training deterministic with op determinism on? | **YES** | max |Δw| 0.00e+00 | Appendix C + repo: determinism on, TF/Keras versions. |
| V10 | Does a per-device AE (Meidan protocol) work? | **NO** | all115: AUC 0.9935, F1 0.909 at recall 0.833 / FPR 0.0097; deployed18: AUC 0.8996, F1 0.821 at recall 0.697 / FPR 0.0108 | Keep the AE sentence, adding 'and also under the per-device protocol of Meidan et al. (NB32)'. |

Flash the fixed model: YES
