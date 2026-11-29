# 2026 APMCM Problem A | Team apmcm26307344

- [English manuscript](paper/Aapmcm26307344.pdf)
- [Chinese manuscript](paper/Aapmcm26307344-zh.pdf)
- [LaTeX source](paper/main.tex)
- [Reproduction instructions](paper/REPRODUCE.md)

## Problem 1 | Inundation mapping

The primary method is a [five-channel CNN](src/a1/train_cnn_band4.py) trained on Attachment 1. It uses four pre-event optical channels and post-event SAR. The fourth optical band is treated as putative NIR, with its wavelength awaiting confirmation from the original product metadata.

The [random forest](src/a1/replay_team_rf.py) remains a benchmark alongside the Lee threshold. With all four optical bands and SAR, CNN versus RF gives IoU 0.5343 versus 0.3976 and area MAE 0.0637 versus 0.1243 km² on the same 164 spatially held-out tiles. The [matched band-4 comparison](runs/a1_band4_comparison_v1/summary.json) includes both models with and without the fourth optical band.

The [Hengzhou cross-check](runs/a3_a4_hengzhou_evidence_v1/summary.json) compares the A3 masks with published SAR evidence and follows the disagreement into A4 rescue priorities.

Run the following twice from `paper/` to compile the manuscript:

```sh
xelatex -interaction=nonstopmode -halt-on-error -jobname=Aapmcm26307344 main.tex
```

The manuscript ships with its referenced figures and generated table inputs.
The separately distributed competition reproduction ZIP contains the archived
experiment outputs and audit inputs used for numerical replay. Full model
training requires the official attachment and the separately documented
source products.
