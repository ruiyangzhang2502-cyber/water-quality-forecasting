# Water Quality Forecasting and Risk Assessment

APMCM 2026 (16th Asia-Pacific Mathematical Contest in Modeling) — First Prize

Forecasting and risk assessment for a full-scale water treatment plant using 15 months of operational records (12 samples per day, 20+ variables). This repository contains the four problem solutions, figures, result tables, and the LaTeX paper.

## Problem

A water plant records raw-water quality, process parameters, finished-water quality, and equipment status every two hours. The task has four parts:

1. forecast finished-water turbidity (NTU) for specific dates in February 2026, with intraday patterns;
2. identify the dominant time lags and effects of upstream variables on finished-water NTU;
3. build a physical and data-driven multi-step prediction model for the treatment process;
4. classify daily water-quality risk for January–March 2026 and analyse sensitivity.

## Approach

- **P1 — template forecasting and factor attribution.** Calendar templates (weekday / weekend / holiday, aligned to the lunar calendar), Holt–Winters exponential smoothing, and a two-layer correlation analysis (level and residual). Honest finding: Holt–Winters underperformed simple baselines (`guess yesterday` RMSE 0.2409 vs Holt RMSE 0.4435), so the template approach carried the final forecast. `FILT. NTU` (filtered-water turbidity) is the strongest predictor (r = 0.838 raw, r = 0.559 on residuals).
- **P2 — Koyck distributed-lag model.** Estimated immediate effects and decay parameters per input. `R/W NTU` and `ALUM` show very long memory (about 198 h average lag); `R/W FLOW` decays quickly (about 2.5 h).
- **P3 — physical + MLP multi-step prediction.** A CSTR/RTD model selects `n = 1` fully mixed tanks with 4 h residence time (physical RMSE 0.588); an MLP gives 2–24 h multi-step forecasts, with accuracy decaying with horizon.
- **P4 — risk grading.** Daily risk classes for January–March 2026 based on predicted and measured NTU; all 90 days fall in the safe class (NTU well below the 1 NTU standard).

## Data

The original contest attachments are kept under `附件/` with their original Chinese folder names, because the code resolves them by relative path. 2025 data: 4,087 valid records; 2026 Q1 data: 36 records.

## Reproduce

```bash
pip install -r requirements.txt
cd code
python problem1.py     # regenerates P1 outputs under ../results and ../figures
python problem2.py
python problem3.py
python problem4.py
```

Compile the paper with XeLaTeX (Chinese fonts required):

```bash
cd paper
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

## Repository layout

```
code/        problem1.py ... problem4.py, utils.py
附件/        original contest data (Chinese folder names preserved)
figures/     result figures (PDF) and DrawIO sources
paper/       LaTeX source of the paper
results/     result CSV tables
docs/        modeling report, results report, AI disclosure
problem.txt  problem statement
```

## AI assistance

See `docs/ai-usage-disclosure.md`. AI tools were used for coding assistance and language editing; model choices and result verification were performed by the author.

## License

Code: MIT. Paper and figures: CC BY-NC-ND 4.0.
