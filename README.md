# Predictive Multitask Learning for Streaming Code-Switching

CS6140 Machine Learning · Final · Huanhuan Yan, Jiaming Li, Yuchen Huang, Zaixun Li

At word *t*, using only the prefix x₁…xₜ, we predict whether the next word switches language (`y_sw`) and how long
the new-language span will be (`y_dur`), on all 15 language pairs of
[SwitchLingua_text](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text).

## Contents

| Path | What it is |
|---|---|
| `Project_Update_1_Slides.pdf` | Slide deck |
| `Project_Update_1_Report.pdf` | Project report (ACM sigconf) |
| `github_repo/` | Code: streaming DataLoader, word segmentation and language ID, fixed split, naive baselines, results. See [`github_repo/README.md`](github_repo/README.md) for setup and usage |
| `report/` | LaTeX source of the Update 1 report (`build_report.py` writes `report.tex` from the result files; then `latexmk -pdf report.tex`) |
| `report_final/` | **Final paper**: `report.pdf` and its LaTeX source (`latexmk -pdf report.tex`) |
| `slides_final/` | **Final presentation**: `Final_Presentation.pptx`, generated from the committed results by `build_deck.py` (needs `python-pptx`) |

The SwitchLingua data is licensed and is not included in this repository. Download it from the dataset page;
`github_repo/README.md` explains where to put it.

## Project Update 2

The causal dual-head model and its experiments are in `github_repo/`:

* `cs_model.py`: causal dual-head model (XLM-R or mBERT encoder with a causal mask, switch and duration heads)
  and the multitask loss with `ignore_index=-1`
* `train_cs.py`: training and evaluation; `test_phase2.py`: unit tests; `plot_phase2.py`: figures
* `runs/`: configuration, training log and per-pair test results of every experiment

Results on the test split (15 pairs, full training split): XLM-R reaches a mean Anticipatory F1 of 0.628
(SD 0.085 across pairs) and mBERT 0.614, against 0.426 for the best Update 1 baseline. See
[github_repo/README.md](github_repo/README.md) for setup, the exact commands and all results.

## Final

Everything for the Final is in `github_repo/` (code, run logs, performance JSONs), `report_final/` (paper) and
`slides_final/` (presentation):

* Final runs on a Kaggle T4: XLM-R reaches a mean Anticipatory F1 of 0.627 (95% CI 0.625–0.630) and a duration
  accuracy of 0.591; σ_universality = 0.085, against 0.087–0.088 for two mBERT seeds and 0.102 for the naive
  baseline. Multitask learning beats a duration-only model on all 15 pairs (+0.008).
* Switch types, error analysis, a class-weighted duration loss, an end-to-end leakage audit, test-time prefix-only
  segmentation and a label check for the two Chinese pairs; `streaming_demo.py` prints the Next-Token Switch
  Probability and the Anticipated Duration word by word.
* A decoder pre-trained left to right (XGLM-564M) is the best and most universal model: F1 0.646 (+0.019 over
  XLM-R, 14 of 15 pairs), σ 0.083, duration accuracy 0.599.

See [github_repo/README.md](github_repo/README.md) for the commands and all numbers.
