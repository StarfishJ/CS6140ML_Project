# Predictive Multitask Learning for Streaming Code-Switching

CS6140 Machine Learning · Final ·  Huanhuan Yan, Jiaming Li, Yuchen Huang, Zaixun Li

At word *t*, using only the prefix x₁…xₜ, predict (1) whether the next word xₜ₊₁ is in a different language (`y_sw`)
and (2) how long the new-language span will be (`y_dur`: 0 = 1–2 words, 1 = 3–6, 2 = 7+, −1 = no switch).
This repository holds the data pipeline and baselines (Update 1) and the causal dual-head transformer with its
experiments (Update 2), and the final runs, evaluation, streaming demo and leakage audit (Final), for all 15 language pairs of
[SwitchLingua_text](https://huggingface.co/datasets/Shelton1013/SwitchLingua_text).

## Files

| File | What it does |
|---|---|
| `streaming_loader.py` | Streaming DataLoader: a PyTorch `IterableDataset` that reads one CSV row at a time and yields one example per word: window x₍ₜ₋₃₁₎…xₜ, LID of xₜ (prefix only), `y_sw`, `y_dur`; optional XLM-R / mBERT subword ids |
| `word_lid.py` | Word-level language ID for the 15 pairs (Unicode script, wordfreq, MuRIL Hinglish LID) |
| `make_split.py` | Fixed 70 / 10 / 20 train / val / test split by source row → `split_manifest.json` |
| `run_loader_baselines.py` | Switch baselines (always stay / always switch / current LID / naive current word), a punctuation-aware reference, and duration baselines (majority bin, current-LID bin, current-word bin) |
| `cs_model.py` | **Update 2.** Utterance records with the same labels as the loader; word-by-word encoding (no subword spans two words); causal dual-head model (`DualHeadCS`); multitask loss with `ignore_index=-1` (`MultitaskLoss`); causal check (`check_causal`). **Final:** decoder-only backbones pre-trained left to right (XGLM etc., loaded unchanged, always in fp32); a second causal check with the future tokens randomized (`check_future`); duration class weights in `MultitaskLoss` |
| `train_cs.py` | **Update 2.** Training and evaluation: causal check before training, validation every N steps, best checkpoint by mean validation F1, per-pair thresholds tuned on validation, test metrics per pair |
| `test_phase2.py` | **Update 2, extended for the Final.** 17 unit tests on a tiny random BERT (CPU, seconds): causal mask in both modes plus a bidirectional negative control, `ignore_index`, batch without switches, gradient flow from both heads, step-0 loss, label placement; Final additions: switch-type scoring, duration statistics never invent zeros, prefix-only segmentation ignores the future, word input units, fast threshold search equals brute force, duration class weights, a tiny XGLM decoder passes both causal checks, the future-randomization check catches a bidirectional model, gradient checkpointing gives the same gradients |
| `plot_phase2.py` | **Update 2.** Per-pair F1 bar chart and convergence curves from `runs/` |
| `streaming_demo.py` | **Final.** Streaming simulation: after each word the model (fed only x₁…xₜ) prints the Next-Token Switch Probability and the Anticipated Duration. Word boundaries (`--input`): `words` = given by the input (`\|` or spaces; default), `stream` = segment only the text seen so far, character by character, `full` = whole text as in training. `--verify` checks against one causal pass, `--labels` shows what actually followed |
| `audit_leakage.py` | **Final.** End-to-end leakage audit from raw text to prediction: changes everything after xₜ (another utterance's tail, or a sentence end right after xₜ) and reports per pair how often the input tokens up to xₜ change and how often the prediction at xₜ changes, for training-style (whole text) and streaming segmentation. `--bidirectional` is the negative control |
| `analyze_errors.py` | **Final.** Qualitative analysis from `preds_test.csv.gz`: hits, false alarms (at a sentence boundary / switch one or two words later / just after a switch / other) and misses (inter- vs intra-sentential, span length), with examples |
| `final_analysis.py` | **Final.** From `preds_test.csv.gz` of several runs: bootstrap 95% intervals over source rows (resampled within each pair) for mean F1, σ (SD of F1 across pairs) and duration accuracy; paired differences between runs; duration recall per length bin and the bin confusion → `results/final_analysis.json` |
| `prefix_seg_eval.py` | **Final.** Test-time prefix-only segmentation for the four whole-utterance segmenters (Chinese, Cantonese, Japanese, Vietnamese): every test position is re-segmented from the text up to xₜ alone and the model is re-run where the words differ → `results/prefix_seg_eval.json` |
| `make_gold_sheet.py`, `gold_eval.py` | **Final.** Label check for Chinese–English and Cantonese–English: a 200-word annotation sheet from the test split (written under `data/`, git-ignored, as it quotes dataset text) and its scores (counts and Wilson intervals only) → `results/gold_eval.json` |
| `split_manifest.json` | The split used for all results (one code per CSV row; no dataset text) |
| `results/loader_stats.json` | Positions, switch rate and duration bins per pair and split |
| `results/loader_baseline_results.json` | Baseline scores per pair |
| `runs/<experiment>/` | **Update 2.** One folder per training run: `args.json` (all settings), `log.jsonl` (train losses every 50 steps, validation every 2,000 steps, test), `results.json` (per-pair test metrics), `results.md` (table); Final runs also `preds_test.csv.gz` (ids and model outputs, no dataset text) and, for the main run, `error_analysis.json` |
| `results/final_analysis.json` | **Final.** Bootstrap intervals and paired comparisons for the four Final runs |
| `results/leakage_audit.json` | **Final.** End-to-end leakage audit (see below) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # or: conda create -p ./.conda python=3.12
pip install -r requirements.txt
```

Download the SwitchLingua_text CSVs (license: see the dataset card) into `data/SwitchLingua_text/`, or point
`SWITCHLINGUA_DIR` at them. **Do not commit the CSVs or any text taken from them** (`.gitignore` excludes `data/`).
Check that every CSV matches the split manifest before running anything:

```bash
python -c "
import csv, json
m = json.load(open('split_manifest.json'))['files']
for fn, codes in m.items():
    n = sum(1 for _ in csv.DictReader(open('data/SwitchLingua_text/' + fn, encoding='utf-8-sig', newline='')))
    print(f'{fn:22} csv {n:>7}  manifest {len(codes):>7}  ', 'OK' if n == len(codes) else 'MISMATCH')
"
```

The models (`xlm-roberta-base`, `bert-base-multilingual-cased`, `PhysicsWallahAI/muril-hinglish-lid`) are downloaded
from Hugging Face on first use. On a cluster whose compute nodes have no internet, download them once on the login
node with `HF_HOME` set to a project folder, then run with `HF_HUB_OFFLINE=1`.

## Reproduce

### Update 1: data and baselines

```bash
python make_split.py --out split_manifest.json          # only to rebuild the shipped split
python streaming_loader.py --demo --tokenizer xlm-roberta-base
python streaming_loader.py --stats --out results/loader_stats.json
python run_loader_baselines.py --workers 6 --out results/loader_baseline_results.json
```

### Update 2: model

```bash
python test_phase2.py                                   # 17 tests, CPU, a few seconds

# smoke run: checks data, causal mask and the step-0 losses (ln 2, ln 3)
python train_cs.py --backbone xlm-roberta-base --out runs/smoke \
    --train-rows 50 --eval-rows 30 --max-steps 50 --eval-every 25

# experiments reported in Update 2 (full training split, two epochs, about 30 min each on one RTX Pro 6000)
F="--train-rows 100000 --eval-every 2000"
python train_cs.py --backbone xlm-roberta-base             --lam-dur 0.5            $F --out runs/xlmr_l1-0.5_full
python train_cs.py --backbone xlm-roberta-base             --lam-dur 0.5 --seed 43  $F --out runs/xlmr_l1-0.5_full_s43
python train_cs.py --backbone xlm-roberta-base             --lam-dur 1              $F --out runs/xlmr_l1-1_full
python train_cs.py --backbone xlm-roberta-base             --lam-dur 1   --seed 43  $F --out runs/xlmr_l1-1_full_s43
python train_cs.py --backbone xlm-roberta-base             --lam-dur 2              $F --out runs/xlmr_l1-2_full
python train_cs.py --backbone xlm-roberta-base             --weighting uncertainty  $F --out runs/xlmr_unc_full
python train_cs.py --backbone bert-base-multilingual-cased --lam-dur 0.5            $F --out runs/mbert_l1-0.5_full

# figures
python plot_phase2.py --runs runs/mbert_l1-0.5_full runs/xlmr_l1-0.5_full --labels mBERT XLM-R \
    --baseline results/loader_baseline_results.json --stats results/loader_stats.json --out figs
```

The first run caches segmented records under `data/cache/` (git-ignored, it contains dataset text). With all
training rows the seed does not change which rows are used, so a seed-42 cache can be copied to seed 43.
Model checkpoints (`best.pt`, about 1 GB each) are not committed.

## Segmentation and language ID

| Pairs | Segmentation | Word language ID |
|---|---|---|
| Arabic, Korean, Russian, Hindi (Devanagari utterances) | whitespace + punctuation; Korean eojeol; Latin/non-Latin script boundaries split (`presentation에서`) | Unicode script |
| Chinese, Cantonese, Japanese | jieba, PyCantonese, GiNZA bunsetsu (comparable to Korean eojeol) | Unicode script |
| Hindi (fully romanized utterances, 59.5% of rows) | whitespace + punctuation | `PhysicsWallahAI/muril-hinglish-lid` |
| Spanish, French, German, Italian, Malay, Filipino, Vietnamese, German–French | whitespace + punctuation; Vietnamese syllables merged by pyvi | wordfreq frequency comparison of the two languages (Speer, 2022) |

Numbers inherit the previous word's language. Words that switch inside a hyphen (`nag-meeting`) are split.

## No future leakage

* Labels may read the whole sentence (they are the answers); model inputs never include xₜ₊₁, in training or testing.
* Inputs stop at the end of xₜ and exclude the punctuation after it. Words are tokenized one by one, so no subword
  piece spans xₜ and xₜ₊₁.
* The causal mask is checked numerically: one padded pass over the utterance gives the same hidden states as feeding
  the prefix alone (XLM-R logits agree to within 4 × 10⁻⁵). A bidirectional encoder fails the same check. The check
  runs before every training run and in `test_phase2.py`. **Final:** a second check replaces every token after xₜ
  with a random token (same length, same padding) and requires hₜ to stay the same (≤ 10⁻⁵; 0 for XLM-R and XGLM).
  Unlike the first check it does not depend on float error between sequences of different length.
* Split: rows sharing a sentence are grouped before splitting; no sentence appears in two splits.
* The Chinese, Cantonese, Japanese and Vietnamese segmenters see the whole utterance in training and in the shipped
  test results. **Final, measured** (`prefix_seg_eval.py`): re-segmenting every test position from the prefix
  alone changes the input at 0.10–0.62% of positions and flips 5 of 381,917 switch decisions; mean F1 (0.6275),
  σ (0.0851) and duration accuracy (0.5913) are unchanged, per pair at most −0.0001.
* **Final: end-to-end audit** (`audit_leakage.py --utts 200 --modes full words`, `results/leakage_audit.json`;
  200 test utterances per pair, 46,776 positions). For every position, the text after xₜ is replaced (by another
  utterance's tail, or by a sentence end right after xₜ) and the whole pipeline is rerun from raw text.
  * The model never leaks: in no position did the prediction at xₜ change while the input tokens up to xₜ stayed
    the same (a bidirectional encoder, `--bidirectional`, changes 96–100% of them).
  * Training-style segmentation (whole utterance) lets the later text change the input up to xₜ at 0.14% of
    positions (tail replaced) and 0.09% (sentence end inserted), always together with the prediction: Cantonese
    0.63%, Japanese 0.43%, Chinese 0.21%, Vietnamese 0.84% / 0.15%, and German–English 0.06% (2 positions: a
    hyphenated compound such as `nag-meeting` is split only if its two halves differ in language, which depends
    on the half after the hyphen); 0 in the other ten pairs. This measures a different change from the
    prefix-only measurement above (later text replaced, not prefix vs. whole-utterance segmentation), so the
    numbers are not directly comparable.
  * The demo's default input (`--input words`, words given by the input) gives 0 in all pairs, and its words
    are the training words in 100% of cases when the input follows the training segmentation.

## Model (Update 2)

A shared encoder (XLM-R base or mBERT base) runs with a causal attention mask (`is_decoder=True`; a hand-built
`[B, 1, L, L]` mask is also implemented). The hidden state hₜ at the last subword of xₜ feeds two linear heads:
switch (2 classes) and duration (3 classes). The loss is `L = λ₁·L_sw + λ₂·L_dur`, both cross-entropy with
`ignore_index=-1`: non-final subwords, BOS and padding are ignored by both heads, and the duration head is also
ignored wherever no switch follows, so it learns only at true switches (7–26% of words). A batch without switches
gives `L_dur = 0` instead of NaN. Training: AdamW, learning rate 2e-5 (encoder) and 1e-4 (heads), 6% warm-up,
linear decay, batch 16 utterances, bf16 on GPU (the Final runs used fp32 on a T4, `--no-bf16`).

**Final: a natively causal decoder.** A decoder-only backbone pre-trained left to right (`facebook/xglm-564M`,
trained on the same CC100 family of data as XLM-R) is loaded unchanged: it is causal by construction and passes
both causal checks. Every backbone is loaded in fp32 (XGLM's checkpoint is stored in fp16); on a T4 the XGLM run
uses fp16 mixed precision with loss scaling (`--fp16`) and gradient checkpointing (`--grad-checkpointing`).

## Results

Test split, mean of 15 pairs, thresholds tuned per pair on validation. Duration is scored at true switches
(bal. = mean recall of the three bins). Details per pair in `runs/*/results.md`.

### Final: results (Kaggle T4, fp32)

95% bootstrap intervals over source rows (`results/final_analysis.json`). σ = SD of F1 across the 15 pairs.
Joint = share of true switches anticipated *and* given the right length bin.

| Run | Switch F1 | σ | Duration acc. | Duration bal. | Joint |
|---|---:|---:|---:|---:|---:|
| Naive baseline (current word) | 0.426 | 0.102 | 0.511 | 0.454 | – |
| XLM-R, duration head only (`xlmr_dur_only`) | – | – | 0.583 [0.580, 0.586] | 0.530 | – |
| mBERT, λ₂ = 0.5, seed 42 (`mbert_l1-0.5_final`) | 0.615 [0.612, 0.618] | 0.087 [0.085, 0.090] | 0.586 [0.583, 0.590] | 0.535 | 0.377 |
| mBERT, λ₂ = 0.5, seed 43 (`mbert_l1-0.5_final_s43`) | 0.615 [0.612, 0.618] | 0.088 [0.086, 0.091] | 0.587 [0.584, 0.590] | 0.534 | 0.379 |
| XLM-R, λ₂ = 0.5, class-weighted duration loss (`xlmr_l1-0.5_durw`) | 0.628 [0.625, 0.630] | 0.085 [0.083, 0.087] | 0.572 [0.569, 0.576] | 0.549 | 0.380 |
| XLM-R, λ₂ = 0.5 (`xlmr_l1-0.5_final`, encoder with a causal mask) | 0.627 [0.625, 0.630] | 0.085 [0.083, 0.088] | 0.591 [0.588, 0.595] | 0.540 | 0.387 |
| **XGLM-564M, λ₂ = 0.5 (`xglm_l1-0.5_final`, decoder pre-trained left to right)** | **0.646** [0.644, 0.649] | **0.083** [0.081, 0.085] | **0.599** [0.596, 0.603] | **0.550** | **0.402** |

* **Reproducible.** On a different GPU and precision, XLM-R is within 0.001 F1 of its Update 2 run (every pair
  within 0.005) and mBERT seed 42 within 0.002. The two mBERT seeds differ by 0.0001 F1 (paired CI −0.001 to 0.001).
* **Natively causal decoder.** XGLM beats XLM-R by 0.019 F1 (paired CI 0.017–0.020; 14 of 15 pairs, all but
  Filipino) and 0.008 duration accuracy (CI 0.006–0.010), and has the lowest σ (0.002 below XLM-R, CI 0.001–0.004;
  0.004 below mBERT). It gains most on Romance, Arabic and Chinese pairs (about +0.03) and least on Hindi, Cantonese
  and Filipino. XGLM is about twice the size of XLM-R base, so pre-training direction and size are confounded.
* **XLM-R vs mBERT.** XLM-R is ahead by 0.013 F1 (paired CI 0.011–0.014) against both seeds, on all 15 pairs;
  σ is 0.002–0.003 lower (CI excludes 0). The two encoders rank the pairs almost identically (Spearman ρ = 0.98),
  so the remaining spread comes from the pairs: Korean and Japanese ≈ 0.8, Cantonese and Malay ≈ 0.53.
* **Multitask learning helps duration**, slightly: +0.008 accuracy over the duration-only model (paired CI
  0.006–0.010), better on all 15 pairs. Both under-predict 3–6-word spans (recall 0.30; predicted for 14% of
  switches, true share 24%).
* **Class-weighted duration loss** (`--dur-class-weight balanced`): 3–6-word recall rises from 0.30 to 0.47
  (predicted for 28% of switches) and 7+ from 0.62 to 0.66, but 1–2 falls from 0.69 to 0.52, so accuracy drops by
  0.019 (paired CI 0.017–0.022) while balanced accuracy rises by 0.010; switch F1 is unchanged (paired CI −0.001 to
  0.001). The loss moves errors between bins rather than adding information; the main model stays unweighted.
* **Switch types** (main model, recall of actual switches): inter-sentential 0.84, intra-sentential 0.59
  (macro 0.72). By SwitchLingua's `cs_type`: intersentential 0.74, extra-sentential / tag 0.71, intrasentential
  0.56.
* **Errors** (1.24M test positions, 10.8% switches; the model flags 12.2%): 90,192 hits (recall 0.674),
  61,978 false alarms (5.6% of non-switch positions; precision 0.593), 43,702 misses. 40% of false alarms fire
  one or two words before a real switch; 91% of misses are intra-sentential, half of them 1–2-word insertions.

### Final: label check (Chinese–English, Cantonese–English)

200 test words (`results/gold_eval.json`): per pair 50 positions labelled as a switch, 30 random words and 20 words
where script-based language ID is most likely wrong. Annotated by an LLM (Claude); 24 rows (every row judged wrong
or with a wrong word boundary, plus 15 random agreements) were reviewed by a team member, with no disagreement.
Rules: Latin-script proper nouns (Xiaomi, SpaceX, Elon Musk) and numbers are *ambiguous*; common abbreviations
(CEO, AI, QR, NTD) count as English.

| Sample | n | Right | Ambiguous | Wrong | Accuracy without ambiguous [95% CI] | Word boundary right |
|---|---:|---:|---:|---:|---:|---:|
| switch positions | 100 | 77 | 22 | 1 | 0.987 [0.931, 0.998] | 0.94 |
| random words | 60 | 58 | 2 | 0 | 1.000 [0.938, 1.000] | 0.97 |
| likely errors | 40 | 37 | 3 | 0 | 1.000 [0.906, 1.000] | 1.00 |

* Word language labels are reliable for the two Chinese pairs (one error: the B of B型血 taken for English).
* 22% of the switch labels are switches into a Latin-script proper noun (15 of 50 for Cantonese), which is a
  question of definition rather than a labelling error, and is hard to anticipate from the prefix.
* Word boundaries are wrong for about 6% of the checked words, mostly Cantonese (驚人 split as 驚 / 人).

### Update 2: models (full training split)

| Run | Switch F1 | SD across pairs | Duration acc. | Duration bal. |
|---|---:|---:|---:|---:|
| Naive baseline (current word) | 0.426 | 0.102 | 0.511 | 0.454 |
| mBERT, λ₂ = 0.5 | 0.614 | 0.087 | 0.587 | 0.535 |
| **XLM-R, λ₂ = 0.5** | **0.628** | **0.085** | **0.592** | **0.540** |

XLM-R is ahead of mBERT on all 15 pairs (+0.007 to +0.030). Every pair improves over the naive baseline.

### Update 2: loss weighting (XLM-R, λ₁ = 1)

| λ₂ (seed) | Switch F1 | SD | Duration acc. | Duration bal. |
|---|---:|---:|---:|---:|
| learned, uncertainty weighting (42) | 0.630 | 0.084 | 0.591 | 0.540 |
| 0.5 (42) | 0.628 | 0.085 | 0.592 | 0.540 |
| 0.5 (43) | 0.627 | 0.085 | 0.591 | 0.541 |
| 1 (42) | 0.617 | 0.088 | 0.591 | 0.540 |
| 1 (43) | 0.617 | 0.087 | 0.590 | 0.539 |
| 2 (42) | 0.602 | 0.090 | 0.588 | 0.536 |

Lowering the duration weight raises switch F1 while duration accuracy stays within 0.588–0.592; uncertainty
weighting settles at a duration-to-switch weight ratio of about 0.26. The two seeds of a setting differ by at most
0.001.

### Final: what was added and how it was run

What `train_cs.py` adds for the Final:

* **Switch types** (`switch_types` in `results.json`, tables in `results.md`). Main grouping, per position: xₜ₊₁
  starts a new sentence → inter-sentential, otherwise intra-sentential; every labelled position belongs to a
  group, switches and non-switches alike. Supplementary grouping: SwitchLingua's row-level `cs_type` (the type the
  generator was asked for). Per group, mean over pairs at each pair's validation threshold: **switch recall**
  (share of actual switches anticipated; the main "accuracy across switch types"), binary accuracy (TP+TN)/N
  (dominated by non-switches, reported for completeness), F1, duration accuracy; macro = mean over the groups.
* **Duration** is scored at true switches with a known span length. A pair without such a switch is skipped and
  listed (`duration_skipped_pairs`), never counted as 0; `*_micro` pools all switches; balanced accuracy averages
  only the bins that occur (bin counts are reported). **Joint hit rate** = share of true switches that are
  anticipated *and* get the right length bin (what a live system delivers).
* **Duration ablation.** `--lam-sw 0` trains the duration head alone and selects its checkpoint by validation
  duration accuracy. `--dur-best` makes a multitask run keep a second checkpoint selected the same way
  (`best_dur.pt` → `results_dur_best.json`), so both sides of the comparison use the same selection rule; the
  main results and the demo still use `best.pt` (selected by switch F1).
* `--save-preds` writes `preds_test.csv.gz` (ids and model outputs, no dataset text); `--eval-only` re-tests
  `best.pt` (and `best_dur.pt` if present) without training; `--device auto|cuda|mps|cpu`.
* Record caches are versioned (`*_v2.pkl`) and are rebuilt once.
* `--dur-class-weight balanced` weights each duration bin by n / (3 n_c), counted at the training switches, so the
  under-predicted 3–6 word bin counts as much as the 1–2 bin (weights saved to `dur_class_weight.json`).
* `--fp16`: fp16 mixed precision with loss scaling, for GPUs without bf16; any `--backbone` that is a decoder-only
  model (XGLM, GPT-2, BLOOM, Qwen2, Llama, …) is used as a natively causal backbone.
* `--grad-checkpointing` recomputes backbone activations in the backward pass: same gradients (tested), much less
  memory, ~20% slower; the XGLM run needs it on a 16 GB T4.

#### Final runs

Run on Kaggle (one T4 per run, fp32 because the T4 has no native bf16; about 3 h per run). The settings are
those of Update 2:

```bash
F="--train-rows 100000 --eval-every 2000 --save-preds --no-bf16"     # drop --no-bf16 on a GPU with bf16
python train_cs.py --backbone xlm-roberta-base             --lam-dur 0.5 --dur-best $F --out runs/xlmr_l1-0.5_final
python train_cs.py --backbone xlm-roberta-base             --lam-sw 0 --lam-dur 1   $F --out runs/xlmr_dur_only
python train_cs.py --backbone bert-base-multilingual-cased --lam-dur 0.5            $F --out runs/mbert_l1-0.5_final
python train_cs.py --backbone bert-base-multilingual-cased --lam-dur 0.5 --seed 43  $F --out runs/mbert_l1-0.5_final_s43

python train_cs.py --backbone xlm-roberta-base --lam-dur 0.5 --dur-class-weight balanced --dur-best $F --out runs/xlmr_l1-0.5_durw

# natively causal decoder (about 5 h on a T4)
python train_cs.py --backbone facebook/xglm-564M --lam-dur 0.5 --train-rows 100000 --eval-every 2000 --save-preds \
    --fp16 --grad-checkpointing --out runs/xglm_l1-0.5_final
```

Each run first passes the causal check (`"event": "causal_check"`, `"passed": true` in `log.jsonl`); validation F1
starts near 0.19 (the always-switch level) and rises. Checkpoints (`best.pt`, `best_dur.pt`, about 1 GB each)
are not committed; the demo and `--eval-only` need `runs/xlmr_l1-0.5_final/best.pt`.

#### Analysis after the runs

```bash
python final_analysis.py \
    --runs runs/xlmr_l1-0.5_final runs/mbert_l1-0.5_final runs/mbert_l1-0.5_final_s43 runs/xlmr_dur_only \
           runs/xlmr_l1-0.5_durw runs/xglm_l1-0.5_final \
    --labels XLM-R mBERT mBERT-s43 dur-only durw XGLM \
    --compare XLM-R:mBERT:f1 XLM-R:mBERT:sd XLM-R:mBERT:dur_acc XLM-R:mBERT-s43:f1 XLM-R:mBERT-s43:sd \
              mBERT:mBERT-s43:f1 mBERT:mBERT-s43:sd XLM-R:dur-only:dur_acc XLM-R:durw:f1 XLM-R:durw:sd \
              XLM-R:durw:dur_acc XGLM:XLM-R:f1 XGLM:XLM-R:sd XGLM:XLM-R:dur_acc XGLM:mBERT:f1 XGLM:mBERT:sd \
    --out results/final_analysis.json
python analyze_errors.py --run runs/xlmr_l1-0.5_final --examples 5 --examples-out data/examples_xlmr.txt
python streaming_demo.py --run runs/xlmr_l1-0.5_final --pair "Spanish–English" --labels --verify \
    --text "Ayer fui al mall con mi hermana and we bought new shoes para la fiesta."
python audit_leakage.py --run runs/xlmr_l1-0.5_final --utts 30 --modes words --out results/leakage_audit_xlmr.json
python audit_leakage.py --utts 200 --modes full words --out results/leakage_audit.json   # shipped audit (no checkpoint)
python prefix_seg_eval.py --run runs/xlmr_l1-0.5_final --out results/prefix_seg_eval.json
python plot_phase2.py --runs runs/mbert_l1-0.5_final runs/xlmr_l1-0.5_final runs/xglm_l1-0.5_final \
    --labels mBERT XLM-R XGLM --baseline results/loader_baseline_results.json --out figs   # paper Figure 3
python make_gold_sheet.py --out data/gold/gold_sheet.csv      # annotate, then:
python gold_eval.py --sheet data/gold/gold_sheet.csv --out results/gold_eval.json
```

### Update 1 baselines

Switch-class (anticipatory) F1 on the test split (20% of each pair, 65K–110K word positions per pair).
Thresholds are tuned on each pair's validation split. Gain = Naive − Always switch. Always stay scores 0 on every pair.

| Pair | Switch rate | Always switch | Current LID | Naive (current word) | Gain |
|---|---:|---:|---:|---:|---:|
| Korean–English | 10.7% | .194 | .250 | **.675** | +.481 |
| Japanese–English | 10.6% | .192 | .283 | **.524** | +.332 |
| German–English | 7.5% | .140 | .172 | **.417** | +.278 |
| German–French | 7.6% | .141 | .175 | **.417** | +.277 |
| French–English | 7.1% | .132 | .163 | **.370** | +.238 |
| Chinese–English | 7.4% | .138 | .167 | **.369** | +.231 |
| Italian–English | 7.1% | .133 | .162 | **.347** | +.214 |
| Arabic–English | 9.1% | .166 | .217 | **.381** | +.214 |
| Hindi–English | 25.8% | .410 | .410 | **.624** | +.213 |
| Spanish–English | 7.7% | .143 | .162 | **.353** | +.210 |
| Filipino–English | 18.2% | .308 | .308 | **.491** | +.183 |
| Vietnamese–English | 9.2% | .169 | .175 | **.349** | +.180 |
| Russian–English | 9.3% | .171 | .200 | **.348** | +.178 |
| Cantonese–English | 10.3% | .187 | .192 | **.364** | +.177 |
| Malay–English | 11.9% | .212 | .212 | **.361** | +.149 |
| **Mean (SD), 15 pairs** | | | .216 (.068) | **.426** (.102) | |

Inputs stop at xₜ and exclude the punctuation after it. In SwitchLingua a sentence-final mark is followed by a switch
51–93% of the time (above 80% in 13 of the 15 pairs), so results that include punctuation are much higher and not comparable.

## Limitations

* Word language IDs are automatic. Only Chinese–English and Cantonese–English were checked (200 words, LLM-annotated,
  24 rows reviewed by a person); Hindi and Filipino, the pairs with the weakest labels, were not.
* Only exact duplicates are removed; near-duplicate utterances may still cross splits.
* SwitchLingua is generated by GPT-4o; results may not carry over to natural conversation.
* Most settings have one seed; the main ones (XLM-R λ₂ = 0.5 in Update 2, mBERT in the Final) have two, which
  differ by at most 0.001 F1.
* XLM-R and mBERT are pre-trained bidirectionally and only fine-tuned with a causal mask. The natively causal
  decoder (XGLM) is one run with one seed and twice the size of XLM-R base.

## Tools and data

SwitchLingua (Xie et al., 2025); wordfreq (Speer, 2022, doi:10.5281/zenodo.7199437); MuRIL Hinglish LID
(`PhysicsWallahAI/muril-hinglish-lid`); jieba; PyCantonese; GiNZA; pyvi.
