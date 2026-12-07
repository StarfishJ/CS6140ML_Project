"""Final analysis from preds_test.csv.gz (ids and model outputs only; no dataset text needed).

* Bootstrap 95% intervals over source rows (resampled within each pair, so every pair keeps its size) for the mean
  Anticipatory F1, sigma_universality (SD of F1 across pairs) and mean duration accuracy. Switch decisions use the
  stored pred_sw (each pair's validation threshold), so nothing is re-tuned on the test split.
* Paired comparisons: the same resampled rows are used for every run, so differences are paired.
* Duration per length bin (recall of bins 1-2 / 3-6 / 7+ at true switches, mean over pairs) and the bin confusion.

Usage:
  python final_analysis.py --runs runs/xlmr_l1-0.5_final runs/xlmr_dur_only --labels XLM-R dur-only \
      --compare "XLM-R:dur-only:dur_acc" --out results/final_analysis.json
"""
import argparse, csv, gzip, json
from collections import defaultdict
from pathlib import Path

import numpy as np

BINS = ['1-2', '3-6', '7+']


def load(run):
    """Per pair: per source row, counts [tp, fp, fn, dur_n, dur_correct]; plus bin confusion per pair."""
    rows = defaultdict(lambda: defaultdict(lambda: np.zeros(5, np.int64)))
    conf = defaultdict(lambda: np.zeros((3, 3), np.int64))
    with gzip.open(Path(run) / 'preds_test.csv.gz', 'rt', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            y, p = int(r['y_sw']), int(r['pred_sw'])
            c = rows[r['pair']][r['row']]
            c[0] += y and p; c[1] += (not y) and p; c[2] += y and not p
            yd = int(r['y_dur'])
            if y and yd >= 0:
                dp = int(r['dur_pred'])
                c[3] += 1; c[4] += dp == yd
                conf[r['pair']][yd, dp] += 1
    return rows, conf


def f1(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def stats(per_pair_counts):
    """per_pair_counts: [P, ..., 5] summed counts -> mean F1, SD F1 (ddof=0, as in train_cs.py), mean dur acc."""
    F = f1(per_pair_counts)
    acc = per_pair_counts[..., 4] / np.maximum(per_pair_counts[..., 3], 1)
    return F.mean(0), F.std(0), acc.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+')
    ap.add_argument('--compare', nargs='*', default=[], help='A:B:metric with metric in f1, sd, dur_acc')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    labels = a.labels or [Path(r).name for r in a.runs]
    data = {lab: load(run) for lab, run in zip(labels, a.runs)}

    pairs = sorted(next(iter(data.values()))[0])
    for lab, (rows, _) in data.items():
        assert sorted(rows) == pairs, f'{lab}: different pairs'
    # one row order per pair shared by all runs (paired bootstrap)
    keys = {p: sorted(next(iter(data.values()))[0][p]) for p in pairs}
    mats = {}
    for lab, (rows, _) in data.items():
        for p in pairs:
            assert set(rows[p]) == set(keys[p]), f'{lab}/{p}: different source rows'
        mats[lab] = [np.stack([rows[p][k] for k in keys[p]]) for p in pairs]   # P x [rows_p, 5]

    rng = np.random.default_rng(a.seed)
    idx = [rng.integers(0, len(keys[p]), size=(a.boot, len(keys[p]))) for p in pairs]
    out = {'runs': dict(zip(labels, a.runs)), 'bootstrap': a.boot, 'unit': 'source row, resampled within pair',
           'pairs': len(pairs), 'models': {}, 'comparisons': {}}
    boot = {}
    for lab in labels:
        point = np.stack([m.sum(0) for m in mats[lab]])                         # [P, 5]
        bs = np.stack([m[i].sum(1) for m, i in zip(mats[lab], idx)])            # [P, B, 5]
        pm, ps, pa = stats(point)
        bm, bsd, ba = stats(bs)
        boot[lab] = {'f1': bm, 'sd': bsd, 'dur_acc': ba}
        ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        conf = sum(data[lab][1][p] for p in pairs)
        per_pair_rec = np.stack([np.diag(data[lab][1][p]) / np.maximum(data[lab][1][p].sum(1), 1) for p in pairs])
        out['models'][lab] = {
            'f1_mean': round(float(pm), 4), 'f1_mean_ci95': ci(bm),
            'sd_f1': round(float(ps), 4), 'sd_f1_ci95': ci(bsd),
            'dur_acc_mean': round(float(pa), 4), 'dur_acc_ci95': ci(ba),
            'dur_bin_recall_mean_over_pairs': dict(zip(BINS, np.round(per_pair_rec.mean(0), 4).tolist())),
            'dur_bin_confusion_pooled': {'rows=true, cols=pred, bins': BINS, 'matrix': conf.tolist()},
            'dur_pred_share_pooled': dict(zip(BINS, np.round(conf.sum(0) / conf.sum(), 4).tolist())),
        }
    for spec in a.compare:
        A, B, met = spec.split(':')
        d = boot[A][met] - boot[B][met]
        pa_ = out['models'][A]; pb_ = out['models'][B]
        key = {'f1': 'f1_mean', 'sd': 'sd_f1', 'dur_acc': 'dur_acc_mean'}[met]
        out['comparisons'][spec] = {'diff': round(pa_[key] - pb_[key], 4),
                                    'diff_ci95': [round(float(np.percentile(d, 2.5)), 4),
                                                  round(float(np.percentile(d, 97.5)), 4)],
                                    'share_of_resamples_A_better': round(float((d > 0).mean()), 4)}
        if met in ('f1', 'dur_acc'):
            per = []
            for i, p in enumerate(pairs):
                ca, cb = mats[A][i].sum(0), mats[B][i].sum(0)
                va = f1(ca) if met == 'f1' else ca[4] / max(ca[3], 1)
                vb = f1(cb) if met == 'f1' else cb[4] / max(cb[3], 1)
                per.append(float(va - vb))
            out['comparisons'][spec]['pairs_A_better'] = int(sum(x > 0 for x in per))
            out['comparisons'][spec]['per_pair_diff'] = dict(zip(pairs, np.round(per, 4).tolist()))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
