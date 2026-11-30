"""Test-time prefix-only segmentation for the pairs whose segmenter reads the whole utterance (Chinese, Cantonese,
Japanese, Vietnamese).

Training and the shipped test results segment each utterance as a whole, so the segmenter may use text after x_t
when it places the boundaries of x_1..x_t. Here every test position t is re-segmented from the prefix alone: the
text up to the end of x_t is segmented on its own and the model gets those words. The position (the character
boundary after x_t) and its labels are unchanged, since labels may read the whole sentence. Where the prefix gives
the same words as the whole utterance, the input and so the prediction are identical; only the positions where
the words differ are re-run. Mean F1, sigma and duration accuracy are then recomputed over all 15 pairs, with the
other pairs unchanged.

  python prefix_seg_eval.py --run runs/xlmr_l1-0.5_final --out results/prefix_seg_eval.json

Needs the run's best.pt and the SwitchLingua CSVs (prints numbers only; no dataset text is written).
"""
import argparse, csv, gzip, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from cs_model import FILE_OF, DualHeadCS, WordEncoder, collate, utterance_records
from streaming_loader import DEFAULT_DATA_DIR, PAIRS, tokenize

PAIRS_WHOLE = ['Chinese–English', 'Cantonese–English', 'Japanese–English', 'Vietnamese–English']


def f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def changed_positions(rec, pair, data_dir):
    """[(t, prefix chunks)] for every labelled position t whose prefix segmentation differs from the whole-utterance
    words x_1..x_t."""
    lang, _, method = PAIRS[FILE_OF[pair]]
    ends, e = [], 0
    for c in rec['chunks']:
        e += len(c)
        ends.append(e)
    text = ''.join(rec['chunks'])
    full = [((ends[i - 1] if i else 0), ends[i]) for i in range(len(ends))]  # chunk spans (word + text before it)
    out = []
    for t, y in enumerate(rec['y_sw']):
        if y < 0:
            continue
        spans = tokenize(text[:ends[t]], lang, 'word', pair, method, data_dir)
        if not spans:
            continue
        chunk_spans = [((spans[i - 1][1] if i else 0), spans[i][1]) for i in range(len(spans))]
        chunk_spans[-1] = (chunk_spans[-1][0], ends[t])          # the position is the boundary after x_t
        if chunk_spans != full[:t + 1]:
            out.append((t, [text[a:b] for a, b in chunk_spans]))
    return out


@torch.no_grad()
def predict(model, enc, pad_id, items, device, bs=64):
    """items: [(chunks)] -> [(p_sw, dur_pred)] at the last word."""
    res = []
    for i in range(0, len(items), bs):
        recs = [enc(dict(pair=p, chunks=c, y_sw=[0] * len(c), y_dur=[-1] * len(c))) for p, c in items[i:i + bs]]
        b = collate(recs, pad_id)
        sw, dur = model(b['input_ids'].to(device), b['attention_mask'].to(device))
        for j, r in enumerate(recs):
            k = r['label_pos'][-1]
            res.append((float(torch.softmax(sw[j, k].float(), -1)[1]), int(dur[j, k].argmax())))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument('--pairs', nargs='*', default=PAIRS_WHOLE)
    ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    args = json.loads((a.run / 'args.json').read_text())
    res = json.loads((a.run / 'results.json').read_text())
    thr = {p: v['threshold'] for p, v in res['pair_results'].items()}
    device = torch.device(a.device)
    tok = AutoTokenizer.from_pretrained(args['backbone'])
    enc = WordEncoder(tok, int(args['max_len']))
    model = DualHeadCS(args['backbone'], causal_mode=args['causal_mode']).to(device).eval()
    model.load_state_dict(torch.load(a.run / 'best.pt', map_location=device))

    # stored test predictions: per position key (pair, row, utt, word) -> [y_sw, y_dur, pred_sw, dur_pred]
    preds = {}
    with gzip.open(a.run / 'preds_test.csv.gz', 'rt', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            preds[(r['pair'], int(r['row']), int(r['utt']), int(r['word']))] = \
                [int(r['y_sw']), int(r['y_dur']), int(r['pred_sw']), int(r['dur_pred'])]

    report = {'run': str(a.run), 'pairs': {}}
    new = {k: list(v) for k, v in preds.items()}
    for pair in a.pairs:
        recs = utterance_records(FILE_OF[pair], 'test', a.data_dir)
        keys, items = [], []
        for rec in recs:
            for t, chunks in changed_positions(rec, pair, a.data_dir):
                key = (pair, rec['row'], rec['utt'], t)
                if key in preds:                                   # skips positions truncated at max_len
                    keys.append(key)
                    items.append((pair, chunks))
        out = predict(model, enc, tok.pad_token_id, items, device)
        flips_sw = flips_dur = 0
        for key, (p, d) in zip(keys, out):
            ps = int(p >= thr[pair])
            flips_sw += ps != preds[key][2]
            flips_dur += d != preds[key][3]
            new[key][2], new[key][3] = ps, d
        n_pair = sum(1 for k in preds if k[0] == pair)
        report['pairs'][pair] = dict(positions=n_pair, changed_inputs=len(keys),
                                     changed_inputs_rate=round(len(keys) / n_pair, 5),
                                     switch_decision_flipped=flips_sw, duration_bin_changed=flips_dur)
        print(pair, report['pairs'][pair], flush=True)

    def summary(tab):
        c = defaultdict(lambda: np.zeros(5))
        for (pair, *_), (y, yd, ps, dp) in tab.items():
            c[pair] += [y and ps, (not y) and ps, y and not ps, y and yd >= 0, y and yd >= 0 and dp == yd]
        F = {p: f1(*v[:3]) for p, v in c.items()}
        D = {p: v[4] / max(v[3], 1) for p, v in c.items()}
        return dict(f1_mean=round(float(np.mean(list(F.values()))), 4), sd_f1=round(float(np.std(list(F.values()))), 4),
                    dur_acc_mean=round(float(np.mean(list(D.values()))), 4),
                    f1_per_pair={p: round(F[p], 4) for p in a.pairs})
    report['whole_utterance_segmentation'] = summary(preds)
    report['prefix_only_segmentation'] = summary(new)
    print(json.dumps({k: report[k] for k in ('whole_utterance_segmentation', 'prefix_only_segmentation')}, indent=1,
                     ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
