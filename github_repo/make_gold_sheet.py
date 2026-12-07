"""Annotation sheet for a small hand-checked label sample (Chinese–English and Cantonese–English, test split).

Per pair, three kinds of items (fixed seed):
  switch  positions labelled as a switch (y_sw = 1): is there really a language change between x_t and x_t+1?
  random  words drawn from all labelled positions: is the automatic word language right? is the word boundary right?
  risky   words where script-based language ID is most likely wrong: short Latin words (<= 3 letters, e.g.
          romanized particles), words with digits or no letters (they inherit the previous word's language), and
          capitalized Latin words (names).
The sheet quotes dataset text, so it is written under data/ (git-ignored) and must not be committed; fill the
'answer' columns and run gold_eval.py, which writes numbers only.

  python make_gold_sheet.py --out data/gold/gold_sheet.csv            # default: 50 switch + 30 random + 20 risky
"""
import argparse, csv, random
from pathlib import Path

from cs_model import FILE_OF
from streaming_loader import (DEFAULT_DATA_DIR, PAIRS, SPLIT_NAMES, row_splits, sentence_starts, targets, tokenize,
                              utterances)
from word_lid import lid_sequence

LANG_NAME = {'en': 'English', 'Chinese': 'Chinese', 'Cantonese': 'Cantonese', None: 'none (no letters)'}


def positions(pair, data_dir):
    """Every word of every test utterance: (row, utt, t, words, lids, y_sw at t)."""
    fn = FILE_OF[pair]
    lang, _, method = PAIRS[fn]
    codes = row_splits(fn)
    test = {i for i, c in enumerate(codes) if SPLIT_NAMES.get(c) == 'test'}
    csv.field_size_limit(10 ** 9)
    with open(Path(data_dir) / fn, encoding='utf-8-sig', newline='') as f:
        for row_id, row in enumerate(csv.DictReader(f)):
            if row_id not in test:
                continue
            for u, text in enumerate(utterances(row['data_generation_result'])):
                spans = tokenize(text, lang, 'word', pair, method, data_dir)
                if len(spans) < 2:
                    continue
                words = [text[a:b] for a, b in spans]
                lids = lid_sequence(words, lang, pair, method, data_dir, sentence_starts(text, spans))
                for t in range(len(words)):
                    y = targets(lids, t) if t < len(words) - 1 else None
                    yield row_id, u, t, words, lids, (y[0] if y else -1)


def risky(w):
    latin = [c for c in w if c.isascii() and c.isalpha()]
    return (not any(c.isalpha() for c in w)) or any(c.isdigit() for c in w) or \
        (latin and len(w) <= 3 and len(latin) == len(w)) or (latin and w[:1].isupper() and w[1:].islower())


def context(words, t, k=8):
    return ' '.join(words[max(0, t - k):t] + [f'【{words[t]}】'] + words[t + 1:t + 1 + k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='+', default=['Chinese–English', 'Cantonese–English'])
    ap.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument('--n', nargs=3, type=int, default=[50, 30, 20], metavar=('SWITCH', 'RANDOM', 'RISKY'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, default=Path('data/gold/gold_sheet.csv'))
    a = ap.parse_args()
    lang_of = {p: PAIRS[FILE_OF[p]][0] for p in a.pairs}
    items = []
    for pair in a.pairs:
        sw, allw, rk = [], [], []
        for row, u, t, words, lids, y in positions(pair, a.data_dir):
            key = (row, u, t, words, lids)
            allw.append(key)
            if y == 1:
                sw.append(key)
            if risky(words[t]):
                rk.append(key)
        rng = random.Random(f'{a.seed}:{pair}')
        chosen = set()
        for kind, pool, n in (('switch', sw, a.n[0]), ('random', allw, a.n[1]), ('risky', rk, a.n[2])):
            pool = [k for k in pool if k[:3] not in chosen]
            for row, u, t, words, lids in rng.sample(pool, min(n, len(pool))):
                chosen.add((row, u, t))
                if kind == 'switch':
                    q = (f'Is there a language switch between 【{words[t]}】 ({LANG_NAME[lids[t]]}) and the next word '
                         f'"{words[t + 1]}" ({LANG_NAME[lids[t + 1]]})? Y/N')
                else:
                    q = f'Is 【{words[t]}】 {LANG_NAME[lids[t]]}? Y/N (if N, write the right language)'
                items.append(dict(pair=pair, kind=kind, row=row, utt=u, word=t, context=context(words, t),
                                  auto=LANG_NAME[lids[t]] if kind != 'switch' else
                                  f'{LANG_NAME[lids[t]]} -> {LANG_NAME[lids[t + 1]]}',
                                  question=q, answer='', correct_language='', boundary_ok='', note=''))
        print(pair, {k: sum(1 for i in items if i['pair'] == pair and i['kind'] == k)
                     for k in ('switch', 'random', 'risky')}, 'pools', len(sw), len(allw), len(rk))
    random.Random(a.seed).shuffle(items)          # annotators see the kinds mixed
    for i, it in enumerate(items, 1):
        it['id'] = i
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ['id', 'pair', 'context', 'question', 'answer', 'correct_language', 'boundary_ok', 'note',
            'kind', 'auto', 'row', 'utt', 'word']
    with open(a.out, 'w', encoding='utf-8-sig', newline='') as f:   # BOM: Excel shows the Chinese correctly
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(items)
    print('wrote', a.out, len(items), 'items')


if __name__ == '__main__':
    main()
