"""Scores the filled annotation sheet from make_gold_sheet.py (numbers only, no dataset text).

answer: Y = automatic label right, N = wrong, A = ambiguous. Rules used:
  * Latin-script proper nouns (people, brands, products, organizations: Xiaomi, SpaceX, Elon Musk) -> A: English by
    script, but whether they are a language switch is debatable;
  * numbers -> A (language-neutral; a number split at its decimal point, 7 / 6, too);
  * common Latin-script abbreviations (CEO, AI, QR, DNA, NTD) -> English, so a switch to them is Y;
  * boundary_ok judges only the word in brackets, at the granularity of the shipped segmenters.
A reviewer may overrule a row by writing Y / N / A in 'reviewer_answer' (and 'reviewer_boundary'); otherwise the
annotator's answer counts.

Per pair and kind: counts, strict accuracy (A counted as wrong), lenient accuracy (A left out), Wilson 95%
intervals. 'switch' rows estimate the precision of the switch labels, 'random' rows the word-level label accuracy
and the word-boundary accuracy; 'risky' rows are a targeted sample of likely errors, not a population estimate.

  python gold_eval.py --sheet data/gold/gold_sheet.csv --out results/gold_eval.json
"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sheet', type=Path, default=Path('data/gold/gold_sheet.csv'))
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.sheet, encoding='utf-8-sig')))
    groups = defaultdict(list)
    reviewed = sum(1 for r in rows if (r.get('reviewer_ok') or r.get('reviewer_answer') or '').strip())
    for r in rows:
        ans = (r.get('reviewer_answer') or '').strip().upper() or r['answer'].strip().upper()
        bnd = (r.get('reviewer_boundary') or '').strip().upper() or r['boundary_ok'].strip().upper()
        for key in ((r['pair'], r['kind']), ('all', r['kind'])):
            groups[key].append((ans, bnd))
    out = {'sheet_rows': len(rows), 'rows_reviewed_by_a_person': reviewed,
           'annotators': sorted({r.get('annotated_by', '') for r in rows}), 'groups': {}}
    for (pair, kind), g in sorted(groups.items()):
        n = len(g)
        y, an, nn = (sum(1 for x, _ in g if x == v) for v in ('Y', 'A', 'N'))
        bad_b = sum(1 for _, b in g if b == 'N')
        out['groups'][f'{pair} / {kind}'] = dict(
            n=n, Y=y, A=an, N=nn, strict_accuracy=round(y / n, 3), strict_ci95=wilson(y, n),
            lenient_accuracy=round(y / max(y + nn, 1), 3), lenient_ci95=wilson(y, y + nn),
            boundary_errors=bad_b, boundary_accuracy=round(1 - bad_b / n, 3), boundary_ci95=wilson(n - bad_b, n))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
