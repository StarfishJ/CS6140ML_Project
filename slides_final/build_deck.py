"""Build the Final presentation (python-pptx). Numbers come from the team repo's runs/ and results/.

Run: python build_deck.py   ->  Final_Presentation.pptx next to this file.
Values marked TBD (mBERT, still training) are drawn in red; fill MBERT below and rebuild.
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / 'github_repo'
OUT = HERE / 'Final_Presentation.pptx'

# ---- palette (from the Update 2 deck) and fonts ----
NAVY = RGBColor(0x1B, 0x22, 0x30)
BLUE = RGBColor(0x1A, 0x5F, 0xD1)
ICE = RGBColor(0xDF, 0xE8, 0xF7)
PAPER = RGBColor(0xF6, 0xF5, 0xF1)
GREY = RGBColor(0x5B, 0x64, 0x72)
LIGHT = RGBColor(0xB2, 0xB9, 0xC5)
ORANGE = RGBColor(0xE0, 0x7A, 0x1F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xD0, 0x21, 0x21)
HEAD, BODY = 'Calibri', 'Calibri'

# ---- data ----
final = json.load(open(REPO / 'runs/xlmr_l1-0.5_final/results.json'))
fa = json.load(open(REPO / 'results/final_analysis.json'))
err = json.load(open(REPO / 'runs/xlmr_l1-0.5_final/error_analysis.json'))['all']
NAIVE = {'Korean–English': .675, 'Japanese–English': .524, 'Hindi–English': .624, 'German–English': .417,
         'German–French': .417, 'Chinese–English': .369, 'French–English': .370, 'Arabic–English': .381,
         'Russian–English': .348, 'Filipino–English': .491, 'Spanish–English': .353, 'Vietnamese–English': .349,
         'Italian–English': .347, 'Cantonese–English': .364, 'Malay–English': .361}   # Update 1/2 baseline, test
_mb = REPO / 'runs/mbert_l1-0.5_final/results.json'   # final mBERT, seed 42; seed 43 shown in the slide 5 footnote
MBERT = None
if _mb.exists():
    _r = json.load(open(_mb))
    MBERT = {'f1': round(_r['summary']['f1_mean'], 3), 'sd': _r['summary']['universality_sd_f1'],
             'pairs': {p: v['switch']['f1'] for p, v in _r['pair_results'].items()}}
    _s43 = REPO / 'runs/mbert_l1-0.5_final_s43/results.json'
    if _s43.exists():
        MBERT['f1_s43'] = round(json.load(open(_s43))['summary']['f1_mean'], 3)

pr = final['pair_results']
pairs = sorted(pr, key=lambda p: -pr[p]['switch']['f1'])
xgr = json.load(open(REPO / 'runs/xglm_l1-0.5_final/results.json'))   # natively causal decoder
xgp = xgr['pair_results']
xl = fa['models']['XLM-R']; do = fa['models']['dur-only']
types = final['switch_types']['boundary']['groups']

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def box(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, name=None, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(1)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if name: s.name = name
    return s


def text(slide, x, y, w, h, runs, size=16, color=NAVY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         font=BODY, name=None, spacing=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {size,color,bold,italic,font})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing: p.space_after = Pt(spacing)
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run(); r.text = t
            f = r.font; f.name = o.get('font', font); f.size = Pt(o.get('size', size))
            f.bold = o.get('bold', bold); f.italic = o.get('italic', False)
            f.color.rgb = o.get('color', color)
    return tb


def header(slide, kicker, title):
    text(slide, 0.6, 0.38, 12, 0.3, kicker.upper(), size=12, color=BLUE, bold=True, name='Kicker')
    text(slide, 0.6, 0.68, 12.1, 0.8, title, size=32, color=NAVY, bold=True, font=HEAD, name='Title')


def footer(slide, n):
    text(slide, 0.6, 7.05, 9, 0.25, 'CS6140 · Final · Predictive multitask learning for streaming code-switching',
         size=10, color=GREY, name='Footer')
    text(slide, 12.2, 7.05, 0.55, 0.25, str(n), size=10, color=GREY, align=PP_ALIGN.RIGHT, name='Slide number')


def stat(slide, x, y, w, value, label, color=BLUE, vsize=48, tbd=False, h=1.75):
    box(slide, x, y, w, h, fill=ICE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name='Stat card')
    text(slide, x + 0.25, y + 0.15, w - 0.5, 0.85, value, size=vsize, color=RED if tbd else color, bold=True,
         font=HEAD, name='Stat value')
    text(slide, x + 0.25, y + h - 0.7, w - 0.5, 0.65, label, size=13, color=GREY, name='Stat label')


def new_tag(slide):
    """Small pill at the top right: this slide is work done since Update 2."""
    c = box(slide, 10.55, 0.3, 2.2, 0.34, fill=ORANGE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5, name='New tag')
    tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    pp = tf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = pp.add_run(); r.text = 'NEW SINCE UPDATE 2'; r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = WHITE


def badge(slide, x, y, label, fill=BLUE, d=0.5, size=16):
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL, name='Badge')
    tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = p.add_run(); r.text = label; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = WHITE
    r.font.name = HEAD


def style_chart(ch, legend=True, maxv=None, fmt='0.00', label_size=11):
    ch.font.size = Pt(12); ch.font.name = BODY; ch.font.color.rgb = GREY
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    va = ch.value_axis
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xE4, 0xE6, 0xEA)
    va.format.line.fill.background(); va.tick_labels.font.size = Pt(11); va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    va.minimum_scale = 0
    if maxv: va.maximum_scale = maxv
    ca = ch.category_axis; ca.format.line.color.rgb = LIGHT; ca.tick_labels.font.size = Pt(11)
    ca.has_major_gridlines = False
    pl = ch.plots[0]; pl.has_data_labels = True
    dl = pl.data_labels; dl.font.size = Pt(label_size); dl.number_format = fmt.replace('0.00', '.00') if False else fmt
    dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END


def color_series(ch, colors):
    for s, c in zip(ch.plots[0].series, colors):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = c


# Speaker script, one entry per slide (spoken English, about 1,200 words: ~9.5 min at 130 wpm, leaving time for
# the live demo and hand-overs within 12 min). notes() uses it in place of the per-slide drafts.
SCRIPT = {
1: """[Speaker 1 · ~20 s]
Hi everyone, we're Huanhuan, Jiaming, Yuchen and Zaixun. Our project is predictive multitask learning for streaming code-switching: while a bilingual person is typing or speaking, can a model tell that the next word will switch language, and how long the new language will last?""",
2: """[Speaker 1 · ~60 s]
Here's the task. Say someone types "I want to", and the next words are Korean. Standing on "to", the model only sees the words so far: never the next word, and never the punctuation after it.
It makes two predictions. First, the switch: will the next word be in the other language? Here, yes. Second, the duration: how long the new-language stretch will be, one to two, three to six, or seven-plus words. Here, one to two.
Because the project is about universality, we use the same method on all 15 language pairs of SwitchLingua, and we look at the F1 of every pair and at how much it varies across pairs, the standard deviation sigma.""",
3: """[Speaker 1 · ~55 s]
The model has four steps. Each word is tokenized on its own, so no subword can reach into the next word. A shared multilingual backbone reads the prefix causally: XLM-R or mBERT with a causal mask, or XGLM, a decoder pre-trained left to right.
We take the hidden state at the last subword of the current word and feed two small heads, one for the switch and one for the duration. The loss is lambda-one times the switch loss plus lambda-two times the duration loss, and the duration loss is ignored wherever no switch follows.
We don't just assume the model is causal: we test it before every run. Now Speaker 2 on what's new.""",
4: """[Speaker 2 · ~70 s]
Since Update 2, we moved every part of the project forward.
On the problem side, we now score every position as a switch at a sentence boundary or inside a sentence, as the project asks, and we checked 200 labels of the two Chinese pairs.
On methodology, we added XGLM, which became our best model, and two experiments on how duration is learned.
On results, every number now has a bootstrap confidence interval, a second seed confirms the differences, and we analysed the errors.
And on implementation: an end-to-end leakage audit, the streaming demo and 17 unit tests. All final runs used the same code on a Kaggle GPU and reproduce Update 2 within .001.""",
5: """[Speaker 2 · ~55 s]
Here are the final numbers. Our best model is XGLM: an Anticipatory F1 of .646, with a tight confidence interval, and a duration accuracy of .599 at the true switches.
That's ahead of XLM-R at .627 and mBERT at .615, and far ahead of the word-level baseline at .426. XGLM beats XLM-R on 14 of the 15 pairs.
The orange card is our strictest measure: 40 percent of real switches are both anticipated and given the right length.""",
6: """[Speaker 2 · ~55 s]
Universality. Sigma is the standard deviation of F1 across the 15 pairs. It drops from .102 for the baseline to .087 for mBERT, .085 for XLM-R and .083 for XGLM. So the left-to-right decoder is the paradigm with the lowest variance, and the paired bootstrap confirms its difference to XLM-R.
Every single pair improves over the baseline. The order of the pairs follows typology: Korean and Japanese lead because their verb endings signal that a sentence is about to end.
Over to Speaker 3.""",
7: """[Speaker 3 · ~60 s]
Does multitask learning help duration? We trained the same encoder on duration alone and compared it with the multitask model at the same switches. Multitask is better by .008, the confidence interval is above zero, and it wins on all 15 pairs. Our reading: both tasks need to know when the current stretch is about to end.
We also tried weighting the duration loss by how rare each length is, the orange bars. Recall for three-to-six-word spans jumps from .30 to .47 while short spans drop, so we keep the unweighted model, which has the higher overall accuracy.""",
8: """[Speaker 3 · ~50 s]
Next, switch types. A switch at a sentence boundary is anticipated 84 percent of the time; a switch inside a sentence, 59 percent.
At a boundary, switching is the norm, and the model learns to see the sentence end coming. Inside a sentence, a switch depends on which word comes next. The dataset's own type labels agree.
This also corrects our guess from Update 2: the differences between pairs come mainly from switches inside sentences.""",
9: """[Speaker 3 · ~55 s]
Now hits versus false alarms. Across 1.2 million test positions, the model anticipates two thirds of real switches and flags only 5.6 percent of the positions where no switch follows.
40 percent of false alarms come one or two words before a real switch, more than twice the 17 percent you'd expect by chance. Misses are mostly single words inserted inside a sentence, like one English noun in a Chinese sentence, which give little warning.
So the model senses that a language stretch is ending; the hard part is timing it to the exact word. Over to Speaker 4.""",
10: """[Speaker 4 · ~60 s, incl. running the command]
Here's the demo. The script reads a sentence word by word and, after each word, prints the probability that the next word switches and the expected length. [Run it.]
Look at "hermana": the model has only seen Spanish, yet the switch probability jumps to .29, right before the sentence turns to English. It jumps again at "shoes", .21, right before it switches back. Every other word stays at .07 or below. Both stay just under this pair's threshold of .34, but the signal is exactly where the switches are, and at "shoes" it already predicts the right length, three to six words.
The verify flag confirms that the word-by-word output equals one causal pass.""",
11: """[Speaker 4 · ~45 s]
How do we know there's no leakage? For every position, we replaced everything after the current word and reran the whole pipeline from raw text: the prediction never changed. A bidirectional encoder, our control, changes almost every prediction.
A second check randomizes all later tokens, and the hidden state doesn't move at all. And segmenting Chinese, Cantonese, Japanese and Vietnamese from the prefix alone changes just 5 of 381,917 decisions.""",
12: """[Speaker 4 · ~35 s]
To sum up. Causal multilingual models beat word-level baselines on all 15 pairs without leakage, from .426 to .646. A decoder pre-trained left to right is the best and most universal predictor we tested. Multitask learning helps duration on every pair. And switches inside a sentence are harder to anticipate than at a boundary.
Next, we'd add speaker and dialogue context and test on natural conversations.""",
13: """[Speaker 4 · ~10 s]
The paper, the repository and the performance JSONs are all submitted. Thank you, we're happy to take questions.

--- Q&A prep (only if asked; not part of the talk) ---
- Is XGLM better only because it is bigger? Possibly in part: XGLM-564M is about twice the size of XLM-R base, so pre-training direction and size are mixed, and we ran one seed. A same-size comparison would separate them.
- The sigma differences are small; do they matter? They are small (.002 to XLM-R) but the paired bootstrap interval excludes zero; the bigger point is that every model ranks the pairs almost the same way, so the spread comes from the languages.
- Are the labels reliable? They are automatic. Spot checks agree 98-99% on Latin-script pairs; of 200 checked words in the Chinese pairs one language was wrong, though 22% of their switch labels are switches into a Latin-script brand or name.
- Why not use the class-weighted model? It lifts 3-6 word recall but lowers 1-2 word recall and overall accuracy by .019; switch F1 is the same.
- Why exclude punctuation? So the switch is anticipated before the sentence-final mark is typed; with punctuation the task is much easier and not comparable.
- Why is the demo on the Update 2 checkpoint? Same settings as the final XLM-R run, test F1 .628; the per-pair threshold differs (.34 vs .29), which is why hermana stays just below it.
- Why is mBERT behind XLM-R? Same architecture and data; XLM-R has far more pre-training data, including romanized Hindi.
- Is the inter-sentential advantage just class imbalance (82.5% of boundary positions are switches)? Partly. "Always switch at a sentence boundary" would score F1 .90, but it needs to know that the next word starts a sentence, which the model never sees (no next word, no punctuation). Without that, the model reaches .87, close to that oracle; inside sentences it scores .56 against .16 for always-switch, so it adds most there.
- How are the confidence intervals computed? Bootstrap over source rows (all words of a conversation stay together), resampled within each pair, 1,000 times; the same resamples for every model, so comparisons are paired; F1 is averaged over the 15 pairs inside each resample.
- Do the intervals include training randomness? No, they cover test-set sampling. Seeds cover training: two mBERT seeds differ by .0001 F1 and two XLM-R seeds (Update 2) by at most .001. XGLM has one seed.
- Is "40% of false alarms are early" meaningful? By chance, 17% of non-switch positions have a switch one or two words later; among false alarms it is 41%, 2.4 times more.""",
}


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = SCRIPT.get(n, t)


def f3(v):
    return f'{v:.3f}'.lstrip('0') if v < 1 else f'{v:.3f}'


n = 0
def new(kicker=None, title=None, bg=WHITE):
    global n
    n += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = bg
    if title: header(s, kicker, title); footer(s, n)
    return s


# 1 ---- title
s = new(bg=NAVY)
text(s, 0.8, 1.6, 11.5, 0.4, 'CS6140 MACHINE LEARNING · FINAL PRESENTATION', size=14, color=LIGHT, bold=True)
text(s, 0.8, 2.1, 11.5, 1.8, 'Predictive Multitask Learning for Streaming Code-Switching', size=44, color=WHITE,
     bold=True, font=HEAD)
text(s, 0.8, 3.95, 11.5, 0.9, 'Anticipating the next language switch, and how long it lasts, from the prefix alone, '
     'on all 15 SwitchLingua pairs', size=20, color=ICE)
text(s, 0.8, 5.5, 11.5, 0.4, 'Huanhuan Yan · Jiaming Li · Yuchen Huang · Zaixun Li', size=18, color=WHITE)
text(s, 0.8, 5.95, 11.5, 0.4, 'Northeastern University', size=14, color=LIGHT)
notes(s, 'Speaker 1. Introduce the team and the goal in one sentence: while a bilingual person types or speaks, '
      'predict whether the next word will switch language and how long the new-language stretch will be. '
      'Update 1 built the data pipeline, Update 2 the causal dual-head model; today is the final synthesis: final '
      'scores, universality, what multitask learning buys, where the model fails, and a live demo. '
      'Suggested split (12 min): Speaker 1 slides 1-3, Speaker 2 slides 4-6, Speaker 3 slides 7-9, Speaker 4 slides 10-13.')

# 2 ---- task
s = new('The task', 'Predict the switch before the next word exists')
words = [('I', 'en'), ('want', 'en'), ('to', 'en'), ('먹어요', 'ko'), ('맛있어요', 'ko'), ('today', 'en')]
x = 0.7
for i, (w_, lang) in enumerate(words):
    seen = i <= 2
    wd = 1.0 if lang == 'en' and len(w_) <= 4 else (1.45 if lang == 'en' else (1.25 if len(w_) <= 3 else 1.6))
    box(s, x, 1.85, wd, 0.75, fill=(BLUE if lang == 'en' else ORANGE) if seen else WHITE,
        line=None if seen else LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15, name='Word')
    text(s, x, 1.85, wd, 0.75, w_, size=20, bold=True, color=WHITE if seen else LIGHT, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, font=HEAD if lang == 'en' else 'Apple SD Gothic Neo')
    x += wd + 0.15
text(s, 0.7, 2.75, 7.5, 0.4, [[('At ', {}), ('to', {'bold': True}), (', the model sees only the filled words: '
     'x₁ … xₜ. Never xₜ₊₁, never the punctuation after xₜ.', {})]], size=15, color=GREY)
cards = [('y_sw', 'Switch', '1 if xₜ₊₁ is in the other language.\nAt "to": 1 (Korean comes next).'),
         ('y_dur', 'Duration', 'Length of the new span: 1–2 / 3–6 / 7+ words (−1 = no switch).\nAt "to": 1–2.'),
         ('σ', 'Universality', 'Same method on all 15 pairs: Anticipatory F1 per pair and its SD across pairs.')]
for i, (sym, ttl, body) in enumerate(cards):
    cx = 0.7 + i * 4.05
    box(s, cx, 3.6, 3.8, 2.9, fill=PAPER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name='Card')
    text(s, cx + 0.3, 3.85, 3.2, 0.6, sym, size=28, color=BLUE, bold=True, font=HEAD)
    text(s, cx + 0.3, 4.5, 3.2, 0.4, ttl, size=18, color=NAVY, bold=True)
    text(s, cx + 0.3, 5.0, 3.2, 1.4, body, size=14, color=GREY)
box(s, 9.1, 1.75, 3.5, 1.5, fill=ICE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name='Data card')
text(s, 9.35, 1.88, 3.1, 1.3, [[('15 pairs · 6.2M word positions', {'bold': True, 'color': NAVY})],
     '7 scripts, 7 families, incl. German–French; 7–26% of positions are switches'], size=14, color=GREY)
notes(s, 'Speaker 1. Walk through the example. Standing on "to" we may only use "I want to". The switch label is 1 '
      'because the next word is Korean; the duration label is the 1–2 word bin because the Korean stretch has two '
      'words. Data: SwitchLingua text, all 15 pairs, 6.2 million labelled word positions; word language labels are '
      'automatic (Unicode script, word frequencies, a MuRIL tagger for romanized Hindi). The central question is '
      'universality: does one method work equally well across typologically different pairs?')

# 3 ---- model
s = new('Method', 'One causal backbone, two heads')
steps = [('Word-by-word input', 'BOS + each word tokenized alone; no subword crosses into xₜ₊₁'),
         ('Shared causal backbone', 'XLM-R / mBERT + causal mask, or XGLM (a decoder); token j sees only tokens ≤ j'),
         ('Read hₜ', 'hidden state at the last subword of xₜ'),
         ('Two linear heads', 'switch (2 classes) · duration (3 classes)')]
for i, (a, b_) in enumerate(steps):
    y = 1.75 + i * 1.2
    badge(s, 0.7, y + 0.1, str(i + 1))
    text(s, 1.45, y, 5.4, 0.4, a, size=18, bold=True)
    text(s, 1.45, y + 0.42, 5.4, 0.6, b_, size=14, color=GREY)
box(s, 7.3, 1.75, 5.4, 2.2, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name='Loss card')
text(s, 7.6, 1.95, 4.9, 0.5, 'L = λ₁·L_sw + λ₂·L_dur', size=26, color=WHITE, bold=True, font=HEAD)
text(s, 7.6, 2.6, 4.9, 1.3, ['Both cross-entropy, ignore_index = −1: the duration head learns only where a switch '
     'follows (7–26% of words).', 'λ₁ = 1, λ₂ = 0.5 (best of the Update 2 weighting study).'], size=14, color=ICE,
     spacing=6)
box(s, 7.3, 4.2, 5.4, 2.3, fill=PAPER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name='Check card')
text(s, 7.6, 4.4, 4.9, 0.4, 'Causality is tested, not assumed', size=18, bold=True)
text(s, 7.6, 4.9, 4.9, 1.5, ['One pass = each prefix alone (max diff 7 × 10⁻⁷).',
     'Randomizing every token after xₜ moves hₜ by exactly 0;', 'a bidirectional encoder fails both. 17 unit tests.'],
     size=14, color=GREY, spacing=4)
notes(s, 'Speaker 1. The model from Update 2, unchanged for the final runs. Each word is tokenized on its own, so no '
      'subword piece reaches into the next word. The encoder runs with a causal mask; in the final stage we also '
      'tried XGLM, a decoder that is causal by pre-training. We read the hidden state at '
      'the last subword of the current word and feed two linear heads. The duration loss ignores every position '
      'without a switch, so duration is learned from about one word in ten. We keep lambda-2 = 0.5, the best fixed '
      'weight from Update 2. Causality is checked numerically before every run. Hand over to Speaker 2.')

# 4 ---- since update 2
s = new('Progress since Update 2', 'Progress in every part of the project')
_xg = fa['models']['XGLM']
_cx = fa['comparisons']['XGLM:XLM-R:f1']
groups = [('Problem formulation & data', [
              ('Switch types', 'every position scored inter vs intra; macro average .717'),
              ('Label check (zh, yue)', '200 words: 1 wrong language; 22% of switches go to brand names')]),
          ('Methodology', [
              ('Natively causal decoder', f'XGLM: F1 {f3(_xg["f1_mean"])} (+{_cx["diff"]:.3f} vs XLM-R), lowest σ {f3(_xg["sd_f1"])}'.replace('+0.', '+.')),
              ('Duration learning', 'duration-only ablation; class-weighted loss (3–6 recall .30 → .47)')]),
          ('Results & analysis', [
              ('Robust estimates', 'bootstrap 95% CIs; a second mBERT seed agrees to .0001 F1'),
              ('Error analysis', '40% of false alarms fire 1–2 words before a real switch')]),
          ('Implementation', [
              ('Leakage, end to end', '0 leaks; a future-randomization check; prefix-only segmentation'),
              ('Streaming demo & tests', 'word-by-word probability and span; 17 unit tests')])]
for g, (head, items) in enumerate(groups):
    col, row = g % 2, g // 2
    gx, gy = 0.7 + col * 6.1, 1.65 + row * 2.6
    box(s, gx, gy, 5.85, 2.4, fill=PAPER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name='Aspect card')
    text(s, gx + 0.3, gy + 0.18, 5.3, 0.4, head, size=15, bold=True, color=BLUE)
    for k, (a, b_) in enumerate(items):
        y = gy + 0.65 + k * 0.85
        text(s, gx + 0.3, y, 5.3, 0.35, a, size=16, bold=True)
        text(s, gx + 0.3, y + 0.34, 5.3, 0.45, b_, size=13, color=GREY)
notes(s, 'Speaker 2. Since Update 2 we moved every part of the project forward. Problem formulation and data: we '
      'now score every position as inter- or intra-sentential, as the project asks, and we hand-checked 200 labels '
      'of the two Chinese pairs. Methodology: a decoder pre-trained left to right, XGLM, which becomes our best '
      'model, and two duration experiments, a duration-only ablation and a class-weighted loss. Results: bootstrap '
      'confidence intervals and a second seed, so every difference we report is real, and an error analysis. '
      'Implementation: an end-to-end leakage audit with a second causal check, prefix-only segmentation, the '
      'streaming demo and 17 unit tests. All final runs used the same code on a Kaggle T4, and XLM-R reproduces '
      'Update 2 within .001. The next slides go through the results.')

# 5 ---- final synthesis
xg = fa['models']['XGLM']
s = new('Final performance synthesis', 'Best: the XGLM decoder, .646 F1 and .599 duration accuracy')
new_tag(s)
stat(s, 0.7, 1.7, 3.8, f3(xg['f1_mean']), f'Anticipatory F1 (XGLM), mean of 15 pairs\n95% CI {f3(xg["f1_mean_ci95"][0])}–{f3(xg["f1_mean_ci95"][1])}; XLM-R {f3(xl["f1_mean"])}', h=1.65, color=NAVY)
stat(s, 0.7, 3.5, 3.8, f3(xg['dur_acc_mean']), f'Duration accuracy at true switches\n95% CI {f3(xg["dur_acc_ci95"][0])}–{f3(xg["dur_acc_ci95"][1])}; XLM-R {f3(xl["dur_acc_mean"])}', h=1.65, color=NAVY)
stat(s, 0.7, 5.3, 3.8, f'{xgr["summary"]["joint_hit_rate_mean"]*100:.0f}%', 'of switches anticipated AND given the right length',
     color=ORANGE, vsize=40, h=1.5)
cd = CategoryChartData()
cats = ['Always switch', 'Current word', 'mBERT', 'XLM-R', 'XGLM']
cd.categories = cats
cd.add_series('Anticipatory F1', (.189, .426, MBERT['f1'] if MBERT else .614, float(f3(xl['f1_mean'])), float(f3(xg['f1_mean']))))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.0), Inches(1.7), Inches(7.7), Inches(4.6), cd)
ch = gf.chart; style_chart(ch, legend=False, maxv=0.8, fmt='.000', label_size=14); ch.has_title = False
ch.plots[0].gap_width = 60
pts = ch.plots[0].series[0].points
for i, c in enumerate([LIGHT, LIGHT, ORANGE, BLUE, NAVY]):
    pts[i].format.fill.solid(); pts[i].format.fill.fore_color.rgb = c
text(s, 5.0, 6.35, 7.7, 0.5, ('mBERT bar: Update 2 seed 42 until the final mBERT runs finish (TBD). ' if not MBERT else '')
     + ((f'mBERT: seed 42 (seed 43: {MBERT["f1_s43"]:.3f}). '.replace('0.', '.') if 'f1_s43' in MBERT else 'mBERT: seed 42. ') if MBERT else '') + 'XGLM: decoder pre-trained left to right. Thresholds tuned on validation; test split.', size=11,
     color=RED if not MBERT else GREY)
notes(s, 'Speaker 2 (checklist: final performance synthesis). Our best model is XGLM, a multilingual decoder '
      'pre-trained left to right, fine-tuned with the same two heads and settings. Its Anticipatory F1 is .646, '
      'confidence interval .644 to .649, and duration accuracy at true switches .599. That is .019 F1 and .008 '
      'duration above XLM-R with a causal mask, better on 14 of 15 pairs, and far above the baselines (.426 and '
      '.511). The orange card is the strictest measure: 40 percent of real switches are both anticipated and given '
      'the right length bin.')

# 6 ---- universality
s = new('Universality metric σ', 'Every pair improves; the decoder varies least')
new_tag(s)
cd = CategoryChartData()
cd.categories = [p.replace('–English', '').replace('German–French', 'Ger–Fr') for p in pairs]
cd.add_series('Naive (current word)', [NAIVE[p] for p in pairs])
cd.add_series('XLM-R', [pr[p]['switch']['f1'] for p in pairs])
cd.add_series('XGLM (decoder)', [xgp[p]['switch']['f1'] for p in pairs])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.6), Inches(8.6), Inches(5.3), cd)
ch = gf.chart; style_chart(ch, legend=True, maxv=0.9, fmt='.00', label_size=8)
ch.plots[0].has_data_labels = False
ch.plots[0].gap_width = 50; ch.plots[0].overlap = -10
color_series(ch, [LIGHT, BLUE, NAVY])
ch.category_axis.tick_labels.font.size = Pt(10)
rows = [('Naive', '.102'), ('mBERT', f3(MBERT['sd'])), ('XLM-R', f3(xl['sd_f1'])), ('XGLM', f3(xg['sd_f1']))]
text(s, 9.5, 1.6, 3.3, 0.4, 'σ = SD of F1 across 15 pairs', size=14, color=GREY, bold=True)
for i, (m, v) in enumerate(rows):
    y = 2.05 + i * 0.72
    box(s, 9.5, y, 3.3, 0.62, fill=ICE if m == 'XGLM' else PAPER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15,
        name='Sigma row')
    text(s, 9.75, y, 1.5, 0.62, m, size=15, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 11.0, y, 1.6, 0.62, v, size=22, bold=True, color=NAVY if m == 'XGLM' else (BLUE if m == 'XLM-R' else GREY),
         anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.RIGHT, font=HEAD)
cs = fa['comparisons']['XGLM:XLM-R:sd']
gains = [xgp[p]['switch']['f1'] - NAIVE[p] for p in pairs]
improved = sum(g > 0 for g in gains)
text(s, 9.5, 5.0, 3.3, 2.0, [[(f'{improved}/15 pairs improve over the baseline (+{min(gains):.2f} to +{max(gains):.2f}).'
     .replace('+0.', '+.'), {'bold': True, 'color': NAVY})],
     f'XGLM vs XLM-R: σ {cs["diff"]:.3f} (95% CI {cs["diff_ci95"][0]:.3f} to {cs["diff_ci95"][1]:.3f}).'.replace('0.', '.'),
     'Korean, Japanese ≈ .8; Cantonese, Malay ≈ .55: the spread follows typology.'],
     size=12, color=GREY, spacing=3)
notes(s, 'Speaker 2 (checklist: universality metric). Sigma is the standard deviation of F1 across the 15 pairs. '
      'It falls from .102 for the naive baseline to .087 for mBERT, .085 for XLM-R and .083 for XGLM, the decoder '
      'pre-trained left to right: that paradigm has the lowest variance, and the paired bootstrap interval for its '
      'difference to XLM-R excludes zero. Every one of the 15 pairs improves over the baseline. The order of the '
      'pairs follows typology: Korean and Japanese are near .8 because the verb ending itself tells you a sentence '
      'is ending; Cantonese and Malay are near .55. Hand over to Speaker 3.')

# 7 ---- burstiness
s = new('Burstiness: does multitask learning help duration?', 'Yes, consistently: better on all 15 pairs')
new_tag(s)
cd = CategoryChartData()
cd.categories = ['1–2 words', '3–6 words', '7+ words']
cd.add_series('Duration head alone', [do['dur_bin_recall_mean_over_pairs'][b] for b in ('1-2', '3-6', '7+')])
cd.add_series('Multitask', [xl['dur_bin_recall_mean_over_pairs'][b] for b in ('1-2', '3-6', '7+')])
dw = fa['models'].get('durw')
if dw:
    cd.add_series('Multitask, class-weighted', [dw['dur_bin_recall_mean_over_pairs'][b] for b in ('1-2', '3-6', '7+')])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.6), Inches(7.4), Inches(4.9), cd)
ch = gf.chart; style_chart(ch, legend=True, maxv=0.8, fmt='.00', label_size=12)
ch.plots[0].gap_width = 70; color_series(ch, [LIGHT, BLUE] + ([ORANGE] if dw else []))
text(s, 0.6, 6.5, 7.3, 0.4, 'Recall per length bin at true switches, mean of 15 pairs (XLM-R, same data and selection rule)',
     size=11, color=GREY)
c = fa['comparisons']['XLM-R:dur-only:dur_acc']
stat(s, 8.4, 1.75, 4.3, f'+{c["diff"]:.3f}'.replace('0.', '.'), f'duration accuracy, multitask vs. alone\n'
     f'({f3(do["dur_acc_mean"])} → {f3(xl["dur_acc_mean"])}; 95% CI +{c["diff_ci95"][0]:.3f} to +{c["diff_ci95"][1]:.3f})'
     .replace('+0.', '+.'))
stat(s, 8.4, 3.7, 4.3, f'{c["pairs_A_better"]} / 15', 'pairs where multitask is better (+.004 to +.019)')
if dw:
    cw = fa['comparisons']['XLM-R:durw:dur_acc']
    r = lambda m, b: f"{m['dur_bin_recall_mean_over_pairs'][b]:.2f}".replace('0.', '.')
    text(s, 8.4, 5.55, 4.3, 1.45, [[('Class weighting: ', {'bold': True, 'color': NAVY}),
         (f'3–6 word recall {r(xl, "3-6")} → {r(dw, "3-6")}, 7+ {r(xl, "7+")} → {r(dw, "7+")}; '
          f'1–2 words {r(xl, "1-2")} → {r(dw, "1-2")}. We keep the unweighted model (higher accuracy).', {})]],
         size=13, color=GREY)
else:
    text(s, 8.4, 5.65, 4.3, 1.3, [[('Weak spot: ', {'bold': True, 'color': NAVY}),
         ('3–6 word bursts are recalled only 30% of the time and predicted for 14% of switches, though they are 24%.', {})]],
         size=14, color=GREY)
notes(s, 'Speaker 3 (checklist: did multitask improve burstiness?). We trained the same encoder on duration alone '
      'and compared at the same switches with the same checkpoint rule. Multitask is better by .008 accuracy, the '
      'bootstrap interval is entirely above zero, and it wins on all 15 pairs. So the switch task helps the duration '
      'task, plausibly because both depend on knowing that the current stretch is about to end. The orange bars '
      'weight the duration loss by inverse bin frequency: 3-to-6 word recall rises from .30 to .47 and 7+ from .62 '
      'to .66, while short insertions go from .69 to .52 and switch F1 is unchanged. We keep the unweighted '
      'model, which has the higher overall accuracy.')

# 8 ---- inter vs intra
s = new('Switch types', 'Intra-sentential switches are much harder')
new_tag(s)
cd = CategoryChartData()
cd.categories = ['Switch recall', 'F1', 'Duration acc.']
for g in ('inter-sentential', 'intra-sentential'):
    v = types[g]
    cd.add_series(g.capitalize(), [v['switch_recall'], v['f1'], v['duration_accuracy']])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.6), Inches(7.4), Inches(4.9), cd)
ch = gf.chart; style_chart(ch, legend=True, maxv=1.0, fmt='.00', label_size=12)
ch.plots[0].gap_width = 70; color_series(ch, [BLUE, ORANGE])
text(s, 0.6, 6.5, 7.3, 0.4, 'XLM-R, mean of 15 pairs; type = does xₜ₊₁ start a new sentence', size=11, color=GREY)
mac = final['switch_types']['boundary']['macro']
stat(s, 8.4, 1.75, 4.3, f3(mac['switch_recall']), 'macro-average switch recall\n(inter .841, intra .592)')
text(s, 8.4, 3.75, 4.3, 3.0, [[('At a sentence boundary ', {'bold': True, 'color': NAVY}),
     ('a switch is the norm (82.5% of positions); the model learns to see a sentence end coming.', {})],
     [('Inside a sentence ', {'bold': True, 'color': NAVY}),
     ('a switch is rare (8.9%) and depends on which word comes next.', {})],
     [('SwitchLingua cs_type agrees: ', {'bold': True, 'color': NAVY}),
     ('intrasentential rows have the lowest recall (.555).', {})],
     [('Corrects Update 2: ', {'bold': True, 'color': ORANGE}),
     ('we guessed the gap was in inter-sentential switches; it is intra (F1 .46–.75 across pairs vs .85–.95).', {})]],
     size=13, color=GREY, spacing=7)
notes(s, 'Speaker 3 (checklist: inter vs intra). Every test position is either at a sentence boundary or inside a '
      'sentence. The model anticipates 84 percent of switches at a boundary but only 59 percent inside a sentence, '
      'and duration is also worse there. Macro-average recall is .717. Binary accuracy looks the other way only '
      'because inside sentences almost every position is an easy non-switch, so we use recall per type. '
      'If asked: in Update 2 we guessed the gap across pairs was mostly in inter-sentential switches. Measured '
      'directly, it is the opposite: inter-sentential F1 is .85 to .95 in every pair except Filipino and Cantonese, '
      'while intra-sentential F1 ranges from .46 to .75, covers 81 percent of switches and tracks the overall pair '
      'F1 (correlation .94).')

# 9 ---- qualitative
s = new('Qualitative analysis', 'False alarms often come just before a real switch')
new_tag(s)
fk = err['false_alarm_kinds']; mk = err['miss_kinds']
N_TEST = 1242206                       # test positions (counted from preds_test.csv.gz)
sw = err['hits'] + err['misses']; non_sw = N_TEST - sw
cards = [('Hits', f'{err["hits"]/sw*100:.0f}%', BLUE, f'of real switches anticipated ({err["hits"]:,})',
          ['Mean P(switch) .72', '24% at sentence boundaries', 'Korean / Japanese precision .87 / .82']),
         ('False alarms', f'{err["false_alarms"]/non_sw*100:.1f}%', ORANGE,
          f'of non-switch positions flagged ({err["false_alarms"]:,})',
          [f'{fk["early"]["share"]*100:.0f}% fire 1–2 words before a real switch',
           f'{fk["late"]["share"]*100:.0f}% right after a switch', f'{fk["boundary"]["share"]*100:.0f}% at a boundary with no switch',
           'Mean P(switch) .54']),
         ('Misses', f'{err["misses"]/sw*100:.0f}%', GREY, f'of real switches missed ({err["misses"]:,})',
          ['91% inside sentences', f'{mk["intra/1-2"]["share"]*100:.0f}% are 1–2 word insertions',
           'Mean P(switch) .14 (vs .04 at no switch)'])]
text(s, 0.7, 1.38, 11.9, 0.3, f'XLM-R, {N_TEST/1e6:.2f}M test positions; {sw/N_TEST*100:.1f}% are switches and the model flags '
     f'{(err["hits"]+err["false_alarms"])/N_TEST*100:.1f}% (precision .593, recall .674).', size=13, color=GREY,
     name='Context line')
for i, (ttl, num, col, sub, lines) in enumerate(cards):
    cx = 0.7 + i * 4.05
    box(s, cx, 1.75, 3.8, 4.1, fill=PAPER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05, name='Outcome card')
    text(s, cx + 0.3, 1.95, 3.2, 0.4, ttl, size=18, bold=True)
    text(s, cx + 0.3, 2.35, 3.2, 0.8, num, size=44, bold=True, color=col, font=HEAD)
    text(s, cx + 0.3, 3.2, 3.2, 0.3, sub, size=12, color=col, bold=True)
    text(s, cx + 0.3, 3.75, 3.2, 2.0, lines, size=14, color=GREY, spacing=6)
text(s, 0.7, 6.05, 11.9, 0.8, [[('Takeaway: ', {'bold': True, 'color': NAVY}),
     ('the model senses that a language stretch is ending but often cannot time it to the word; single inserted words '
      'give almost no warning in the prefix.', {})]], size=15, color=GREY)
notes(s, 'Speaker 3 (checklist: qualitative analysis). Across 1.24 million test positions, about 11 percent are '
      'switches. The model anticipates 67 percent of real switches and misses 33 percent; false alarms cover only 5.6 '
      'percent of the positions where no switch follows, so it flags about 12 percent of positions overall. '
      'Hits concentrate where the prefix has a structural cue, such as a '
      'Korean or Japanese sentence-final ending. False alarms are mostly near-misses: 40 percent fire one or two '
      'words before a real switch, 13 percent right after one; only 3 percent are at a sentence boundary with no '
      'switch, and they are less confident than hits. Misses are dominated by short insertions inside a sentence, '
      'like a single English noun in a Chinese sentence. Hand over to Speaker 4.')

# 10 ---- demo
s = new('Project demo', 'Word by word: switch probability and anticipated span')
new_tag(s)
rows = [('t', 'xₜ', 'P(switch next)', 'Anticipated span', 'Actual next'),
        ('6', 'mi', '.01', '', 'stay'), ('7', 'hermana', '.29', '1–2 words (.42 / .30 / .28)', 'switch, 3–6 (missed)'),
        ('8', 'and', '.02', '', 'stay'), ('11', 'new', '.02', '', 'stay'),
        ('12', 'shoes', '.21', '3–6 words (.20 / .62 / .17)', 'switch, 3–6 (missed)'), ('13', 'para', '.05', '', 'stay')]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.7), Inches(1.8), Inches(8.0), Inches(3.6)).table
widths = [0.6, 1.4, 1.9, 2.4, 1.7]
for j, wv in enumerate(widths): tbl.columns[j].width = Inches(wv)
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        cell = tbl.cell(i, j); cell.text = v
        p = cell.text_frame.paragraphs[0]; p.font.size = Pt(14); p.font.name = BODY
        p.font.bold = i == 0 or (i in (2, 5) and j == 2); p.font.color.rgb = WHITE if i == 0 else NAVY
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY if i == 0 else (ICE if i in (2, 5) else (PAPER if i % 2 else WHITE))
text(s, 0.7, 5.6, 8.0, 0.8, [[('Input: ', {'bold': True, 'color': NAVY}),
     ('"Ayer fui al mall con mi hermana and we bought new shoes para la fiesta." (Spanish–English, our own sentence; '
      'XLM-R, Update 2 checkpoint, threshold .34)', {})]],
     size=13, color=GREY)
box(s, 9.1, 1.8, 3.6, 4.6, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05, name='Command card')
text(s, 9.4, 2.0, 3.0, 0.4, 'Live', size=18, bold=True, color=WHITE)
text(s, 9.4, 2.5, 3.2, 2.2, 'python streaming_demo.py\n  --run runs/xlmr_l1-0.5_full\n  --pair "Spanish–English"\n  --labels --verify\n  --text "…"',
     size=11, color=ICE, font='Courier New')
text(s, 9.4, 4.75, 3.0, 1.5, ['Model sees only x₁ … xₜ at each step.', '--verify: equals one causal pass '
     '(max diff 3.6 × 10⁻⁷).'], size=13, color=ICE, spacing=4)
notes(s, 'Speaker 4 (checklist: project demo). Run the command live if time allows; otherwise walk through the table. '
      'We use the Update 2 XLM-R checkpoint (same settings as the final run, test F1 .628). After "hermana" the model '
      'has seen only Spanish, yet its switch probability jumps to .29, and after "shoes" to .21: exactly the two '
      'places where the language really changes, while every other word stays at .07 or below. Both stay just under '
      'this pair\'s threshold of .34, so neither fires: the model senses the switch coming but is not confident '
      'enough. At "shoes" it even predicts the right length, 3 to 6 words. The verify flag recomputes everything in '
      'one causal pass and confirms the word-by-word outputs are identical.')

# 11 ---- leakage
s = new('Verification', 'No future leakage, end to end')
new_tag(s)
stat(s, 0.7, 1.75, 3.8, '0', 'predictions changed by future text\nwith the input up to xₜ unchanged\n(46,776 positions, 15 pairs)', vsize=54)
stat(s, 4.75, 1.75, 3.8, '96–100%', 'changed for a bidirectional encoder\n(negative control)', color=ORANGE, vsize=40)
stat(s, 8.8, 1.75, 3.8, '5 / 381,917', 'switch decisions that change when\nzh, yue, ja, vi are segmented from the\nprefix alone; F1 and σ unchanged', color=GREY, vsize=36)
text(s, 0.7, 4.1, 11.9, 2.4, [[('How: ', {'bold': True, 'color': NAVY}),
     ('for every position, replace everything after xₜ (another utterance\'s tail, or a sentence end right after xₜ) '
      'and rerun the whole pipeline from raw text.', {})],
     [('Second check: ', {'bold': True, 'color': NAVY}),
      ('randomize every token after xₜ at the same length; hₜ must not move. It is exactly 0 on the real encoders.', {})]],
     size=15, color=GREY, spacing=10)
notes(s, 'Speaker 4. A prediction task is only meaningful if the model never sees the future. We replaced everything '
      'after the current word and reran the entire pipeline from raw text. The prediction never changed unless the '
      'input tokens themselves changed, while a bidirectional encoder changes almost every prediction. The only '
      'leakage path is the whole-utterance segmenters for Chinese, Cantonese, Japanese and Vietnamese. We measured it '
      'directly: segmenting every test position from the prefix alone changes 5 of 381,917 switch decisions and '
      'leaves F1 and sigma unchanged. A second check randomizes every token after the current word at the same length; '
      'the hidden state at the current word does not move at all.')

# 12 ---- conclusion
s = new('Conclusion', 'What we learned')
pts = [('.426 → .646', 'Causal multilingual models beat word-level baselines on all 15 pairs, without leakage.'),
       ('σ .083', 'A decoder pre-trained left to right (XGLM) is the best and most universal predictor tested.'),
       ('+.008', 'Multitask learning helps duration consistently, on all 15 pairs.'),
       ('.59 vs .84', 'Switches inside a sentence are harder to anticipate than at its boundary.')]
for i, (big, line) in enumerate(pts):
    y = 1.75 + i * 1.12
    text(s, 0.7, y, 3.0, 0.9, big, size=30, bold=True, color=BLUE, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 3.9, y, 8.7, 0.9, line, size=17, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.7, 6.3, 11.9, 0.6, [[('Next: ', {'bold': True, 'color': NAVY}),
     ('speaker and dialogue context, and natural conversation data.', {})]],
     size=14, color=GREY)
notes(s, 'Speaker 4. Four takeaways, one per line. Then the next steps.')

# 13 ---- deliverables / questions
s = new(bg=NAVY)
text(s, 0.8, 1.2, 11.5, 1.0, 'Questions?', size=48, bold=True, color=WHITE, font=HEAD)
dl = [('Research paper', 'Final report, ACM format, 8 pages'),
      ('GitHub repository', 'github.com/StarfishJ/CS6140ML_Project — code, logs, tests, README'),
      ('Performance JSONs', 'runs/*/results.json, results/final_analysis.json, leakage_audit.json')]
for i, (a, b_) in enumerate(dl):
    y = 2.7 + i * 1.05
    badge(s, 0.8, y + 0.05, '✓', fill=BLUE)
    text(s, 1.55, y, 10.5, 0.4, a, size=18, bold=True, color=WHITE)
    text(s, 1.55, y + 0.42, 10.5, 0.5, b_, size=14, color=ICE)
text(s, 0.8, 6.3, 11.5, 0.4, 'Huanhuan Yan · Jiaming Li · Yuchen Huang · Zaixun Li', size=16, color=LIGHT)
notes(s, 'Speaker 4 (checklist: deliverables confirmation). Paper, repository and performance JSONs are submitted. '
      'Likely questions: Is the decoder better only because it is bigger? Possibly in part: XGLM-564M is about '
      'twice the size of XLM-R base, so pre-training direction and size are mixed; we ran one seed. Are labels '
      'reliable? Automatic; spot checks 98-99% on Latin-script pairs, and 200 checked words of the Chinese pairs '
      'had one wrong language, though 22% of their switch labels are switches into a Latin-script brand or name. Why exclude punctuation? So the switch is anticipated before the '
      'sentence-final mark is typed. Why is mBERT/XLM-R gap small? Same architecture and data; XLM-R has more '
      'pre-training data, including romanized Hindi.')

prs.save(OUT)
print('wrote', OUT, len(prs.slides), 'slides')
