# Hand-written OCR network (no training)

A character recogniser for printed English whose weights were all written by rule: no training data,
no gradient descent, no font files used to build it.

- `glyphs.py`: each character described as pen strokes (lines, arcs, dots), from knowledge of how it is drawn.
- `build.py`: turns those descriptions into the weights and saves `chars.onnx` (1.2 MB, about 312,000 numbers).
  - Layer 1: nine fixed 3x3 filters (edges in 8 directions, plus the ink), ReLU, average pooling.
  - Layer 2: one row per drawing (features of the drawing minus the average drawing), plus a small
    linear term for where the character sits on the line (separates o/O, c/C, comma/apostrophe) and its holes.
- `ocr.py`: reads a page. Finding lines and characters is plain image code; `chars.onnx` names each character;
  a few rules settle look-alikes (I/l, O/0) from neighbouring characters.

## The two-model OCR: `text_detector.onnx` + `word_recognizer.onnx` (use this)

Organised like standard OCR systems: one model finds the words, a second reads each word. All weights hand-written.

```python
from PIL import Image
from ocr2 import read, to_text

words = read(Image.open("page.png"))      # [{"text": "Laboratory", "box": (x1, y1, x2, y2), "line": 2}, ...]
print(to_text(words))
```
```bash
python ocr2.py page.png                   # text
python ocr2.py page.png --words           # one word per line with its box
python ocr2.py page.png --draw boxes.png  # page with word boxes drawn
```

| Model | Input | Output | Size |
|---|---|---|---|
| `text_detector.onnx` | page, `[1,1,H,W]` grey 0..255 | `word_map` (one blob per word, at any text size) and `ink` (contrast-normalised) | 8 KB, 220 operations |
| `word_recognizer.onnx` | one word, `[1,1,44,W]`, capitals 28 px tall | `chars`, `scores`, `sep`, `topk_chars`/`topk_scores` (12 runner-up guesses per position), `boxes` | 1.3 MB, 450 operations |

`ocr2.py` is the glue every detector/recogniser pair needs: blobs of the word map become word boxes, words are
grouped into lines, each word is cropped and scaled for the recogniser, and the recogniser's guesses are decoded
with a word list (`words.txt`).

What is inside:
- Detector: estimates paper and ink levels from the image, then estimates the local line height in 12 size classes
  and joins the letters of each word with a smear matched to that size. Title, headings and body text each get
  the right amount.
- Recogniser: finds the characters in the word; cuts every wide box at its thinnest column (and each half once
  more) and keeps whichever reading scores best, which fixes touching letters; detects holes with a 40-step
  flood fill; then scores each character against the hand-written drawings.

Results (character errors, dictionary decoding on):

| Test | Two-model | Single-file `page_ocr.onnx` |
|---|---|---|
| Typeset pages, 150 DPI | **0.8%** (0.4 s/page) | 2.7% |
| Typeset pages, 300 DPI | **0.5%** (1.0 s/page) | 0.7% |
| New text: Avenir / Tahoma / Geneva / Chalkboard / Verdana / Arial | 0.2 / 0.7 / 0.7 / 0.9 / 1.3 / 2.2% | 1.1 / 7.3 / 1.1 / 2.0 / 2.0 / 1.5% |
| New text: Georgia / Times / Courier | 5.5 / 8.1 / 18.1% | 10.4 / 8.4 / 15.6% |
| Real receipt lines (SROIE, 300 lines, case ignored) | 59% | 54% |
| Real handwritten lines (IAM, 300 lines) | 76% (does not work) | 86% |

The settings (split margin, thresholds, smear sizes) were adjusted by hand against the typeset pages and the
nine-font text, so those rows are not held-out. The receipt and handwriting rows are real data that was only
used for measuring.

Limits: plain light background, dark text, single reading direction (multi-column pages are read row by row).
Poor on receipts (condensed fonts, blur, noise) and on joined handwriting.

Rebuild and test: `python two_stage_build.py`, `python eval2.py --real`.
Edit weights by hand: `python edit_weights.py list`, `get split_margin`, `set split_margin "" 0.2`,
`bias Q=+0.02` (per-character bias), `MODEL=text_detector.onnx python edit_weights.py list`.

## The single-file model: `page_ocr.onnx` (earlier design)

One ONNX file, 1.2 MB. Page image in, characters with boxes out. Finding the lines and characters, cropping
them and recognising them all happen inside the graph; every weight is hand-written.

```python
import numpy as np, onnxruntime as ort
from PIL import Image

sess = ort.InferenceSession("page_ocr.onnx")
img = np.asarray(Image.open("page.png").convert("L"), np.float32)[None, None]     # [1,1,H,W], 0..255
boxes, chars, scores, line, sep, topk_chars, topk_scores = sess.run(None, {"image": img})
text = "".join(("", " ", "\n")[k] + chr(c) for c, k in zip(chars, sep))
```

| Output | Shape | Meaning |
|---|---|---|
| `boxes` | [K,4] | x1, y1, x2, y2 of each character, in reading order |
| `chars` | [K] | Unicode code point |
| `scores` | [K] | match score |
| `line` | [K] | text-line number |
| `sep` | [K] | before this character: 0 nothing, 1 space, 2 new line |
| `topk_chars`, `topk_scores` | [K,12] | runner-up guesses, for dictionary decoding |

`python page_ocr.py page.png` adds dictionary decoding (not a neural network: it searches the runner-up guesses
for a combination that is a real word, using `words.txt`). `--rules` and `--raw` turn that off; `--boxes` prints boxes.

Edit weights by hand: `python edit_weights.py list | show row_bias | bias r=+0.06 | set <tensor> <index> <value>`.

Results for `page_ocr.onnx` with dictionary decoding (character errors):

| Test | Result |
|---|---|
| Typeset test pages, 300 DPI / 150 DPI | 0.7% / 2.7%, 45-75 ms per page |
| New text at 300 DPI: Geneva, Avenir, Arial, Verdana, Chalkboard | 1.1% / 1.1% / 1.5% / 2.0% / 2.0% |
| New text at 300 DPI: Tahoma, Times, Georgia, Courier | 7.3% / 8.4% / 9.9% / 16.1% |
| **Real scanned receipt lines** (SROIE 2019, 300 lines, case ignored) | **54%** |
| **Real handwritten lines** (IAM validation, 300 lines, mostly cursive) | **86%** (does not work) |
| **Real web page** (Bandsintown event page screenshot) | 2 of 10 phrases read exactly |

What it needs to work: dark text on a plain light background, separate (not touching) letters, capitals at least
about 20 px tall (300 DPI scans). It fails on colour gradients, photos, light-on-dark text, condensed receipt
fonts, tightly spaced headings and joined handwriting.

`detector.onnx` (built by `detector_build.py`) is an earlier single-file design, a sliding-window detector; it is
kept for reference only (about 33% character errors on the typeset pages).

Reproduce: `python page_ocr_build.py`, `python eval_page_ocr.py --fonts`, `python eval_real.py 300`, `python eval_web.py`.

## The two-step version (`chars.onnx` + `ocr.py`)

```bash
python build.py                 # writes chars.onnx + labels.json
python ocr.py page.png          # prints the text
python eval_fonts.py            # single characters in 8 real fonts
python eval_pages.py            # test pages with known text (PAGES=synth300 for 300 DPI)
python eval_heldout.py          # new text in 6 fonts (--fresh, --hand, --hand-fresh, --italic for other sets)
GEO=0 OUT=chars_nopos.onnx python build.py && python eval_hw.py heldout    # real handwritten single characters
```

## Results (character errors on new text unless noted)

| Test | Result |
|---|---|
| Single characters, 8 typeset fonts, 74 characters | 94.7% correct |
| Two text-only test pages, 150 DPI / 300 DPI | 1.4% / 0.7% |
| Sans-serif, used while adjusting (Arial / Verdana / Tahoma) | 0.7% / 2.0% / 2.0% |
| Serif, used while adjusting (Georgia / Times / Courier New) | 4.4% / 6.4% / 13.9% |
| Fresh sans, run once before the handwriting work (Geneva / Avenir / Gill Sans) | 0.7% / 0.9% / 5.1% |
| Fresh serif, run once before the handwriting work (Charter / American Typewriter / Palatino / Baskerville) | 3.5% / 11.2% / 17.4% / 19.8% |
| Italic (Arial Italic / Georgia Italic), with slant straightening | 1.1% / 8.6% (7.5% / 17.2% without) |
| Hand-printed style, used while adjusting (Chalkboard / Noteworthy / Comic Sans) | 0.7% / 8.1% / 9.9% |
| **Hand-printed style, fresh, run once** (Chalkduster / Bradley Hand / Marker Felt) | 21% / 30% / 41% |
| **Cursive, fresh, run once** (Apple Chancery / Snell Roundhand) | 41% / fails completely |
| **Real handwriting, single letters (EMNIST), held-out half, run once** | 60.6% correct (26 letters, case ignored, i/l counted as the same) |
| **Real handwriting, single digits (MNIST), held-out half, run once** | 64.1% correct |
| Reference: a small trained network (5,998 weights) on the same digits | 99.0% correct |
| Size and speed | 1.2 MB, about 312,000 numbers; 35-60 ms per page on CPU |

Typeset numbers above were measured before the corner detectors were added; with them the single-character font
test is 96.1% and the test pages are 1.6% / 0.7%.

For comparison, Nemotron-3.5-Parse made 0.02% character errors on the same test pages, at 4-25 s per page.

How it was adjusted: drawings, rules and three weights were changed by hand after looking at mistakes on the
rows marked "used while adjusting". Rows marked "fresh" were never looked at before their single run.
The handwriting tests use handwriting-style fonts, not scans of real pen writing.

What each addition did:
- Serif styles: every letter and digit is also drawn with a broad-nib pen (thick verticals, thin horizontals)
  and feet, and once more as a thin typewriter face. Eight letters have their own serif drawing.
- Holes: two extra inputs, the number of enclosed areas and the height of the biggest one ("e" vs "c", "b" vs "h").
- Hand-printed shapes: 13 extra drawings (one-loop "a", plain-cross "t", rounded "w" and "y", open "4", ...).
- Slant straightening: each line is sheared until its vertical strokes are upright (image code, no weights).
- Real-handwriting drawings: after looking at EMNIST/MNIST samples, 8 more drawings (looped "e", "E" like a
  backwards 3, "J" with a bar, crossed "z", stroke "1", tick "r", ...), and per-character slant correction.
- Corner detectors: a hand-written second stage that fires where two edge directions 90 degrees apart meet.
  The idea came from opening a trained digit network (`onnxmodelzoo/mnist-12`): its first layer is edge
  detectors like the ones here, and its second layer combines them into corners and curve pieces.

## Limits

- Printed English only: A-Z, a-z, 0-9 and `. , - ' : ; ! ? ( ) / %`. No accents.
- Sans-serif fonts work best. Serif fonts range from good (Charter, Georgia) to poor (Palatino, Baskerville, Times).
- Handwriting: only neat, separate, upright-ish printing in a style close to the drawings. Cursive does not work,
  because characters are found as separate blobs.
- Touching characters (for example "rv" at small sizes) are read as one character.
- No tables, columns, layout or reading order: one column of text, top to bottom.
