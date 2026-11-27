# OCR with hand-written weights

**Live demo: https://bks5881.github.io/handwritten-weights-ocr/** (runs entirely in your browser)

An experiment: build a small OCR from scratch by writing and computing the model weights directly, with no
gradient training, and run it as ONNX.

It is organised like standard OCR systems, as two models:

| Model | What it does | Size |
|---|---|---|
| `text_detector.onnx` | page image in, a word map out (one blob per word, at any text size) | 8 KB, 41 weights |
| `word_recognizer.onnx` | one word image in, its characters out, plus runner-up guesses | 3.3 MB |

A short glue script joins them (word boxes, lines, cropping, dictionary decoding): `ocr/ocr2.py` in Python,
`docs/ocr.js` in the browser.

## Where the weights come from

- **Edge and corner filters, hole detection, splitting of touching letters, the whole detector:** written by hand.
- **Character shapes, part 1:** 74 characters described stroke by stroke by hand (`ocr/glyphs.py`).
- **Character shapes, part 2:** computed from about 120 system font faces by clustering (`ocr/fit_weights.py`).
  No font used in any test is used here.

## Results (character errors, dictionary decoding on)

| Test | Result |
|---|---|
| Typeset test pages, 300 DPI | 0.0% (2 pages, about 1 s per page) |
| Typeset test pages, 150 DPI | 0.5% (about 0.5 s per page) |
| New text in Avenir / Tahoma / Chalkboard / Geneva / Verdana / Arial | 0.2 / 0.4 / 0.4 / 0.7 / 1.3 / 2.4% |
| New text in Georgia / Times New Roman / Courier New | 4.2 / 4.8 / 14.1% |
| Real scanned receipt lines (SROIE) | about 59% with an earlier build: does not work |
| Real handwritten lines (IAM, mostly cursive) | about 76% with an earlier build: does not work |

The settings were adjusted by hand against the typeset pages and the nine-font text, so those rows are not
independent tests.

**Works on:** clean printed English, sans-serif best, one column, dark text on a light plain background.
**Does not work on:** joined handwriting, receipts and poor scans, photos, patterned backgrounds, light-on-dark
text, multi-column layouts, tables, other languages.

## Run it

```bash
cd ocr
pip install onnxruntime numpy pillow scipy
python ocr2.py page.png              # text
python ocr2.py page.png --words      # one word per line with its box
```

Rebuild the models (needs `onnx`; the font step uses macOS system fonts):

```bash
python two_stage_build.py detector
RECOG=drawn python two_stage_build.py recognizer    # hand-drawn shapes only
K=8 KH=0 python fit_weights.py                      # add shapes computed from fonts
python two_stage_build.py recognizer
```

Edit weights by hand: `python edit_weights.py list`, `python edit_weights.py get split_margin`,
`python edit_weights.py bias Q=+0.02`.

`ocr/README.md` is the full lab notebook of the experiment, including earlier designs and their numbers.
The evaluation scripts expect test data in a `data/` folder that is not part of this repository.
