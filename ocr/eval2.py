"""Benchmarks for the two-model OCR (text_detector.onnx + word_recognizer.onnx). Character error rates.
  python eval2.py            typeset pages + new text in 9 fonts
  python eval2.py --real     also SROIE receipt lines and IAM handwriting lines (300 each)"""
import json, os, re, sys, textwrap, time
from PIL import Image, ImageDraw, ImageFont
import ocr2
from eval_pages import lev
clean = lambda s: re.sub(r"\s+", " ", s).strip()
MODE = os.environ.get("MODE", "dict")
read = lambda im: clean(ocr2.to_text(ocr2.read(im, MODE)))

res = []
for d in ("synth", "synth300"):
    e = n = 0; ts = []
    for name in ("page00", "page05"):
        gt = clean(" ".join(json.load(open(f"../data/{d}/{name}.json"))["text"]))
        t = time.perf_counter(); out = read(Image.open(f"../data/{d}/{name}.png")); ts.append(time.perf_counter() - t)
        e += lev(gt, out); n += len(gt)
    res.append(f"{'150' if d == 'synth' else '300'}dpi {100 * e / n:.2f}% ({sum(ts) / 2:.1f}s)")
S = "/System/Library/Fonts/Supplemental/"; F = "/System/Library/Fonts/"
TEXT = ("The museum opened its new east wing on 14 March after 26 months of building work. Visitor numbers "
        "rose to 3,480 per day, well above the 2,950 expected. Tickets cost 12.50 for adults; children under "
        "7 enter free. Jazz evenings run every Friday from 6 to 9 pm (booking advised). Zoe Quinn, the "
        "director, said: 'We are thrilled - the response has exceeded every forecast!' Is a second "
        "extension likely? Perhaps by 2031, if funding of roughly 85% is secured.")
out = []
for name, path in [("Arial", S + "Arial.ttf"), ("Verdana", S + "Verdana.ttf"), ("Tahoma", S + "Tahoma.ttf"),
                   ("Geneva", F + "Geneva.ttf"), ("Avenir", F + "Avenir.ttc"), ("Georgia", S + "Georgia.ttf"),
                   ("Times", S + "Times New Roman.ttf"), ("Courier", S + "Courier New.ttf"), ("Chalkboard", S + "Chalkboard.ttc")]:
    font = ImageFont.truetype(path, 46); lines = textwrap.wrap(TEXT, 70)
    im = Image.new("L", (2400, 80 + 70 * len(lines)), 255); dr = ImageDraw.Draw(im)
    for k, l in enumerate(lines): dr.text((60, 40 + 70 * k), l, font=font, fill=0)
    out.append(f"{name} {100 * lev(TEXT, read(im)) / len(TEXT):.1f}")
print(" | ".join(res), "| fonts:", " ".join(out))
if "--real" in sys.argv:
    import eval_real
    for name, gen in (("receipts", eval_real.sroie), ("handwriting", eval_real.iam)):
        e = n = 0
        for im, gt in gen():
            gt = clean(gt).lower(); n += len(gt)
            try: o = read(im).lower()
            except Exception: o = ""
            e += lev(gt, o)
        print(f"real {name}: {100 * e / n:.1f}% (case ignored)")
