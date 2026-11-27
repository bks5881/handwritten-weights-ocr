"""Character error rate of page_ocr.onnx (the single-file model) on test pages and font sets."""
import json, os, re, sys, time, textwrap
from PIL import Image, ImageDraw, ImageFont
import page_ocr
from eval_pages import lev
clean = lambda s: re.sub(r"\s+", " ", s).strip()
MODE = os.environ.get("MODE", "dict")
res = []
for d in ("synth", "synth300"):
    e = n = 0; ts = []
    for name in ("page00", "page05"):
        gt = clean(" ".join(json.load(open(f"../data/{d}/{name}.json"))["text"]))
        t = time.perf_counter(); r = page_ocr.run(Image.open(f"../data/{d}/{name}.png")); ts.append(time.perf_counter() - t)
        out = clean(page_ocr.text(r, MODE)); e += lev(gt, out); n += len(gt)
    res.append(f"{d} {100 * e / n:.2f}% ({1000 * sum(ts) / 2:.0f} ms/page)")
print(" | ".join(res))
if "--fonts" in sys.argv:
    import importlib.util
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
        for i, l in enumerate(lines): dr.text((60, 40 + 70 * i), l, font=font, fill=0)
        out.append(f"{name} {100 * lev(TEXT, clean(page_ocr.text(page_ocr.run(im), MODE))) / len(TEXT):.1f}%")
    print("new text: " + " | ".join(out))
