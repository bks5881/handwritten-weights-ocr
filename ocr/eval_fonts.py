"""Test the hand-written network on single characters rendered in real fonts (never used to build it)."""
import json, sys
from collections import Counter
import numpy as np, onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from build import normalize, holes

S = "/System/Library/Fonts/Supplemental/"
FONTS = {"Helvetica": "/System/Library/Fonts/Helvetica.ttc", "Times New Roman": S + "Times New Roman.ttf",
         "Arial": S + "Arial.ttf", "Verdana": S + "Verdana.ttf", "Georgia": S + "Georgia.ttf",
         "Tahoma": S + "Tahoma.ttf", "Trebuchet MS": S + "Trebuchet MS.ttf", "Courier New": S + "Courier New.ttf"}
labels = json.load(open("labels.json"))
chars = sorted(set(labels))
sess = ort.InferenceSession("chars.onnx", providers=["CPUExecutionProvider"])
SAME = [set("Il"), set("0O"), set("o0")] if "--lenient" in sys.argv else [set("Il")]
ok_pair = lambda a, b: a == b or any(a in s and b in s for s in SAME)

def sample(font, ch):
    im = Image.new("L", (font.size * 3, font.size * 3), 0); d = ImageDraw.Draw(im)
    o = (font.size, font.size * 2)
    d.text(o, ch, font=font, fill=255, anchor="ls")
    cap = d.textbbox(o, "H", font=font, anchor="ls"); bb = d.textbbox(o, ch, font=font, anchor="ls")
    ink = np.asarray(im, np.float32) / 255
    ys = np.where(ink.max(1) > 0.25)[0]
    H = cap[3] - cap[1]
    n = normalize(ink)
    return n, ((ys.min() - cap[1]) / H, (ys.max() + 1 - cap[1]) / H, *holes(n))

tot = Counter(); good = Counter(); conf = Counter()
for name, path in FONTS.items():
    for px in (22, 44):                       # roughly 11pt at 150 DPI, and double that
        font = ImageFont.truetype(path, px)
        xs, gs = zip(*[sample(font, c) for c in chars])
        sc = sess.run(None, {"x": np.stack(xs)[:, None], "geo": np.array(gs, np.float32)})[0]
        for c, i in zip(chars, sc.argmax(1)):
            tot[name] += 1; good[name] += ok_pair(c, labels[i])
            if not ok_pair(c, labels[i]): conf[(c, labels[i])] += 1
for n in FONTS: print(f"{n:16s} {100 * good[n] / tot[n]:5.1f}%")
print(f"{'ALL':16s} {100 * sum(good.values()) / sum(tot.values()):5.1f}%   ({len(chars)} characters, I/l counted as the same)")
print("most common mistakes:", " ".join(f"{a}->{b}x{n}" for (a, b), n in conf.most_common(40)))
