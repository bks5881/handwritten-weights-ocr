"""Read a page image with the hand-written character network.

Finding lines and characters is plain image code (no weights). The only "model" is chars.onnx.
  python ocr.py page.png
"""
import json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image
from scipy import ndimage
from build import normalize, holes

HERE = Path(__file__).resolve().parent
LABELS = json.load(open(HERE / "labels.json"))
import os
DESLANT = os.environ.get("DESLANT", "1") == "1"
SESS = ort.InferenceSession(str(HERE / "chars.onnx"), providers=["CPUExecutionProvider"])


def find_lines(binary):
    rows = binary.any(1)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], rows.view(np.int8), [0]])))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 4]


def find_chars(binary):
    """Connected blobs, with stacked pieces (dot of i, colon, ...) merged into one box."""
    lab, n = ndimage.label(binary, structure=np.ones((3, 3)))
    boxes = sorted(([s[1].start, s[0].start, s[1].stop, s[0].stop] for s in ndimage.find_objects(lab)),
                   key=lambda b: b[0])
    out = []
    for b in boxes:
        if out:
            p = out[-1]
            ov = min(p[2], b[2]) - max(p[0], b[0])
            if ov >= 0.5 * min(p[2] - p[0], b[2] - b[0]):
                out[-1] = [min(p[0], b[0]), min(p[1], b[1]), max(p[2], b[2]), max(p[3], b[3])]
                continue
        out.append(b)
    return out


def deslant(strip):
    """Straighten slanted writing: try shears and keep the one that makes vertical strokes most upright."""
    h, w = strip.shape
    if h < 8:
        return strip
    best, best_s = None, 0.0
    ys = (np.arange(h) - h / 2)[:, None]
    xs = np.arange(w)[None, :]
    for sh in np.arange(-0.5, 0.51, 0.05):
        src = np.clip(np.round(xs + sh * ys).astype(int), 0, w - 1)
        img = np.take_along_axis(strip, src, axis=1)
        score = float((img.sum(0) ** 2).sum()) * (1 - 0.02 * abs(sh))     # tiny preference for no change
        if best is None or score > best:
            best, best_s, out = score, sh, img
    return out if abs(best_s) >= 0.1 else strip


def fix_context(word):
    """Characters that look identical out of context are settled by their neighbours (rules, not weights)."""
    w = list(word)
    core = [c for c in w if c.isalnum()]
    digits = sum(c.isdigit() for c in core)
    numeric = digits > 0 and digits >= len(core) - digits
    for i, c in enumerate(w):
        if numeric:
            w[i] = {"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "Z": "2", "B": "8", "g": "9", "q": "9"}.get(c, c)
        else:
            if c == "9": w[i] = "g"
            if c == "0": w[i] = "O" if (i == 0 or w[i - 1].isupper()) and not any(x.islower() for x in w) else "o"
            if c == "1": w[i] = "l"
            if c in "Il":
                nxt = w[i + 1] if i + 1 < len(w) else ""
                others = [x for x in core if x not in "Il"]
                if len(core) == 1 or (len(others) >= 2 and all(x.isupper() for x in others)):
                    w[i] = "I"                                  # "I" alone, or inside an ALL-CAPS word
                elif i == 0 and nxt and nxt in "nstfm'":
                    w[i] = "I"                                  # In, Is, It, If, I'm
                else:
                    w[i] = "l"
    return "".join(w)


def read_page(image):
    gray = np.asarray(image.convert("L"), np.float32)
    ink = np.pad((255 - gray) / 255, ((0, 0), (40, 40)))       # side margin so straightening never clips
    binary = ink > 0.45
    lines, prev = [], None                       # prev = (baseline y, H) of the line above
    for y0, y1 in find_lines(binary):
        if DESLANT:
            ink[y0:y1] = deslant(ink[y0:y1]); binary[y0:y1] = ink[y0:y1] > 0.45
        boxes = [b for b in find_chars(binary[y0:y1]) if (b[2] - b[0]) < 6 * (y1 - y0)]
        if not boxes:
            continue
        bottoms = np.array([b[3] for b in boxes]); tops = np.array([b[1] for b in boxes])
        heights = bottoms - tops
        base = float(np.median(bottoms))
        tall = heights >= 0.6 * heights.max()
        top = float(tops[tall].min())
        H = max(base - top, 4.0)
        flat = np.ptp(tops[heights >= 0.5 * H]) < 0.15 * H           # all letters start at the same height
        if prev and flat and (y0 + base) - prev[0] < 2 * prev[1] and 0.62 * prev[1] < H < 0.85 * prev[1]:
            H = prev[1]; top = base - H            # line has no tall letters: reuse the size of the line above
        prev = (y0 + base, H)
        xs = np.stack([normalize(ink[y0 + b[1]:y0 + b[3], b[0]:b[2]]) for b in boxes])[:, None]
        geo = np.array([[(b[1] - top) / H, (b[3] - top) / H, *holes(x[0])] for b, x in zip(boxes, xs)], np.float32)
        idx = SESS.run(None, {"x": xs, "geo": geo})[0].argmax(1)
        words, cur = [], LABELS[idx[0]]
        for k in range(1, len(boxes)):
            gap = boxes[k][0] - boxes[k - 1][2]
            both_digits = LABELS[idx[k]].isdigit() and LABELS[idx[k - 1]] in "0123456789,."
            if gap > (0.45 if both_digits else 0.27) * H:
                words.append(cur); cur = ""
            cur += LABELS[idx[k]]
        words.append(cur)
        lines.append(" ".join(fix_context(w) for w in words))
    return lines


if __name__ == "__main__":
    print("\n".join(read_page(Image.open(sys.argv[1]))))
