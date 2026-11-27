"""Two-model OCR: text_detector.onnx finds the words, word_recognizer.onnx reads each word.

  python ocr2.py page.png              # text (dictionary decoding on)
  python ocr2.py page.png --words      # one word per line: text  x1 y1 x2 y2
  python ocr2.py page.png --raw        # no dictionary, no look-alike rules
  python ocr2.py page.png --draw out.png   # save the page with word boxes drawn

from ocr2 import read
words = read(Image.open("page.png"))     # [{"text", "box": (x1,y1,x2,y2), "line"}, ...] in reading order
"""
import sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image
from scipy import ndimage
from page_ocr import candidates, fix_word

HERE = Path(__file__).resolve().parent
_s = {}
import os
MERGE_GAP = float(os.environ.get('MERGE_GAP', 0.27))
DESLANT = os.environ.get('DESLANT', '1') == '1'   # as a share of capital height


def sess(name):
    if name not in _s:
        _s[name] = ort.InferenceSession(str(HERE / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    return _s[name]


def detect(gray):
    """detector + standard post-processing: blobs of the word map -> word boxes, grouped into lines"""
    word_map, ink = (a[0, 0] for a in sess("text_detector").run(None, {"image": gray[None, None]}))
    lab, n = ndimage.label(word_map > 0.5, structure=np.ones((3, 3)))
    binary = ink > 0.45
    words = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        own = binary[sl] & (lab[sl] == k)
        ys, xs = np.where(own)
        if len(ys) < 2: continue
        words.append(dict(ids=[k], x0=sl[1].start + xs.min(), x1=sl[1].start + xs.max() + 1,
                          y0=sl[0].start + ys.min(), y1=sl[0].start + ys.max() + 1))
    # lines: words whose vertical ranges overlap
    words.sort(key=lambda w: (w["y0"] + w["y1"]) / 2)
    lines = []
    for w in words:
        for ln in reversed(lines[-3:]):
            ov = min(ln["y1"], w["y1"]) - max(ln["y0"], w["y0"])
            if ov >= 0.5 * min(ln["y1"] - ln["y0"], w["y1"] - w["y0"]):
                ln["words"].append(w); ln["y0"] = min(ln["y0"], w["y0"]); ln["y1"] = max(ln["y1"], w["y1"]); break
        else:
            lines.append(dict(y0=w["y0"], y1=w["y1"], words=[w]))
    # a stray dot or accent just above a line (the dot of an "i" on a line with no tall letters) belongs to that line
    lines.sort(key=lambda l: l["y0"]); kept = []
    for ln in lines:
        p = kept[-1] if kept else None
        if p and (p["y1"] - p["y0"]) < 0.35 * (ln["y1"] - ln["y0"]) and ln["y0"] - p["y1"] < 0.5 * (ln["y1"] - ln["y0"]) \
                and min(w["x0"] for w in p["words"]) >= min(w["x0"] for w in ln["words"]) - 2 \
                and max(w["x1"] for w in p["words"]) <= max(w["x1"] for w in ln["words"]) + 2:
            ln["words"] += p["words"]; ln["y0"] = min(ln["y0"], p["y0"]); kept[-1] = ln
        else:
            kept.append(ln)
    lines = kept
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
        prof = np.zeros(ln["y1"] - ln["y0"])
        for w in ln["words"]:
            prof += (binary[ln["y0"]:ln["y1"], w["x0"]:w["x1"]] & np.isin(lab[ln["y0"]:ln["y1"], w["x0"]:w["x1"]], w["ids"])).sum(1)
        strong = np.flatnonzero(prof >= 0.35 * prof.max())
        ln["top"], ln["base"] = ln["y0"], ln["y0"] + int(strong.max()) + 1          # capital top, baseline
        if ln["base"] - ln["top"] < 0.5 * (ln["y1"] - ln["y0"]): ln["base"] = ln["y1"]
        body = prof[:ln["base"] - ln["top"]]
        ln["prof_top"] = float(body[:max(1, round(0.28 * len(body)))].sum() / max(body.sum(), 1))
        merged = []                                    # pieces closer than a word gap belong to one word
        for w in ln["words"]:
            if merged and w["x0"] - merged[-1]["x1"] < MERGE_GAP * (ln["base"] - ln["top"]):
                m = merged[-1]; m["ids"] += w["ids"]; m["x1"] = max(m["x1"], w["x1"])
                m["y0"] = min(m["y0"], w["y0"]); m["y1"] = max(m["y1"], w["y1"])
            else:
                merged.append(w)
        ln["words"] = merged
    lines.sort(key=lambda l: l["y0"])
    for a, b in zip(lines, lines[1:]):               # a line with no tall letters borrows the size of the line above
        Ha, Hb = a["base"] - a["top"], b["base"] - b["top"]
        flat = b["prof_top"] > 0.2                  # no sparse ascender zone: all letters start at the same height
        if flat and b["base"] - a["base"] < 2.2 * Ha and 0.6 * Ha < Hb < 0.85 * Ha:
            b["top"] = b["base"] - Ha
    return lines, ink, lab


def shear(img, sh):
    h, w = img.shape
    src = np.clip(np.round(np.arange(w)[None, :] + sh * (np.arange(h) - h / 2)[:, None]).astype(int), 0, w - 1)
    return np.take_along_axis(img, src, axis=1)


def line_slant(strip):
    """slant of a whole text line: the shear that makes its vertical strokes most upright"""
    strip = np.pad(strip, ((0, 0), (strip.shape[0], strip.shape[0])))
    scores = {sh: float((shear(strip, sh).sum(0) ** 2).sum()) for sh in np.round(np.arange(-0.6, 0.61, 0.05), 2)}
    best = max(scores, key=scores.get)
    return best if scores[best] > 1.04 * scores[0.0] else 0.0


def word_image(ink, lab, w, ln):
    """the word alone, scaled so capitals are 28 px tall: capital top at row 4, baseline at row 32, 44 rows"""
    Hc = max(ln["base"] - ln["top"], 4); s = 28 / Hc
    y0 = int(round(ln["top"] - 4 / s)); y1 = int(round(ln["base"] + 12 / s)); x0, x1 = w["x0"] - 1, w["x1"] + 1
    H, W = ink.shape
    crop = np.zeros((y1 - y0, x1 - x0), np.float32)
    ya, yb, xa, xb = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    crop[ya - y0:yb - y0, xa - x0:xb - x0] = ink[ya:yb, xa:xb] * np.isin(lab[ya:yb, xa:xb], w["ids"])
    if DESLANT and abs(ln.get("slant", 0)) >= 0.15:   # clearly slanted line: straighten the word with the line's slant
        crop = shear(np.pad(crop, ((0, 0), (crop.shape[0] // 2, crop.shape[0] // 2))), ln["slant"])
        cols = np.flatnonzero(crop.max(0) > 0.2)
        if len(cols): crop = crop[:, max(cols[0] - 1, 0):cols[-1] + 2]
    wd = max(8, int(round(crop.shape[1] * s)))
    im = Image.fromarray((255 - crop * 255).astype(np.uint8)).resize((wd, 44), Image.Resampling.LANCZOS)
    return np.asarray(im, np.float32)[None, None]


def recognise(img, mode="dict"):
    chars, scores, sep, tc, ts, boxes = sess("word_recognizer").run(None, {"image": img})
    if mode == "raw":
        return "".join((" " if k else "") + chr(c) for c, k in zip(chars, sep))
    out, cur = [], []
    for c in range(len(chars) + 1):
        if c == len(chars) or (sep[c] and cur):
            out.append(fix_word(cur)); cur = []
        if c < len(chars): cur.append(candidates(tc[c], ts[c]))
    return " ".join(out)


def read(image, mode="dict"):
    gray = np.asarray(image.convert("L"), np.float32)
    lines, ink, lab = detect(gray)
    out = []
    for li, ln in enumerate(lines):
        if DESLANT:
            x0, x1 = ln["words"][0]["x0"], ln["words"][-1]["x1"]
            ln["slant"] = line_slant(ink[ln["y0"]:ln["y1"], x0:x1])
        for w in ln["words"]:
            try:
                t = recognise(word_image(ink, lab, w, ln), mode)
            except Exception:
                t = ""
            if not t: continue
            box = (int(w["x0"]), int(w["y0"]), int(w["x1"]), int(w["y1"]))
            prev = out[-1] if out and out[-1]["line"] == li else None
            if (prev and prev["text"][-1] in "0123456789,." and t[0] in "0123456789.," and any(ch.isdigit() for ch in prev["text"] + t)
                    and box[0] - prev["box"][2] < 0.45 * (ln["base"] - ln["top"])):
                prev["text"] += t                    # digits sit further apart than letters: "2,31 6" is one number
                prev["box"] = (prev["box"][0], min(prev["box"][1], box[1]), box[2], max(prev["box"][3], box[3]))
            else:
                out.append(dict(text=t, box=box, line=li))
    return out


def to_text(words):
    lines = {}
    for w in words: lines.setdefault(w["line"], []).append(w["text"])
    return "\n".join(" ".join(v) for _, v in sorted(lines.items()))


if __name__ == "__main__":
    im = Image.open(sys.argv[1]); t = time.perf_counter()
    words = read(im, "raw" if "--raw" in sys.argv else "dict")
    print(f"{len(words)} words in {time.perf_counter() - t:.2f}s", file=sys.stderr)
    if "--draw" in sys.argv:
        from PIL import ImageDraw
        rgb = im.convert("RGB"); d = ImageDraw.Draw(rgb)
        for w in words: d.rectangle(w["box"], outline=(230, 30, 30))
        rgb.save(sys.argv[sys.argv.index("--draw") + 1])
    if "--words" in sys.argv:
        for w in words: print(w["text"], *w["box"])
    else:
        print(to_text(words))
