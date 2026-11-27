"""Use detector.onnx: page image in, characters with boxes out. The model is the single ONNX file;
this script only loads the image, guesses the text size, and (optionally) sorts detections into text.

  python detect.py page.png            # prints text
  python detect.py page.png --boxes    # prints one detection per line: char score x1 y1 x2 y2
"""
import sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
_sess = None


def session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(HERE / "detector.onnx"), providers=["CPUExecutionProvider"])
    return _sess


def guess_cap_height(gray):
    """Typical capital-letter height in pixels, from the heights of the text lines."""
    rows = (gray < 140).any(1)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], rows.view(np.int8), [0]])))
    hs = [b - a for a, b in zip(edges[::2], edges[1::2]) if b - a >= 6]
    return float(np.median(hs)) / 1.27 if hs else 20.0


def detect(image, cap_height=None):
    gray = np.asarray(image.convert("L"), np.float32)
    cap = cap_height or guess_cap_height(gray)
    boxes, chars, scores, line_top = session().run(None, {"image": gray[None, None], "scale": np.array([28 / cap], np.float32)})
    return boxes, [chr(c) for c in chars], scores, line_top, cap


def to_text(boxes, chars, line_top, cap):
    from ocr import fix_context
    order = np.argsort(line_top); lines, cur = [], []
    for i in order:                                   # group by the line window they were found in
        if cur and line_top[i] - line_top[cur[-1]] > 0.5 * cap:
            lines.append(cur); cur = []
        cur.append(i)
    if cur: lines.append(cur)
    out = []
    for ln in lines:
        ln = sorted(ln, key=lambda i: boxes[i][0])
        words, w = [], chars[ln[0]]
        for a, b in zip(ln, ln[1:]):
            if boxes[b][0] - boxes[a][2] > 0.3 * cap:
                words.append(w); w = ""
            w += chars[b]
        words.append(w)
        out.append(" ".join(fix_context(x) for x in words))
    return out


if __name__ == "__main__":
    im = Image.open(sys.argv[1]); t = time.perf_counter()
    boxes, chars, scores, line_top, cap = detect(im)
    print(f"{len(chars)} characters, capital height ~{cap:.0f}px, {time.perf_counter() - t:.1f}s", file=sys.stderr)
    if "--boxes" in sys.argv:
        for b, c, s in zip(boxes, chars, scores): print(c, f"{s:.2f}", *np.round(b).astype(int))
    else:
        print("\n".join(to_text(boxes, chars, line_top, cap)))
