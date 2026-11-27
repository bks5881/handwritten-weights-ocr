"""Build the hand-written character network and save it as ONNX. No training, no font files.

Network (about 30k numbers, all written by rule):
  x [N,1,32,32] ink image of one character      geo [N,4] top/bottom position on the line, hole count, hole height
  conv 3x3, 9 filters: 8 edge directions + ink   -> ReLU -> average pool 8x8 stride 4 -> 441 features
  L2 normalise -> subtract the average drawing -> L2 normalise -> MatMul with one row per glyph description  (shape score)
  + linear layer on [geo, geo^2]                              (position score)
  -> scores [N, rows]; rows map to characters via labels.json
"""
import json, math, os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageDraw

from glyphs import GLYPHS, SERIF_ONLY, HAND_ONLY

HERE = Path(__file__).resolve().parent
SIZE, BOX = 32, 28
STROKE = 0.115          # pen width as a fraction of capital height (regular weight)
OUT_NAME = os.environ.get('OUT', 'chars.onnx')     # GEO=0 OUT=chars_nopos.onnx: for single characters with no text line
HOLE_LAMBDA, HOLE_Y_LAMBDA = float(os.environ.get('HL', 0.8)), float(os.environ.get('HY', 2.0))
GEO_LAMBDA = float(os.environ.get('GEO', 3.0))        # how strongly position on the line counts
INK_WEIGHT = 0.5
POOL_MAX = os.environ.get('POOLMAX', '0') == '1'      # strongest response per area instead of the average
CORNER_W = float(os.environ.get('CORNERS', 1))        # weight of the hand-written corner detectors (0 = off)
POOL_K, POOL_S = int(os.environ.get('PK', 8)), int(os.environ.get('PS', 4))   # pooling window and step


def normalize(ink: np.ndarray) -> np.ndarray:
    """Crop to the ink, scale so the longer side is 28 px (aspect kept), centre in 32x32."""
    ys, xs = np.where(ink > 0.25)
    if len(ys) == 0:
        return np.zeros((SIZE, SIZE), np.float32)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    s = BOX / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = Image.fromarray((ink * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.LANCZOS)
    out = np.zeros((SIZE, SIZE), np.float32)
    y0, x0 = (SIZE - nh) // 2, (SIZE - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = np.asarray(im, np.float32) / 255
    return out


def render(aspect, top, bottom, strokes, stroke=STROKE, scale=160, thin=1.0, raw=False):
    """Draw a stroke description with a round pen; returns the normalised 32x32 ink image."""
    h = (bottom - top) * scale
    w = aspect * h
    pad = scale * 0.3
    im = Image.new("L", (int(w + 2 * pad), int(h + 2 * pad)), 0)
    d = ImageDraw.Draw(im)
    pw = max(2, stroke * scale)

    def P(x, y): return (pad + x * w, pad + y * h)

    def poly(pts):
        if thin == 1.0:                                  # same width everywhere
            d.line(pts, fill=255, width=int(round(pw)), joint="curve")
            for (x, y) in (pts[0], pts[-1]):
                d.ellipse([x - pw / 2, y - pw / 2, x + pw / 2, y + pw / 2], fill=255)
            return
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):     # broad-nib pen: vertical strokes thick, horizontal thin
            v = abs(yb - ya) / max(math.hypot(xb - xa, yb - ya), 1e-6)
            wd = pw * (thin + (1 - thin) * v)
            d.line([(xa, ya), (xb, yb)], fill=255, width=max(1, int(round(wd))))
            for (x, y) in ((xa, ya), (xb, yb)):
                d.ellipse([x - wd / 2, y - wd / 2, x + wd / 2, y + wd / 2], fill=255)

    for s in strokes:
        if s[0] == "L":
            poly([P(s[1], s[2]), P(s[3], s[4])])
        elif s[0] == "A":
            _, cx, cy, rx, ry, a0, a1 = s
            n = max(8, int(abs(a1 - a0) / 6))
            poly([P(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                    cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)])
        else:
            x, y = P(s[1], s[2]); r = pw * 0.55
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    arr = np.asarray(im, np.float32) / 255
    return arr if raw else normalize(arr)


def add_serifs(aspect, top, bottom, strokes, length=0.16, lower=False):
    """Serif rule: every non-horizontal straight stroke that ends at the top or bottom edge of the
    character gets a short horizontal foot (length in capital-height units, each side)."""
    half = length / (aspect * (bottom - top))        # convert to box x units
    out = list(strokes)
    for s in strokes:
        if s[0] != "L":
            continue
        _, x1, y1, x2, y2 = s
        if abs(y1 - y2) < 0.2:                       # horizontal bar: no feet
            continue
        for x, y in ((x1, y1), (x2, y2)):
            if y > 0.97:
                out.append(("L", x - half, y, x + half, y))          # foot
            elif y < 0.03:                                            # head: lowercase gets a left flag only
                out.append(("L", x - half, y, x if lower else x + half, y))
    return out


def deskew(ink):
    """Straighten one slanted character using image moments (how far the ink leans as you go down)."""
    h, w = ink.shape
    tot = ink.sum()
    if tot < 1e-3:
        return ink
    ys, xs = np.mgrid[:h, :w]
    cy, cx = (ys * ink).sum() / tot, (xs * ink).sum() / tot
    var = (((ys - cy) ** 2) * ink).sum() / tot
    if var < 1e-3:
        return ink
    skew = float(np.clip(((xs - cx) * (ys - cy) * ink).sum() / tot / var, -0.6, 0.6))
    pad = int(np.ceil(abs(skew) * h / 2)) + 1
    big = np.pad(ink, ((0, 0), (pad, pad)))
    src = np.clip(np.round(np.arange(w + 2 * pad)[None, :] + skew * (np.arange(h)[:, None] - cy)).astype(int), 0, w + 2 * pad - 1)
    return np.take_along_axis(big, src, axis=1)


def holes(img):
    """Enclosed white areas in a normalised 32x32 character: (how many, height of the biggest one, 0=top 1=bottom).
    'e' has one near the top, 'b' one near the bottom, 'B' two, 'c' and 'h' none. Works the same in any font."""
    from scipy import ndimage
    ink = img > 0.5
    ys = np.where(ink.any(1))[0]
    if len(ys) == 0:
        return 0.0, 0.5
    lab, n = ndimage.label(np.pad(~ink, 1, constant_values=True))
    found = []
    for k in range(1, n + 1):
        if k == lab[0, 0]:
            continue                                   # the outside
        yy = np.where(lab == k)[0]
        if len(yy) >= 4:
            found.append((len(yy), (yy.mean() - 1 - ys.min()) / max(ys.max() - ys.min(), 1)))
    if not found:
        return 0.0, 0.5
    return float(min(len(found), 2)), float(max(found)[1])


def holes2(img):
    """Hole features that a network can compute: flood the background in from the border (40 small steps),
    whatever white is not reached is a hole. Returns hole area in the top half and in the bottom half (/100).
    'e' -> top only, 'a' -> bottom only, 'B' and 'o' -> both, 'c' and 'h' -> none."""
    ink = img > 0.5; free = ~ink
    seed = np.zeros_like(free)
    seed[0], seed[-1], seed[:, 0], seed[:, -1] = free[0], free[-1], free[:, 0], free[:, -1]
    for _ in range(40):
        d = seed.copy()
        d[1:] |= seed[:-1]; d[:-1] |= seed[1:]; d[:, 1:] |= seed[:, :-1]; d[:, :-1] |= seed[:, 1:]
        seed = d & free
    hole = free & ~seed
    return float(hole[:16].sum()) / 100, float(hole[16:].sum()) / 100


def conv_filters():
    """9 hand-written 3x3 filters: edges in 8 directions (Sobel combinations) and the ink itself."""
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 4
    sy = sx.T
    f = [math.cos(k * math.pi / 4) * sx + math.sin(k * math.pi / 4) * sy for k in range(8)]
    ink = np.zeros((3, 3), np.float32); ink[1, 1] = INK_WEIGHT
    return np.stack(f + [ink])[:, None]          # [9,1,3,3]


def features(x):
    """Same computation as the ONNX graph, in numpy (used to turn drawings into weights)."""
    w = conv_filters()
    n = x.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))        # [N,32,32,3,3]
    c = np.maximum(np.einsum("nhwij,kij->nkhw", win, w[:, 0]), 0)
    if CORNER_W:
        # corner detector k fires where an edge of direction k and one turned 90 degrees meet (within 1 px)
        e = np.pad(c[:, :8], ((0, 0), (0, 0), (1, 1), (1, 1)))
        m = np.lib.stride_tricks.sliding_window_view(e, (3, 3), axis=(2, 3)).max((-1, -2))
        c = np.concatenate([c, CORNER_W * np.minimum(m, np.roll(m, -2, axis=1))], axis=1)
    pw = np.lib.stride_tricks.sliding_window_view(c, (POOL_K, POOL_K), axis=(2, 3))[:, :, ::POOL_S, ::POOL_S]
    pw = pw.max((-1, -2)) if POOL_MAX else pw.mean((-1, -2))
    f = pw.reshape(n, -1)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)


def build():
    labels, protos, geos = [], [], []
    def add(ch, top, bottom, img):
        labels.append(ch); geos.append((top, bottom)); protos.append(img)

    for ch, aspect, top, bottom, strokes in GLYPHS + HAND_ONLY:
        for stroke in (STROKE, STROKE * 1.5):          # regular and bold pen
            add(ch, top, bottom, render(aspect, top, bottom, strokes, stroke))
    for ch, aspect, top, bottom, strokes in GLYPHS + SERIF_ONLY:
        if not ch.isalnum():
            continue
        low = ch.islower()
        # book serif: broad-nib pen (thick verticals, thin horizontals) with feet
        add(ch, top, bottom, render(aspect, top, bottom, add_serifs(aspect, top, bottom, strokes, 0.22, low),
                                    STROKE * 1.15, thin=0.3))
        # typewriter: thin even pen, wide feet
        add(ch, top, bottom, render(aspect, top, bottom, add_serifs(aspect, top, bottom, strokes, 0.26, low),
                                    STROKE * 0.6))
    P = features(np.stack(protos)).astype(np.float32)                 # [R,441]
    mu = P.mean(0, keepdims=True)                                     # what all characters have in common
    P = P - mu
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    hl = np.array([(holes2 if os.environ.get('HOLES_V') == '2' else holes)(im) for im in protos], np.float32)          # holes counted on my own drawings
    g = np.concatenate([np.array(geos, np.float32), hl], axis=1)      # [R,4] top, bottom, holes, hole height
    lam = np.array([GEO_LAMBDA, GEO_LAMBDA, HOLE_LAMBDA, HOLE_Y_LAMBDA], np.float32)
    Wg = np.concatenate([2 * lam * g, -lam * np.ones_like(g)], axis=1)   # acts on [g, g^2]: -lam * (g - expected)^2
    bg = -(lam * g ** 2).sum(1)

    init = [numpy_helper.from_array(conv_filters(), "conv_w"),
            numpy_helper.from_array(P.T.copy(), "shape_w"),
            numpy_helper.from_array(mu.astype(np.float32), "mean_f"),
            numpy_helper.from_array(Wg.T.copy().astype(np.float32), "geo_w"),
            numpy_helper.from_array(bg.astype(np.float32), "geo_b")]
    corner_nodes = []
    if CORNER_W:
        i64 = lambda name, v: init.append(numpy_helper.from_array(np.array(v, np.int64), name))
        i64("k0", [0]); i64("k2", [2]); i64("k8", [8]); i64("ax1", [1])
        init.append(numpy_helper.from_array(np.array(CORNER_W, np.float32), "corner_w"))
        corner_nodes = [
            helper.make_node("Slice", ["r", "k0", "k8", "ax1"], ["e"]),
            helper.make_node("MaxPool", ["e"], ["m"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("Slice", ["m", "k2", "k8", "ax1"], ["m_hi"]),
            helper.make_node("Slice", ["m", "k0", "k2", "ax1"], ["m_lo"]),
            helper.make_node("Concat", ["m_hi", "m_lo"], ["m_turned"], axis=1),
            helper.make_node("Min", ["m", "m_turned"], ["corners"]),
            helper.make_node("Mul", ["corners", "corner_w"], ["corners_w"]),
            helper.make_node("Concat", ["r", "corners_w"], ["r2"], axis=1),
        ]
    nodes = [
        helper.make_node("Conv", ["x", "conv_w"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["r"]),
        *corner_nodes,
        helper.make_node("MaxPool" if POOL_MAX else "AveragePool", ["r2" if CORNER_W else "r"], ["p"],
                         kernel_shape=[POOL_K, POOL_K], strides=[POOL_S, POOL_S]),
        helper.make_node("Flatten", ["p"], ["f"]),
        helper.make_node("LpNormalization", ["f"], ["fn"], axis=1, p=2),
        helper.make_node("Sub", ["fn", "mean_f"], ["fc"]),
        helper.make_node("LpNormalization", ["fc"], ["fcn"], axis=1, p=2),
        helper.make_node("MatMul", ["fcn", "shape_w"], ["shape_score"]),
        helper.make_node("Mul", ["geo", "geo"], ["geo2"]),
        helper.make_node("Concat", ["geo", "geo2"], ["gcat"], axis=1),
        helper.make_node("MatMul", ["gcat", "geo_w"], ["g1"]),
        helper.make_node("Add", ["g1", "geo_b"], ["geo_score"]),
        helper.make_node("Add", ["shape_score", "geo_score"], ["scores"]),
    ]
    graph = helper.make_graph(
        nodes, "handwritten_ocr",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 1, SIZE, SIZE]),
         helper.make_tensor_value_info("geo", TensorProto.FLOAT, ["N", 4])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["N", len(labels)])], init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, HERE / OUT_NAME)
    (HERE / "labels.json").write_text(json.dumps(labels))
    n = conv_filters().size + P.size + mu.size + Wg.size + bg.size
    return labels, n


if __name__ == "__main__":
    labels, n = build()
    print(f"{len(set(labels))} characters, {len(labels)} rows, {n:,} weights -> {OUT_NAME} "
          f"({(HERE / OUT_NAME).stat().st_size / 1024:.0f} KB)")
