"""Build the two-model OCR, the way standard OCR systems are organised. All weights are hand-written.

text_detector.onnx      page -> where the words are
  input   image    [1,1,H,W] float32 grey 0..255, dark text on light paper
  outputs word_map [1,1,H,W] 1 where a word is (letters of one word are joined into one blob, at any text size)
          ink      [1,1,H,W] contrast-normalised ink, 0 = paper, 1 = ink
  Post-processing (connected blobs -> word boxes) is in ocr2.py, as with any detector.

word_recognizer.onnx    one word image -> its text
  input   image  [1,1,44,W] float32 grey 0..255: the word scaled so capitals are 28 px tall,
                 capital top at row 4, baseline at row 32 (ocr2.py prepares this from the detector output)
  outputs chars [T] code points, scores [T], sep [T] (1 = a space before this character),
          topk_chars / topk_scores [T,12] runner-up guesses per position, boxes [T,4] inside the word image
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, onnx
from onnx import TensorProto as TP, helper as H, numpy_helper as NH

HERE = Path(__file__).resolve().parent
E = lambda k, d: float(os.environ.get(k, d))


class G:
    """tiny helper for writing ONNX graphs by hand"""
    def __init__(self):
        self.init, self.nodes, self.n = [], [], 0
    def C(self, arr, name=None):
        name = name or f"k{len(self.init)}"; self.init.append(NH.from_array(np.asarray(arr), name)); return name
    def N(self, op, ins, out=None, **kw):
        self.n += 1; out = out or f"t{self.n}"; self.nodes.append(H.make_node(op, ins, [out], **kw)); return out
    def f(self, v): return self.C(np.array(v, np.float32))
    def i(self, v): return self.C(np.array(v, np.int64))
    def fl(self, t): return self.N("Cast", [t], to=TP.FLOAT)
    def un(self, t, ax): return self.N("Unsqueeze", [t, self.i(ax)])
    def save(self, name, ins, outs):
        g = H.make_graph(self.nodes, name, ins, outs, self.init)
        m = H.make_model(g, opset_imports=[H.make_opsetid("", 17)]); m.ir_version = 9
        onnx.checker.check_model(m); onnx.save(m, HERE / f"{name}.onnx")
        w = sum(int(np.prod(t.dims)) for t in m.graph.initializer)
        print(f"{name}.onnx: {len(self.nodes)} operations, {w:,} weights, {(HERE / f'{name}.onnx').stat().st_size / 1024:.0f} KB")


def contrast(g, mix=0.5):
    """paper level and ink level estimated from the image itself -> ink in 0..1"""
    half = g.f(0.5); t = g.N("ReduceMean", ["image"], keepdims=0)
    for _ in range(3):
        dark = g.fl(g.N("Less", ["image", t])); light = g.N("Sub", [g.f(1), dark])
        lo = g.N("Div", [g.N("ReduceSum", [g.N("Mul", ["image", dark])], keepdims=0), g.N("Max", [g.N("ReduceSum", [dark], keepdims=0), g.f(1)])])
        hi = g.N("Div", [g.N("ReduceSum", [g.N("Mul", ["image", light])], keepdims=0), g.N("Max", [g.N("ReduceSum", [light], keepdims=0), g.f(1)])])
        t = g.N("Mul", [g.N("Add", [lo, hi]), half])
    black = g.N("Add", [g.N("Mul", [g.N("ReduceMin", ["image"], keepdims=0), g.f(1 - mix)]), g.N("Mul", [lo, g.f(mix)])])
    return g.N("Clip", [g.N("Div", [g.N("Sub", [hi, "image"]), g.N("Max", [g.N("Sub", [hi, black]), g.f(1)])]), g.f(0), g.f(1)], "ink")


def build_detector():
    g = G()
    ink = contrast(g)
    I = g.fl(g.N("Greater", [ink, g.f(0.45)]))
    odd = lambda v: 2 * int(round(v / 2)) + 1
    mp = lambda x, kh, kw: g.N("MaxPool", [x], kernel_shape=[kh, kw], pads=[kh // 2, kw // 2, kh // 2, kw // 2])
    # line height is estimated on a copy squeezed 4x sideways: it only needs vertical detail, and it is 4x cheaper
    Iq = g.N("MaxPool", [I], kernel_shape=[1, 4], strides=[1, 4], ceil_mode=1)
    band = mp(Iq, 1, 41)                                  # text-line bands: ink smeared far sideways
    KS = [8, 10, 13, 16, 20, 25, 32, 40, 50, 63, 80, 100]  # line-height classes (pixels)
    level, er, prev = None, g.N("Neg", [band]), 1         # er = -(band eroded so far)
    for k in KS:
        k = odd(k)
        er = mp(er, k - prev + 1, 1); prev = k            # erosion by k, built on the previous one
        opened = g.N("Neg", [er])
        for part in ([k] if k <= 31 else [31] * ((k - 1) // 30) + [k - 30 * ((k - 1) // 30)]):
            opened = mp(opened, part, 1)                  # grow back: keeps only bands at least k pixels tall
        level = opened if level is None else g.N("Add", [level, opened])
    level = mp(level, 1, 21)                              # a line keeps the tallest estimate found along it
    level = g.N("Resize", [level, "", "", g.N("Shape", ["image"])], mode="nearest")   # back to full width
    word = g.N("Mul", [I, g.fl(g.N("Less", [level, g.f(0.5)]))])       # tiny marks: keep as they are
    for j, k in enumerate(KS, start=1):
        rep = k * 1.12                                    # typical line height in this class
        smear = mp(mp(I, odd(E("VSMEAR", 0.10) * rep), 1), 1, odd(E("HSMEAR", 0.17) * rep))   # joins letters, not words
        sel = g.fl(g.N("Less", [g.N("Abs", [g.N("Sub", [level, g.f(j)])]), g.f(0.5)]))
        word = g.N("Add", [word, g.N("Mul", [smear, sel])])
    g.N("Identity", [word], "word_map")
    io = lambda n: H.make_tensor_value_info(n, TP.FLOAT, [1, 1, "H", "W"])
    g.save("text_detector", [io("image")], [io("word_map"), io("ink")])


def build_recognizer():
    env = dict(os.environ, HOLES_V="2", HL=str(E("HL2", 1.0)), HY=str(E("HL2", 1.0)), OUT="chars_word.onnx")
    subprocess.run([sys.executable, str(HERE / "build.py")], env=env, check=True, capture_output=True)
    fit = os.environ.get("RECOG", "fit" if (HERE / "chars_fit.onnx").exists() else "drawn") == "fit"
    cls = onnx.load(HERE / ("chars_fit.onnx" if fit else "chars_word.onnx"))     # final layer: computed by formula, or hand-drawn
    labels = json.loads((HERE / ("labels_fit.json" if fit else "labels.json")).read_text())
    g = G(); N, f, i, fl, un = g.N, g.f, g.i, g.fl, g.un
    half, nhalf, BIG = f(0.5), f(-0.5), i([2 ** 31 - 1])
    ink4 = N("Mul", [N("Sub", [f(255), "image"]), f(1 / 255)], "ink4")                     # [1,1,44,W]
    Gm = N("Squeeze", [ink4, i([0, 1])]); B = fl(N("Greater", [Gm, f(0.45)]))               # [44,W]
    shp = N("Shape", [B]); Hh = N("Gather", [shp, i(0)]); Ww = N("Gather", [shp, i(1)])
    xs = N("Range", [i(0), Ww, i(1)])
    # characters = runs of columns that contain ink
    col = fl(N("Greater", [N("ReduceSum", [Gm, i([0])], keepdims=0), f(E("COL_T", 1.2))]))  # [W]
    cp = N("Pad", [col, i([1, 1])])
    d = N("Sub", [N("Slice", [cp, i([1]), BIG, i([0])]), N("Slice", [cp, i([0]), i([-1]), i([0])])])
    x0 = N("Squeeze", [N("NonZero", [N("Greater", [d, half])]), i([0])])
    x1 = N("Squeeze", [N("NonZero", [N("Less", [d, nhalf])]), i([0])])
    # split-and-compare, two levels deep: a box is also cut at its thinnest column (within its middle half), and
    # each half once more. Whole, halves and quarters are all recognised below; the best-scoring reading wins.
    xw0, xw1 = x0, x1; xw0f, xw1f = fl(x0), fl(x1); T1 = N("Shape", [x0])
    colsum = un(N("ReduceSum", [Gm, i([0])], keepdims=0), [0]); xsf = un(fl(xs), [0])

    def cut(a, b):                                    # thinnest column in the middle half of [a, b)
        af, bf = fl(a), fl(b); q = N("Mul", [N("Sub", [bf, af]), f(0.25)])
        out = fl(N("Or", [N("Less", [xsf, un(N("Add", [af, q]), [1])]), N("Greater", [xsf, un(N("Sub", [bf, q]), [1])])]))
        return N("ArgMin", [N("Add", [colsum, N("Mul", [out, f(1e6)])])], axis=1, keepdims=0)

    c = cut(xw0, xw1); cl_ = cut(xw0, c); cr_ = cut(c, xw1)
    # 7 groups: whole, left, right, left-left, left-right, right-left, right-right
    x0 = N("Concat", [xw0, xw0, c, xw0, cl_, c, cr_], axis=0); x1 = N("Concat", [xw1, c, xw1, cl_, c, cr_, xw1], axis=0)
    MX = fl(N("And", [N("GreaterOrEqual", [un(xs, [0]), un(x0, [1])]), N("Less", [un(xs, [0]), un(x1, [1])])]))
    Rb = fl(N("Greater", [N("MatMul", [MX, N("Transpose", [B])]), half]))                  # [T,44] ink rows per character
    top = N("ArgMax", [Rb], axis=1, keepdims=0)
    bot = N("Add", [N("ArgMax", [Rb], axis=1, keepdims=0, select_last_index=1), i(1)])
    x0f, x1f, topf, botf = fl(x0), fl(x1), fl(top), fl(bot)
    # crop each character to 32x32, shape kept
    w = N("Sub", [x1f, x0f]); h = N("Sub", [botf, topf]); side = N("Max", [w, h])
    sx0 = N("Sub", [N("Mul", [N("Add", [x0f, x1f]), half]), N("Mul", [side, half])])
    sy0 = N("Sub", [N("Mul", [N("Add", [topf, botf]), half]), N("Mul", [side, half])])
    rois = N("Concat", [un(sx0, [1]), un(sy0, [1]), un(N("Add", [sx0, side]), [1]), un(N("Add", [sy0, side]), [1])], axis=1)
    roi = N("RoiAlign", [ink4, rois, N("Mul", [x0, i(0)])], output_height=28, output_width=28, sampling_ratio=2,
            mode="avg", coordinate_transformation_mode="half_pixel")
    kk = g.C(((np.arange(28) + 0.5) / 28).astype(np.float32)[None, :])
    gx = N("Add", [un(sx0, [1]), N("Mul", [kk, un(side, [1])])]); gy = N("Add", [un(sy0, [1]), N("Mul", [kk, un(side, [1])])])
    m = f(0.75)
    mx = fl(N("And", [N("Greater", [gx, un(N("Sub", [x0f, m]), [1])]), N("Less", [gx, un(N("Add", [x1f, m]), [1])])]))
    my = fl(N("And", [N("Greater", [gy, un(N("Sub", [topf, m]), [1])]), N("Less", [gy, un(N("Add", [botf, m]), [1])])]))
    crop = N("Mul", [N("Mul", [roi, un(mx, [1, 2])]), un(my, [1, 3])])
    x32 = N("Pad", [crop, i([0, 0, 2, 2, 0, 0, 2, 2])], "x32")
    # holes: flood the background in from the border, 40 steps; white that is not reached is a hole
    free = N("Sub", [f(1), fl(N("Greater", [x32, half]))])
    border = np.zeros((1, 1, 32, 32), np.float32); border[..., 0, :] = border[..., -1, :] = border[..., :, 0] = border[..., :, -1] = 1
    seed = N("Mul", [free, g.C(border)])
    for _ in range(40):
        grown = N("Max", [seed, N("MaxPool", [seed], kernel_shape=[3, 1], pads=[1, 0, 1, 0]),
                          N("MaxPool", [seed], kernel_shape=[1, 3], pads=[0, 1, 0, 1])])
        seed = N("Mul", [grown, free])
    hole = N("Sub", [free, seed])
    tm = np.zeros((1, 1, 32, 32), np.float32); tm[..., :16, :] = 0.01
    bm = np.zeros((1, 1, 32, 32), np.float32); bm[..., 16:, :] = 0.01
    ht = N("ReduceSum", [N("Mul", [hole, g.C(tm)]), i([1, 2, 3])], keepdims=0)
    hb = N("ReduceSum", [N("Mul", [hole, g.C(bm)]), i([1, 2, 3])], keepdims=0)
    # position on the line is known by construction: capital top at row 4, capitals 28 px tall
    g0 = N("Mul", [N("Sub", [topf, f(4)]), f(1 / 28)]); g1 = N("Mul", [N("Sub", [botf, f(4)]), f(1 / 28)])
    N("Concat", [un(g0, [1]), un(g1, [1]), un(ht, [1]), un(hb, [1])], "geo", axis=1)
    # the hand-written character network
    ren = lambda n: {"x": "x32", "geo": "geo", "": ""}.get(n, "cls_" + n)
    for t in cls.graph.initializer:
        t2 = onnx.TensorProto(); t2.CopyFrom(t); t2.name = "cls_" + t.name; g.init.append(t2)
    for nd in cls.graph.node:
        n2 = onnx.NodeProto(); n2.CopyFrom(nd); n2.name = ""; del n2.input[:]; del n2.output[:]
        n2.input.extend(ren(a) for a in nd.input); n2.output.extend(ren(o) for o in nd.output); g.nodes.append(n2)
    sc3 = N("Add", ["cls_scores", g.C(np.zeros((1, len(labels)), np.float32), "char_bias")])     # [3T,R]
    best3 = N("ReduceMax", [sc3], axes=[1], keepdims=0)
    a0 = i([0])
    part = lambda t, k: N("Slice", [t, N("Mul", [T1, i([k])]), N("Mul", [T1, i([k + 1])]), a0])
    bW, bL, bR, bLL, bLR, bRL, bRR = (part(best3, k) for k in range(7))
    wid = fl(N("Sub", [x1, x0])); wW, wL, wR = part(wid, 0), part(wid, 1), part(wid, 2)
    minw = g.C(np.float32(E("SPLIT_W", 16)), "split_min_width"); margin = g.C(np.float32(E("SPLIT_M", 0.15)), "split_margin")
    mean2 = lambda a, b: N("Mul", [N("Add", [a, b]), half])

    cutmax = g.C(np.float32(E("CUT_MAX", 4.5)), "split_max_ink")     # a real join between letters is thin
    csum1 = N("Squeeze", [colsum, i([0])])

    def better(w, whole, a, b, at):                   # wide enough, thin at the cut, and the two parts read better?
        thin = N("Less", [N("Gather", [csum1, at]), cutmax])
        return N("And", [N("And", [N("Greater", [w, minw]), thin]), N("Greater", [N("Sub", [mean2(a, b), whole]), margin])])

    sL = better(wL, bL, bLL, bLR, cl_); sR = better(wR, bR, bRL, bRR, cr_)
    vL = N("Where", [sL, mean2(bLL, bLR), bL]); vR = N("Where", [sR, mean2(bRL, bRR), bR])
    sW = better(wW, bW, vL, vR, c)
    AND = lambda a, b: N("And", [a, b]); NOT = lambda a: N("Not", [a])
    keep = N("Concat", [NOT(sW), AND(sW, NOT(sL)), AND(sW, NOT(sR)), AND(sW, sL), AND(sW, sL), AND(sW, sR), AND(sW, sR)], axis=0)
    comp = lambda t: N("Compress", [t, keep], axis=0)
    kx0, kx1, kt, kb, ksc = comp(x0f), comp(x1f), comp(topf), comp(botf), comp(sc3)
    g.nodes.append(H.make_node("TopK", [kx0, N("Shape", [kx0])], ["_sorted_x0", "order"], axis=0, largest=0))   # left to right
    srt = lambda t: N("Gather", [t, "order"], axis=0)
    x0f, x1f, topf, botf, sc = srt(kx0), srt(kx1), srt(kt), srt(kb), srt(ksc)
    idx = N("ArgMax", [sc], axis=1, keepdims=0)
    N("Gather", [g.C(np.array([ord(c) for c in labels], np.int64), "row_chars"), idx], "chars")
    N("ReduceMax", [sc], "scores", axes=[1], keepdims=0)
    g.nodes.append(H.make_node("TopK", [sc, i([12])], ["topk_scores", "topk_rows"], axis=1))
    N("Gather", ["row_chars", "topk_rows"], "topk_chars")
    N("Concat", [un(x0f, [1]), un(topf, [1]), un(x1f, [1]), un(botf, [1])], "boxes", axis=1)
    x1prev = N("Concat", [f([-1e9]), N("Slice", [x1f, i([0]), i([-1]), i([0])])], axis=0)
    gap = N("Sub", [x0f, x1prev])
    N("Cast", [N("And", [N("Greater", [gap, f(E("SEP", 0.33) * 28)]), N("Less", [gap, f(1e8)])])], "sep", to=TP.INT64)
    v = lambda n, t, s: H.make_tensor_value_info(n, t, s)
    g.save("word_recognizer", [v("image", TP.FLOAT, [1, 1, 44, "W"])],
           [v("chars", TP.INT64, ["T"]), v("scores", TP.FLOAT, ["T"]), v("sep", TP.INT64, ["T"]),
            v("topk_chars", TP.INT64, ["T", 12]), v("topk_scores", TP.FLOAT, ["T", 12]), v("boxes", TP.FLOAT, ["T", 4])])


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("both", "detector"): build_detector()
    if which in ("both", "recognizer"): build_recognizer()
