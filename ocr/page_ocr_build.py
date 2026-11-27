"""Build page_ocr.onnx: ONE file, page image in -> character boxes + characters out. Hand-written weights only.

  input    image  [1,1,H,W] float32, grey 0..255, dark text on light paper (any size)
  outputs  boxes  [K,4] float32  x1,y1,x2,y2 in pixels, in reading order
           chars  [K]   int64    Unicode code point
           scores [K]   float32
           line   [K]   int64    text-line number
           sep    [K]   int64    what comes before this character: 0 nothing, 1 a space, 2 a new line
           topk_chars / topk_scores [K,12]   the 12 best-scoring rows per character (for dictionary decoding)

Inside the graph:
  1. find text lines (rows that contain ink) and characters (ink columns within a line)   - tensor ops, no weights
  2. crop every character to 32x32 with RoiAlign, keeping its shape                       - no weights
  3. recognise it with the hand-written character network (same weights as chars.onnx, hole inputs unused)
  4. add `char_bias` (one hand-editable number per detector row) and pick the best row
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, onnx
from onnx import TensorProto as TP, helper as H, numpy_helper as NH

HERE = Path(__file__).resolve().parent
INK_T, SPACE = 0.45, 0.27
COL_F = float(os.environ.get('COL_F', 0.04))    # a column belongs to a character if its ink exceeds this share of the line height
COL_MIN = float(os.environ.get('COL_MIN', 1.0))


def build():
    env = dict(os.environ, HL="0", HY="0", OUT="chars_noholes.onnx")
    subprocess.run([sys.executable, str(HERE / "build.py")], env=env, check=True, capture_output=True)
    cls = onnx.load(HERE / "chars_noholes.onnx")
    labels = json.loads((HERE / "labels.json").read_text())
    init, nodes, uid = [], [], [0]

    def C(arr, name=None):
        name = name or f"k{len(init)}"
        init.append(NH.from_array(np.asarray(arr), name)); return name

    def N(op, ins, out=None, **kw):
        uid[0] += 1; out = out or f"t{uid[0]}"
        nodes.append(H.make_node(op, ins, [out], **kw)); return out

    f32 = lambda v: C(np.array(v, np.float32)); i64 = lambda v: C(np.array(v, np.int64))
    half, nhalf = f32(0.5), f32(-0.5)
    ax0, ax1, ax01 = i64([0]), i64([1]), i64([0, 1])
    fl = lambda t: N("Cast", [t], to=TP.FLOAT)
    un = lambda t, ax: N("Unsqueeze", [t, ax])
    BIG = i64([2 ** 31 - 1])

    # ---- 1. lines and characters -----------------------------------------------------------------
    # contrast: estimate the paper level and the ink level from the image itself (three rounds of
    # "split at the midpoint, average each side"), so grey, tinted or noisy backgrounds still work
    t = N("ReduceMean", ["image"], keepdims=0)
    for _ in range(3):
        dark = fl(N("Less", ["image", t])); light = N("Sub", [f32(1), dark])
        lo = N("Div", [N("ReduceSum", [N("Mul", ["image", dark])], keepdims=0), N("Max", [N("ReduceSum", [dark], keepdims=0), f32(1)])])
        hi = N("Div", [N("ReduceSum", [N("Mul", ["image", light])], keepdims=0), N("Max", [N("ReduceSum", [light], keepdims=0), f32(1)])])
        t = N("Mul", [N("Add", [lo, hi]), half])
    mix = float(os.environ.get("INK_MIX", 0.5))                      # ink level: between the darkest pixel and the average dark pixel
    black = N("Add", [N("Mul", [N("ReduceMin", ["image"], keepdims=0), f32(1 - mix)]), N("Mul", [lo, f32(mix)])])
    K = int(os.environ.get("LOCAL_BG", 0))
    if K:   # paper level per neighbourhood (smoothed local maximum), never darker than halfway to the global one:
            # handles gradients and uneven lighting
        sm = N("AveragePool", ["image"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], count_include_pad=0)
        mxp = N("MaxPool", [sm], kernel_shape=[K, K], pads=[K // 2] * 4)
        loc = N("AveragePool", [mxp], kernel_shape=[K, K], pads=[K // 2] * 4, count_include_pad=0)
        paper = N("Max", [loc, N("Mul", [N("Add", [hi, black]), half])])
    else:
        paper = hi
    ink4 = N("Clip", [N("Div", [N("Sub", [paper, "image"]), N("Max", [N("Sub", [paper, black]), f32(1)])]), f32(0), f32(1)], "ink4")
    B = N("Squeeze", [fl(N("Greater", [ink4, f32(INK_T)])), ax01], "B")                    # [H,W] 0/1
    shp = N("Shape", [B]); Hh = N("Gather", [shp, i64(0)]); Ww = N("Gather", [shp, i64(1)])
    ys = N("Range", [i64(0), Hh, i64(1)]); xs = N("Range", [i64(0), Ww, i64(1)])
    rowany = N("ReduceMax", [B], axes=[1], keepdims=0)                                     # [H]
    rp = N("Pad", [rowany, i64([1, 1])])
    d = N("Sub", [N("Slice", [rp, i64([1]), BIG, ax0]), N("Slice", [rp, i64([0]), i64([-1]), ax0])])
    ls = N("Squeeze", [N("NonZero", [N("Greater", [d, half])]), ax0], "line_start")        # [L]
    le = N("Squeeze", [N("NonZero", [N("Less", [d, nhalf])]), ax0], "line_end")
    ML = fl(N("And", [N("GreaterOrEqual", [un(ys, ax0), un(ls, ax1)]), N("Less", [un(ys, ax0), un(le, ax1)])]))  # [L,H]
    colthr = N("Max", [N("Mul", [fl(N("Sub", [le, ls])), f32(COL_F)]), f32(COL_MIN)])       # scales with text size
    G = N("Squeeze", [ink4, ax01])                                                         # grey ink: soft edges count less
    LC = fl(N("Greater", [N("MatMul", [ML, G]), un(colthr, ax1)]))
    LCp = N("Pad", [LC, i64([0, 1, 0, 1])])
    d2 = N("Sub", [N("Slice", [LCp, i64([1]), BIG, ax1]), N("Slice", [LCp, i64([0]), i64([-1]), ax1])])
    cs = N("NonZero", [N("Greater", [d2, half])]); ce = N("NonZero", [N("Less", [d2, nhalf])])   # [2,C]
    cl = N("Gather", [cs, i64(0)], "char_line", axis=0)
    x0 = N("Gather", [cs, i64(1)], axis=0); x1 = N("Gather", [ce, i64(1)], axis=0)         # x1 exclusive
    MX = fl(N("And", [N("GreaterOrEqual", [un(xs, ax0), un(x0, ax1)]), N("Less", [un(xs, ax0), un(x1, ax1)])]))  # [C,W]
    Rr = N("Mul", [N("MatMul", [MX, N("Transpose", [B])]), N("Gather", [ML, cl], axis=0)]) # [C,H] ink rows of each char
    Rb = fl(N("Greater", [Rr, half]))
    top = N("ArgMax", [Rb], axis=1, keepdims=0)
    bot = N("Add", [N("ArgMax", [Rb], axis=1, keepdims=0, select_last_index=1), i64(1)])
    # baseline of a line = the most common character bottom in it
    L = N("Gather", [N("Shape", [ls]), i64(0)])
    v01 = f32([0, 1])
    hist = N("MatMul", [N("Transpose", [N("OneHot", [cl, un(L, ax0), v01])]),
                        N("OneHot", [bot, un(N("Add", [Hh, i64(1)]), ax0), v01])])         # [L,H+1]
    base = N("ArgMax", [hist], axis=1, keepdims=0)
    ltop = fl(N("Gather", [ls, cl])); lbase = fl(N("Gather", [base, cl]))
    Hl = N("Max", [N("Sub", [lbase, ltop]), f32(4)])
    x0f, x1f, topf, botf = fl(x0), fl(x1), fl(top), fl(bot)
    g0 = N("Div", [N("Sub", [topf, ltop]), Hl]); g1 = N("Div", [N("Sub", [botf, ltop]), Hl])
    z = N("Mul", [g0, f32(0)])
    geo = N("Concat", [un(g0, ax1), un(g1, ax1), un(z, ax1), un(N("Add", [z, half]), ax1)], "geo", axis=1)

    # ---- 2. crop each character, shape kept, to 32x32 ------------------------------------------------
    w = N("Sub", [x1f, x0f]); h = N("Sub", [botf, topf]); side = N("Max", [w, h])
    sx0 = N("Sub", [N("Mul", [N("Add", [x0f, x1f]), half]), N("Mul", [side, half])])
    sy0 = N("Sub", [N("Mul", [N("Add", [topf, botf]), half]), N("Mul", [side, half])])
    rois = N("Concat", [un(sx0, ax1), un(sy0, ax1), un(N("Add", [sx0, side]), ax1), un(N("Add", [sy0, side]), ax1)], axis=1)
    roi = N("RoiAlign", [ink4, rois, N("Mul", [cl, i64(0)])], output_height=28, output_width=28, sampling_ratio=2,
            mode="avg", coordinate_transformation_mode="half_pixel")                      # [C,1,28,28]
    kk = C(((np.arange(28) + 0.5) / 28).astype(np.float32)[None, :])
    gx = N("Add", [un(sx0, ax1), N("Mul", [kk, un(side, ax1)])]); gy = N("Add", [un(sy0, ax1), N("Mul", [kk, un(side, ax1)])])
    m = f32(0.75)                                                                          # keep soft edges
    mx = fl(N("And", [N("Greater", [gx, un(N("Sub", [x0f, m]), ax1)]), N("Less", [gx, un(N("Add", [x1f, m]), ax1)])]))
    my = fl(N("And", [N("Greater", [gy, un(N("Sub", [topf, m]), ax1)]), N("Less", [gy, un(N("Add", [botf, m]), ax1)])]))
    crop = N("Mul", [N("Mul", [roi, N("Unsqueeze", [mx, i64([1, 2])])]), N("Unsqueeze", [my, i64([1, 3])])])
    N("Pad", [crop, i64([0, 0, 2, 2, 0, 0, 2, 2])], "x32")

    # ---- 3. the hand-written character network (copied from chars_noholes.onnx) ------------------------
    ren = lambda n: {"x": "x32", "geo": "geo", "": ""}.get(n, "cls_" + n)
    for t in cls.graph.initializer:
        t2 = onnx.TensorProto(); t2.CopyFrom(t); t2.name = "cls_" + t.name; init.append(t2)
    for nd in cls.graph.node:
        n2 = onnx.NodeProto(); n2.CopyFrom(nd); n2.name = ""
        del n2.input[:]; del n2.output[:]
        n2.input.extend(ren(i) for i in nd.input); n2.output.extend(ren(o) for o in nd.output); nodes.append(n2)

    # ---- 4. hand-editable bias, best row, outputs ------------------------------------------------------
    sc = N("Add", ["cls_scores", C(np.zeros((1, len(labels)), np.float32), "char_bias")])
    idx = N("ArgMax", [sc], axis=1, keepdims=0)
    N("Gather", [C(np.array([ord(c) for c in labels], np.int64), "row_chars"), idx], "chars")
    N("ReduceMax", [sc], "scores", axes=[1], keepdims=0)
    nodes.append(H.make_node("TopK", [sc, i64([12])], ["topk_scores", "topk_rows"], axis=1))   # best 12 rows per character
    N("Gather", ["row_chars", "topk_rows"], "topk_chars")
    N("Concat", [un(x0f, ax1), un(topf, ax1), un(x1f, ax1), un(botf, ax1)], "boxes", axis=1)
    N("Identity", [cl], "line")
    x1prev = N("Concat", [f32([-1e9]), N("Slice", [x1f, i64([0]), i64([-1]), ax0])], axis=0)
    clprev = N("Concat", [i64([-1]), N("Slice", [cl, i64([0]), i64([-1]), ax0])], axis=0)
    same = N("Equal", [cl, clprev])
    # inside numbers ("2,316") gaps are wider, so a space needs a bigger gap there
    num = N("Gather", [C(np.array([c in "0123456789,." for c in labels], np.float32), "row_is_numeric"), idx])
    numprev = N("Concat", [f32([0]), N("Slice", [num, i64([0]), i64([-1]), ax0])], axis=0)
    need = N("Add", [f32(SPACE), N("Mul", [N("Mul", [num, numprev]), f32(0.45 - SPACE)])])
    sp = N("And", [same, N("Greater", [N("Sub", [x0f, x1prev]), N("Mul", [Hl, need])])])
    N("Add", [N("Cast", [sp], to=TP.INT64), N("Mul", [N("Cast", [N("Not", [same])], to=TP.INT64), i64(2)])], "sep")

    graph = H.make_graph(nodes, "handwritten_page_ocr",
                         [H.make_tensor_value_info("image", TP.FLOAT, [1, 1, "H", "W"])],
                         [H.make_tensor_value_info("boxes", TP.FLOAT, ["K", 4]), H.make_tensor_value_info("chars", TP.INT64, ["K"]),
                          H.make_tensor_value_info("scores", TP.FLOAT, ["K"]), H.make_tensor_value_info("line", TP.INT64, ["K"]),
                          H.make_tensor_value_info("sep", TP.INT64, ["K"]),
                          H.make_tensor_value_info("topk_chars", TP.INT64, ["K", 12]),
                          H.make_tensor_value_info("topk_scores", TP.FLOAT, ["K", 12])], init)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)]); model.ir_version = 9
    onnx.checker.check_model(model)
    edits = HERE / "page_ocr_edits.json"
    if edits.exists():
        from edit_weights import apply_char_bias
        apply_char_bias(model, json.loads(edits.read_text()), labels)
    onnx.save(model, HERE / "page_ocr.onnx")
    n = sum(int(np.prod(t.dims)) for t in model.graph.initializer)
    print(f"page_ocr.onnx: {len(nodes)} operations, {n:,} weights, {(HERE / 'page_ocr.onnx').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    build()
