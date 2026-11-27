"""Build detector.onnx: ONE file that finds and recognises characters on a page. All weights hand-written.

  inputs   image  [1,1,H,W] float32, grey 0..255, dark text on light paper
           scale  [1] float32 = 28 / (height of a capital letter in pixels)
  outputs  boxes  [K,4] float32  x1,y1,x2,y2 in input pixels
           chars  [K]   int64    Unicode code point of each character
           scores [K]   float32
           line_top [K] float32  y of the text-line window each character was found in (for grouping into lines)

How it works (every number is written by rule, nothing is trained):
  1. resize so capitals are 28 px tall; 9 edge/ink filters; ReLU; average pool      (same filters as chars.onnx)
  2. each character drawing, placed where it sits on a text line, becomes one sliding filter ("detector row");
     its response is divided by the local feature strength, so it is a match quality between 0 and 1
  3. plus a per-row bias (hand-tunable), best row per position, then built-in non-maximum suppression
"""
import json, os
from pathlib import Path
import numpy as np, onnx
from onnx import TensorProto as TP, helper as H, numpy_helper as NH
from PIL import Image

from build import render, conv_filters, STROKE
from glyphs import GLYPHS, HAND_ONLY

HERE = Path(__file__).resolve().parent
CAP, MT, WIN_H, MX = 28, 4, 44, 3            # capital height, top margin, window height, side margin (px)
PK, PS = (8, 4), (int(os.environ.get("VSTEP", 4)), 2)   # pooling window and step (rows, cols)
ROWS = (WIN_H - PK[0]) // PS[0] + 1          # 10 feature rows per window
GAMMA = float(os.environ.get("GAMMA", 0.0))  # how much "what makes this character different" counts
EPS = float(os.environ.get("EPS", 0.3))      # keeps blank paper from matching anything
SCORE_T = float(os.environ.get("SCORE_T", 0.45))
MIN_Q = float(os.environ.get("MIN_Q", 0.7))        # a match must be at least this good to count
IOU_T = float(os.environ.get("IOU_T", 0.2))


def window(aspect, top, bottom, strokes, stroke):
    """The drawing at line scale, sitting at its place between cap line and descender, plus blank margins."""
    raw = render(aspect, top, bottom, strokes, stroke, raw=True)
    ys, xs = np.where(raw > 0.25)
    raw = raw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h = max(2, round((bottom - top) * CAP)); w = max(2, round(h * raw.shape[1] / raw.shape[0]))
    g = np.asarray(Image.fromarray((raw * 255).astype(np.uint8)).resize((w, h), Image.Resampling.LANCZOS), np.float32) / 255
    W = 2 * int(np.ceil((w + 2 * MX) / 2))
    img = np.zeros((WIN_H, W), np.float32)
    y0 = MT + round(top * CAP); x0 = (W - w) // 2
    g = g[:WIN_H - y0]
    img[y0:y0 + g.shape[0], x0:x0 + w] = g
    return img, (x0, y0, x0 + w, y0 + g.shape[0])


def feats(img):
    """edge filters -> ReLU -> average pool, on one grey image [H,W] -> [9,rows,cols]"""
    w = conv_filters()[:, 0]
    xp = np.pad(img, 1)
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3))
    c = np.maximum(np.einsum("hwij,kij->khw", win, w), 0)
    pw = np.lib.stride_tricks.sliding_window_view(c, PK, axis=(1, 2))[:, ::PS[0], ::PS[1]]
    return pw.mean((-1, -2))


def build():
    rows = []
    for ch, aspect, top, bottom, strokes in GLYPHS + HAND_ONLY:
        for stroke in ((STROKE, STROKE * 1.5) if ch.isalnum() else (STROKE,)):
            img, box = window(aspect, top, bottom, strokes, stroke)
            f = feats(img)
            rows.append(dict(ch=ch, f=f / np.linalg.norm(f), W=img.shape[1], box=box, wc=f.shape[2]))
    groups = {}
    for r in rows:
        groups.setdefault(r["wc"], []).append(r)
    widths = sorted(groups)
    init, nodes, qs, order = [], [], [], []
    C = lambda name, arr: init.append(NH.from_array(np.asarray(arr), name)) or name
    C("c255", np.float32(255)); C("inv255", np.float32(1 / 255)); C("one2", np.ones(2, np.float32))
    C("conv_w", conv_filters()); C("eps", np.float32(EPS))
    nodes += [H.make_node("Sub", ["c255", "image"], ["inv"]), H.make_node("Mul", ["inv", "inv255"], ["ink"]),
              H.make_node("Concat", ["one2", "scale", "scale"], ["sc4"], axis=0),
              H.make_node("Resize", ["ink", "", "sc4"], ["inkr"], mode="linear"),
              H.make_node("Conv", ["inkr", "conv_w"], ["c"], pads=[1, 1, 1, 1]), H.make_node("Relu", ["c"], ["r"]),
              H.make_node("AveragePool", ["r"], ["F"], kernel_shape=list(PK), strides=list(PS)),
              H.make_node("Mul", ["F", "F"], ["F2"])]
    for wc in widths:
        g = groups[wc]
        K = np.stack([r["f"] for r in g])                                  # [Rg,9,10,wc]
        mu = K.mean(0, keepdims=True) if len(g) >= 3 else 0 * K[:1]
        K = (1 + GAMMA) * K - GAMMA * mu                                   # match + what sets it apart from same-width rows
        pl = (wc - 1) // 2; pads = [0, pl, 0, wc - 1 - pl]
        C(f"K{wc}", K.astype(np.float32)); C(f"O{wc}", np.ones((1, 9, ROWS, wc), np.float32))
        nodes += [H.make_node("Conv", ["F", f"K{wc}"], [f"S{wc}"], pads=pads),
                  H.make_node("Conv", ["F2", f"O{wc}"], [f"N{wc}"], pads=pads),
                  H.make_node("Add", [f"N{wc}", "eps"], [f"Ne{wc}"]), H.make_node("Sqrt", [f"Ne{wc}"], [f"D{wc}"]),
                  H.make_node("Div", [f"S{wc}", f"D{wc}"], [f"cos{wc}"]),              # match quality, 0..1
                  H.make_node("Add", [f"cos{wc}", f"row_bias_{wc}"], [f"cb{wc}"]),       # + hand-set bias per row
                  H.make_node("Sub", [f"cb{wc}", "min_quality"], [f"cq{wc}"]), H.make_node("Relu", [f"cq{wc}"], [f"g{wc}"]),
                  H.make_node("Mul", [f"g{wc}", f"S{wc}"], [f"Q{wc}"])]                  # x how much ink it explains
        C(f"row_bias_{wc}", np.zeros((1, len(g), 1, 1), np.float32))
        qs.append(f"Q{wc}")
        for r in g:
            x_start = -pl * PS[1]
            order.append(dict(ch=r["ch"], x1=x_start + r["box"][0], y1=r["box"][1], x2=x_start + r["box"][2],
                              y2=r["box"][3], wx1=x_start + MX - 1, wx2=x_start + r["W"] - MX + 1))
    R = len(order)
    col = lambda k: np.array([o[k] for o in order], np.float32)
    C("min_quality", np.float32(MIN_Q))
    for k in ("x1", "y1", "x2", "y2", "wx1", "wx2"):
        C("off_" + k, col(k))
    C("codes", np.array([ord(o["ch"]) for o in order], np.int64))
    C("i0", np.int64(0)); C("i1", np.int64(1)); C("ix1", np.array(1, np.int64)); C("ix2", np.array(2, np.int64))
    C("sy", np.float32(PS[0])); C("sx", np.float32(PS[1])); C("zero", np.float32(0)); C("winh", np.float32(WIN_H))
    C("flat", np.array([-1], np.int64)); C("s11n", np.array([1, 1, -1], np.int64)); C("ax0", np.array([0], np.int64))
    C("ax1", np.array([1], np.int64)); C("maxout", np.array([20000], np.int64))
    C("iou", np.array([IOU_T], np.float32)); C("thr", np.array([SCORE_T], np.float32))
    C("sel_col", np.array([2], np.int64))
    nodes += [
        H.make_node("Concat", qs, ["Q"], axis=1),
        H.make_node("ReduceMax", ["Q"], ["best"], axes=[1], keepdims=0),            # [1,Ho,Wo]
        H.make_node("ArgMax", ["Q"], ["idx"], axis=1, keepdims=0),
        H.make_node("Reshape", ["best", "s11n"], ["scores3"]), H.make_node("Reshape", ["idx", "flat"], ["idxf"]),
        H.make_node("Reshape", ["best", "flat"], ["scoresf"]),
        H.make_node("Shape", ["best"], ["shp"]),
        H.make_node("Gather", ["shp", "ix1"], ["Ho"]), H.make_node("Gather", ["shp", "ix2"], ["Wo"]),
        H.make_node("Range", ["i0", "Ho", "i1"], ["ri"]), H.make_node("Range", ["i0", "Wo", "i1"], ["rj"]),
        H.make_node("Cast", ["ri"], ["rif"], to=TP.FLOAT), H.make_node("Cast", ["rj"], ["rjf"], to=TP.FLOAT),
        H.make_node("Mul", ["rif", "sy"], ["ypx"]), H.make_node("Mul", ["rjf", "sx"], ["xpx"]),
        H.make_node("Unsqueeze", ["ypx", "ax1"], ["ycol"]), H.make_node("Unsqueeze", ["xpx", "ax0"], ["xrow"]),
        H.make_node("Mul", ["xrow", "zero"], ["x0"]), H.make_node("Mul", ["ycol", "zero"], ["y0"]),
        H.make_node("Add", ["ycol", "x0"], ["Yg"]), H.make_node("Add", ["xrow", "y0"], ["Xg"]),
        H.make_node("Reshape", ["Yg", "flat"], ["Y"]), H.make_node("Reshape", ["Xg", "flat"], ["X"]),
    ]
    for k in ("x1", "y1", "x2", "y2", "wx1", "wx2"):
        nodes.append(H.make_node("Gather", ["off_" + k, "idxf"], ["g_" + k]))
        nodes.append(H.make_node("Add", ["X" if "x" in k else "Y", "g_" + k], ["b_" + k]))
    nodes += [
        H.make_node("Add", ["Y", "winh"], ["Yb"]),
        # suppression uses full-line-height boxes, so it only compares horizontal overlap within a line
        H.make_node("Unsqueeze", ["Y", "ax1"], ["n0"]), H.make_node("Unsqueeze", ["b_wx1", "ax1"], ["n1"]),
        H.make_node("Unsqueeze", ["Yb", "ax1"], ["n2"]), H.make_node("Unsqueeze", ["b_wx2", "ax1"], ["n3"]),
        H.make_node("Concat", ["n0", "n1", "n2", "n3"], ["nb"], axis=1), H.make_node("Unsqueeze", ["nb", "ax0"], ["nb3"]),
        H.make_node("NonMaxSuppression", ["nb3", "scores3", "maxout", "iou", "thr"], ["sel"]),
        H.make_node("Gather", ["sel", "sel_col"], ["selc"], axis=1), H.make_node("Reshape", ["selc", "flat"], ["keep"]),
        H.make_node("Unsqueeze", ["b_x1", "ax1"], ["o0"]), H.make_node("Unsqueeze", ["b_y1", "ax1"], ["o1"]),
        H.make_node("Unsqueeze", ["b_x2", "ax1"], ["o2"]), H.make_node("Unsqueeze", ["b_y2", "ax1"], ["o3"]),
        H.make_node("Concat", ["o0", "o1", "o2", "o3"], ["ob"], axis=1),
        H.make_node("Gather", ["ob", "keep"], ["obk"], axis=0), H.make_node("Div", ["obk", "scale"], ["boxes"]),
        H.make_node("Gather", ["idxf", "keep"], ["rowk"]), H.make_node("Gather", ["codes", "rowk"], ["chars"]),
        H.make_node("Gather", ["scoresf", "keep"], ["scores"]),
        H.make_node("Gather", ["Y", "keep"], ["Yk"]), H.make_node("Div", ["Yk", "scale"], ["line_top"]),
    ]
    graph = H.make_graph(nodes, "handwritten_detector",
                         [H.make_tensor_value_info("image", TP.FLOAT, [1, 1, "H", "W"]),
                          H.make_tensor_value_info("scale", TP.FLOAT, [1])],
                         [H.make_tensor_value_info("boxes", TP.FLOAT, ["K", 4]),
                          H.make_tensor_value_info("chars", TP.INT64, ["K"]),
                          H.make_tensor_value_info("scores", TP.FLOAT, ["K"]),
                          H.make_tensor_value_info("line_top", TP.FLOAT, ["K"])], init)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)]); model.ir_version = 9
    onnx.checker.check_model(model)
    out = HERE / os.environ.get("OUT", "detector.onnx")
    onnx.save(model, out)
    (HERE / "detector_rows.json").write_text(json.dumps(
        {str(wc): [r["ch"] for r in groups[wc]] for wc in widths}, indent=0))
    if (HERE / "hand_edits.json").exists() and out.name == "detector.onnx":      # keep biases set by hand
        from edit_weights import apply_biases
        apply_biases(model, json.loads((HERE / "hand_edits.json").read_text())); onnx.save(model, out)
    n = sum(int(np.prod(i.dims)) for i in model.graph.initializer)
    print(f"{R} detector rows, {len(widths)} widths, {n:,} weights -> {out.name} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()
