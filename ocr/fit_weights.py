"""Compute the recogniser's final layer by formula instead of drawing letters by hand.

  1. render every character in ~120 font faces (none of them used in any test), in a few degraded variants
  2. pass each through word_recognizer.onnx's own front end (crop, hole detection) and the fixed edge filters
  3. for each character, cluster its samples and add each cluster centre as a new matching row next to the
     hand-drawn ones. No gradient training.

Writes chars_fit.onnx + labels_fit.json; `RECOG=fit python two_stage_build.py recognizer` puts them in the model.
"""
import json, os, sys
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
from onnx import helper as H, numpy_helper as NH, TensorProto as TP
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import build
from fit_fonts import font_faces
from glyphs import GLYPHS, HAND_ONLY

HERE = Path(__file__).resolve().parent
CHARS = sorted(set(json.loads((HERE / "labels.json").read_text())))
GEO_SCALE = 0.3


def front_end():
    m = onnx.load(HERE / "word_recognizer.onnx")
    m.graph.output.extend([H.make_tensor_value_info("x32", TP.FLOAT, None), H.make_tensor_value_info("geo", TP.FLOAT, None)])
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])


def strip(font_file, idx, ch, cap=28, base=32, lowres=False, blur=0.0):
    probe = ImageFont.truetype(font_file, 100, index=idx)
    bb = probe.getbbox("H", anchor="ls"); cap100 = max(bb[3] - bb[1], 10)
    k = 0.5 if lowres else 1.0
    font = ImageFont.truetype(font_file, max(6, round(100 * cap * k / cap100)), index=idx)
    w = int(font.getlength(ch)) + 16
    im = Image.new("L", (w, round(44 * k)), 255)
    ImageDraw.Draw(im).text((8, round(base * k)), ch, font=font, fill=0, anchor="ls")
    if lowres: im = im.resize((w * 2, 44), Image.Resampling.LANCZOS)
    if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(im, np.float32)[None, None]


VARIANTS = [dict(), dict(lowres=True), dict(cap=25), dict(cap=31, base=33), dict(lowres=True, blur=0.7), dict(blur=1.0)]


def samples():
    sess = front_end(); faces = font_faces()
    X, Gf, y, grp = [], [], [], []
    for fi, (f, idx, name) in enumerate(faces):
        for ch in CHARS:
            for v in VARIANTS:
                try:
                    out = sess.run(["x32", "geo"], {"image": strip(f, idx, ch, **v)})
                except Exception:
                    continue
                if len(out[0]) != 7: continue                    # must be found as exactly one character
                X.append(out[0][0, 0]); Gf.append(out[1][0]); y.append(CHARS.index(ch)); grp.append(fi)
        if fi % 20 == 0: print(f"  {fi}/{len(faces)} faces, {len(y)} samples", flush=True)
    # my own stroke drawings count as extra "fonts" (hand-printed shapes)
    for ch, aspect, top, bottom, strokes in GLYPHS + HAND_ONLY:
        for pen in (build.STROKE, build.STROKE * 1.5):
            img = build.render(aspect, top, bottom, strokes, pen)
            X.append(img); Gf.append([top, bottom, *build.holes2(img)]); y.append(CHARS.index(ch)); grp.append(-1)
    return np.stack(X), np.array(Gf, np.float32), np.array(y), np.array(grp)


def design(X, Gf, mean_f=None):
    fn = build.features(X)                                           # same filters + pooling as the ONNX graph
    if mean_f is None: mean_f = fn.mean(0, keepdims=True)
    fc = fn - mean_f; fc /= np.maximum(np.linalg.norm(fc, axis=1, keepdims=True), 1e-6)
    return np.concatenate([fc, GEO_SCALE * Gf, GEO_SCALE * Gf ** 2, np.ones((len(X), 1), np.float32)], 1).astype(np.float64), mean_f


def solve(Z, y, lam):
    Y = np.eye(len(CHARS))[y]
    A = Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]); A[-1, -1] -= lam * len(Z)      # bias not penalised
    return np.linalg.solve(A, Z.T @ Y)


def cluster(V, k, iters=12, seed=0):
    """plain k-means: the k most typical variants of one character"""
    rng = np.random.default_rng(seed); k = min(k, len(V))
    C = V[rng.choice(len(V), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmin(((V[:, None] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            if (a == j).any(): C[j] = V[a == j].mean(0)
    return C[[j for j in range(k) if (a == j).any()]]


if __name__ == "__main__":
    K = int(os.environ.get("K", 8))
    cache = HERE / "fit_samples.npz"
    if cache.exists() and "--regen" not in sys.argv:
        d = np.load(cache); X, Gf, y, grp = d["X"], d["G"], d["y"], d["grp"]
    else:
        X, Gf, y, grp = samples(); np.savez_compressed(cache, X=X, G=Gf, y=y, grp=grp)
    print(len(y), "samples,", len(set(grp)) - 1, "font faces,", len(CHARS), "characters")
    base = onnx.load(HERE / "chars_word.onnx")                           # the hand-drawn rows stay
    T = {t.name: NH.to_array(t) for t in base.graph.initializer}
    labels = json.loads((HERE / "labels.json").read_text())
    Z, _ = design(X, Gf, T["mean_f"])
    fc, geo = Z[:, :833], Gf.astype(np.float64)
    lam = np.array([build.GEO_LAMBDA, build.GEO_LAMBDA, float(os.environ.get("HL2", 1.0)), float(os.environ.get("HL2", 1.0))])
    P, Gexp, lab = [], [], []
    use = grp >= 0                                                       # font samples only (drawings are already rows)
    for c, ch in enumerate(CHARS):
        sel = use & (y == c)
        if sel.sum() < 4: continue
        for centre in cluster(np.concatenate([fc[sel], 0.5 * geo[sel]], 1), K, seed=c):
            pf = centre[:833]; P.append(pf / np.linalg.norm(pf)); Gexp.append(centre[833:] / 0.5); lab.append(ch)
    n_font = len(lab)
    KH = int(os.environ.get("KH", 12))
    if KH:                                           # real handwritten characters (EMNIST byclass, fitting part only)
        import hw_byclass
        HX, hc = hw_byclass.load("fit", per_class=int(os.environ.get("HW_PER_CLASS", 400)))
        HX = np.stack([build.normalize(build.deskew(x)) for x in HX])            # straighten the slant, then 32x32
        holes_h = np.array([build.holes2(x) for x in HX])
        place = {}
        for ch, a_, top, bottom, st in GLYPHS: place.setdefault(ch, (top, bottom))   # where the character sits on a line
        Zh, _ = design(HX, np.zeros((len(HX), 4), np.float32), T["mean_f"])
        for c, ch in enumerate(sorted(set(hc))):
            sel = hc == ch
            for centre in cluster(np.concatenate([Zh[sel, :833], 0.5 * holes_h[sel]], 1), KH, seed=c):
                pf = centre[:833]; P.append(pf / np.linalg.norm(pf)); lab.append(ch)
                Gexp.append([*place[ch], *(centre[833:] / 0.5)])
    P, Gexp = np.array(P, np.float32), np.array(Gexp, np.float32)
    Wg = np.concatenate([2 * lam * Gexp, -lam * np.ones_like(Gexp)], 1).astype(np.float32); bg = -(lam * Gexp ** 2).sum(1).astype(np.float32)
    new = {"shape_w": np.concatenate([T["shape_w"], P.T], 1), "geo_w": np.concatenate([T["geo_w"], Wg.T], 1),
           "geo_b": np.concatenate([T["geo_b"], bg])}
    for t in base.graph.initializer:
        if t.name in new: t.CopyFrom(NH.from_array(np.ascontiguousarray(new[t.name]), t.name))
    labels = labels + lab
    del base.graph.output[0].type.tensor_type.shape.dim[1:]; base.graph.output[0].type.tensor_type.shape.dim.add().dim_value = len(labels)
    onnx.save(base, HERE / "chars_fit.onnx"); (HERE / "labels_fit.json").write_text(json.dumps(labels))
    allP = new["shape_w"].T; allG = (new["geo_w"][:4] / (2 * lam[:, None])).T
    np.savez_compressed(HERE / "fit_rows.npz", P=allP, G=allG, labels=np.array(labels), mean_f=T["mean_f"])
    print(f"chars_fit.onnx: {len(labels)} rows ({len(labels) - len(lab)} hand-drawn + {n_font} from fonts + {len(lab) - n_font} from handwriting)")
