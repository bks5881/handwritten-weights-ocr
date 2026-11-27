"""Test on real handwriting: EMNIST letters (case-insensitive, 26 classes) and MNIST digits.
  python eval_hw.py dev|heldout     (uses chars_nopos.onnx: no text line, so no position input)"""
import json, sys
from collections import Counter
import numpy as np, onnxruntime as ort
import os
from build import normalize, holes, deskew
DESKEW = os.environ.get('DESKEW', '1') == '1'
from hw_data import load

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
labels = json.load(open("labels.json"))
sess = ort.InferenceSession("chars_nopos.onnx", providers=["CPUExecutionProvider"])
for name, n in (("letters", 2600), ("digits", 2000)):
    xs, ys = load(name, split)
    step = len(ys) // n
    xs, ys = xs[::step][:n], ys[::step][:n]            # spread evenly over all classes
    X = np.stack([normalize(deskew(x) if DESKEW else x) for x in xs])
    geo = np.array([[0, 1, *holes(x)] for x in X], np.float32)
    sc = sess.run(None, {"x": X[:, None], "geo": geo})[0]
    ok_rows = np.array([(l.isalpha() if name == "letters" else l.isdigit()) for l in labels])
    sc[:, ~ok_rows] = -1e9
    pred = [labels[i].lower() for i in sc.argmax(1)]
    same = lambda a, b: a == b or {a, b} == {"i", "l"}
    acc = np.mean([same(a, b) for a, b in zip(pred, ys)])
    conf = Counter((b, a) for a, b in zip(pred, ys) if not same(a, b))
    per = {c: np.mean([same(a, b) for a, b in zip(pred, ys) if b == c]) for c in sorted(set(ys))}
    print(f"{name} ({split}, {len(ys)}): {100 * acc:.1f}% correct")
    print("  per class:", " ".join(f"{c}{100 * v:.0f}" for c, v in per.items()))
    print("  mistakes:", " ".join(f"{a}->{b}x{k}" for (a, b), k in conf.most_common(22)))
