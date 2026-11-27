"""Single handwritten characters (EMNIST byclass, held-out part, 62 classes, 150 per class) scored with the
recogniser's rows. No text line here, so position on the line is not used."""
import numpy as np
import build, hw_byclass
from fit_weights import design
d = np.load("fit_rows.npz"); P, G, labels = d["P"], d["G"], d["labels"]
X, y = hw_byclass.load("heldout", per_class=150)
X = np.stack([build.normalize(build.deskew(x)) for x in X]); H = np.array([build.holes2(x) for x in X])
Z, _ = design(X, np.zeros((len(X), 4), np.float32), d["mean_f"])
sc = Z[:, :833] @ P.T - ((H[:, None, :] - G[None, :, 2:]) ** 2).sum(-1)
sc[:, ~np.array([l.isalnum() for l in labels])] = -9
pred = labels[sc.argmax(1)]
same = {frozenset(p) for p in ["Il", "l1", "I1", "O0", "o0", "Oo"]}
ok = lambda a, b: a == b or frozenset((a, b)) in same
print(f"real handwritten characters, held-out ({len(y)}): exact {100 * np.mean([ok(a, b) for a, b in zip(pred, y)]):.1f}%"
      f" | ignoring case {100 * np.mean([ok(a, b) or a.lower() == b.lower() for a, b in zip(pred, y)]):.1f}%   ({len(labels)} rows)")
