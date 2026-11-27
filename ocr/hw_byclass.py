"""Real handwritten characters with upper/lower case kept apart (EMNIST byclass, 62 classes).
load("fit") = samples used to compute weights; load("heldout") = never used for fitting."""
import gzip
import numpy as np
D = "../data/handwriting/byclass/"

def load(split, per_class=None):
    with gzip.open(D + "emnist-byclass-test-images-idx3-ubyte.gz") as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28).transpose(0, 2, 1)   # stored transposed
    with gzip.open(D + "emnist-byclass-test-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    mp = dict(tuple(map(int, l.split())) for l in open(D + "emnist-byclass-mapping.txt") if l.strip())
    chars = np.array([chr(mp[int(v)]) for v in y])
    idx = np.arange(len(y)); sel = (idx % 5 != 0) if split == "fit" else (idx % 5 == 0)
    X, chars = X[sel], chars[sel]
    if per_class:
        keep = np.concatenate([np.flatnonzero(chars == c)[:per_class] for c in sorted(set(chars))])
        X, chars = X[keep], chars[keep]
    return X.astype(np.float32) / 255, chars
