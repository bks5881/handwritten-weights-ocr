"""Real handwriting test data: EMNIST letters (26 classes, upper and lower case mixed) and MNIST digits.
Even rows = 'dev' (looked at while redrawing), odd rows = 'heldout' (run once at the end)."""
import io
import numpy as np, pyarrow.parquet as pq
from PIL import Image
D = "../data/handwriting/"

def load(name, split):
    f = {"letters": D + "emnist/emnist-letters/test-00000-of-00001.parquet", "digits": D + "mnist/mnist/test-00000-of-00001.parquet"}[name]
    t = pq.read_table(f).to_pylist()[(0 if split == "dev" else 1)::2]
    xs = np.stack([np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"), np.float32) / 255 for r in t])
    if name == "letters":
        xs = xs.transpose(0, 2, 1)      # EMNIST stores images transposed
    ys = [chr(97 + r["label"]) if name == "letters" else str(r["label"]) for r in t]
    return xs, ys                      # white ink on black, 28x28
