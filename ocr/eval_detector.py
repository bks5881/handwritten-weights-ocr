"""Character error rate of detector.onnx (single file: finds + recognises) on the text-only test pages."""
import json, os, re, sys, time
from PIL import Image
import detect
from eval_pages import lev
DIR = os.environ.get("PAGES", "synth")
tot_e = tot_n = 0; ts = []
for name in ["page00", "page05"]:
    gt = re.sub(r"\s+", " ", " ".join(json.load(open(f"../data/{DIR}/{name}.json"))["text"]))
    t = time.perf_counter(); b, c, s, lt, cap = detect.detect(Image.open(f"../data/{DIR}/{name}.png")); ts.append(time.perf_counter() - t)
    out = re.sub(r"\s+", " ", " ".join(detect.to_text(b, c, lt, cap)))
    e = lev(gt, out); tot_e += e; tot_n += len(gt)
    if "-v" in sys.argv: print(out[:600])
print(f"CER {100 * tot_e / tot_n:.1f}%  {sum(ts) / len(ts):.1f}s/page")
