"""Character error rate of the hand-written OCR on the text-only test pages (known ground truth)."""
import json, re, sys, time
from PIL import Image
import ocr

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

if __name__ == "__main__":
    tot_e = tot_n = 0
    import os
    DIR = os.environ.get("PAGES", "synth")
    for name in sys.argv[1:] or ["page00", "page05"]:
        gt = " ".join(json.load(open(f"../data/{DIR}/{name}.json"))["text"])
        t = time.perf_counter(); out = " ".join(ocr.read_page(Image.open(f"../data/{DIR}/{name}.png"))); dt = time.perf_counter() - t
        gt, out = re.sub(r"\s+", " ", gt), re.sub(r"\s+", " ", out)
        e = lev(gt, out); tot_e += e; tot_n += len(gt)
        gw, ow = gt.split(), out.split()
        print(f"{name}: CER {100 * e / len(gt):.2f}%  ({e} errors / {len(gt)} chars)  {dt * 1000:.0f} ms")
    print(f"TOTAL CER {100 * tot_e / tot_n:.2f}%")
