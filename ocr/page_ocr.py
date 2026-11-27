"""Use page_ocr.onnx. Finding characters and recognising them happens inside the ONNX file.
This script loads the image, then turns the outputs into text in one of three ways:

  python page_ocr.py page.png              # text, with dictionary decoding (best)
  python page_ocr.py page.png --rules      # text, only the look-alike rules (I/l, O/0)
  python page_ocr.py page.png --raw        # text, exactly the model's top choice
  python page_ocr.py page.png --boxes      # char, score, x1 y1 x2 y2 per line

Dictionary decoding is not a neural network: for each word that is not in the word list, it searches the
model's runner-up guesses per character for a combination that is a real word.
"""
import re, sys, time
from functools import lru_cache
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
_sess = None
LOOKALIKE = {"l": "I1", "I": "l1", "1": "lI", "0": "Oo", "O": "0o", "o": "0O", "5": "Ss", "S": "5s", "s": "5S",
             "9": "gq", "g": "9q", "q": "9g", "2": "Zz", "Z": "2z", "z": "2Z", "8": "B", "B": "8",
             "c": "C", "C": "c", "v": "V", "V": "v", "w": "W", "W": "w", "x": "X", "X": "x", "u": "U", "U": "u"}


def run(image):
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(str(HERE / "page_ocr.onnx"), providers=["CPUExecutionProvider"])
    gray = np.asarray(image.convert("L"), np.float32)[None, None]
    return dict(zip(("boxes", "chars", "scores", "line", "sep", "topk_chars", "topk_scores"), _sess.run(None, {"image": gray})))


@lru_cache(1)
def words():
    f = HERE / "words.txt"
    return {w.strip().lower() for w in f.read_text().split("\n") if w.strip()}


def is_word(w):
    w = w.lower(); W = words()
    if w in W: return True
    for suf, add in (("'s", ""), ("s", ""), ("es", ""), ("ies", "y"), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""),
                     ("ing", "e"), ("ly", ""), ("er", ""), ("er", "e"), ("est", ""), ("ised", "ize"), ("ising", "ize")):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and (w[:len(w) - len(suf)] + add) in W: return True
    if len(w) > 4 and w[-1] == w[-2] is False: return False
    for suf in ("ed", "ing"):                      # doubled consonant: "dropped" -> "drop"
        if w.endswith(suf) and len(w) - len(suf) >= 4 and w[-len(suf) - 1] == w[-len(suf) - 2] and w[:len(w) - len(suf) - 1] in W:
            return True
    return False


def candidates(tc, ts, max_drop=0.22, k=4):
    """distinct runner-up characters for one position, with how much worse each scored"""
    out, best = {}, ts[0]
    for c, s in zip(tc, ts):
        c = chr(c)
        if c not in out and best - s <= max_drop: out[c] = best - s
    for c in LOOKALIKE.get(chr(tc[0]), ""):         # shapes that are the same out of context
        out.setdefault(c, 0.005)
    top = chr(tc[0])
    return sorted(out.items(), key=lambda x: (x[1], x[0] != top))[:k + 1]


def fix_word(cands, budget=0.3):
    """cands: per position, list of (char, penalty). Returns the best real word, or the top choice."""
    top = "".join(c[0][0] for c in cands)
    m = re.match(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$", top)
    a, b = len(m.group(1)), len(top) - len(m.group(3))
    core = cands[a:b]
    if not core: return top
    digits = sum(c[0][0].isdigit() for c in core)
    if digits and digits >= len(core) / 2:                       # a number: prefer digit look-alikes
        fixed = "".join(next((x for x, _ in c if x.isdigit() or x in ",.-/%:"), c[0][0]) if not (c[0][0].isdigit() or c[0][0] in ",.-/%:") else c[0][0] for c in core)
        from ocr import fix_context
        return fix_context(top[:a] + fixed + top[b:])
    letters = [[(x, p) for x, p in c if x.isalpha() or x in "'-"] or [c[0]] for c in core]
    best, best_p, count = None, budget, [0]

    def dfs(i, s, p):
        nonlocal best, best_p
        if p >= best_p or count[0] > 20000: return
        if i == len(letters):
            count[0] += 1
            body = s[0] + s[1:]
            if (s[1:] == s[1:].lower() or s == s.upper()) and is_word(s.replace("-", "")):   # sane capitalisation
                best, best_p = s, p
            return
        for x, q in letters[i]:
            dfs(i + 1, s + x, p + q)

    dfs(0, "", 0.0)
    if best is None:                                             # no real word found: fall back to the look-alike rules
        from ocr import fix_context
        return fix_context(top)
    return top[:a] + best + top[b:]


def text(r, mode="dict"):
    chars, sep = r["chars"], r["sep"]
    if mode == "raw":
        return "".join(("", " ", "\n")[k] + chr(c) for c, k in zip(chars, sep)).lstrip("\n")
    if mode == "rules":
        from ocr import fix_context
        s = "".join(("", " ", "\n")[k] + chr(c) for c, k in zip(chars, sep)).lstrip("\n")
        return "\n".join(" ".join(fix_context(w) for w in ln.split(" ")) for ln in s.split("\n"))
    out, word = [], []
    for i in range(len(chars) + 1):
        if i == len(chars) or (sep[i] and word):
            out.append(fix_word(word)); word = []
        if i < len(chars):
            if sep[i] and out: out.append(" " if sep[i] == 1 else "\n")
            word.append(candidates(r["topk_chars"][i], r["topk_scores"][i]))
    return "".join(out)


if __name__ == "__main__":
    t = time.perf_counter(); r = run(Image.open(sys.argv[1]))
    print(f"{len(r['chars'])} characters in {time.perf_counter() - t:.2f}s", file=sys.stderr)
    if "--boxes" in sys.argv:
        for b, c, s in zip(r["boxes"], r["chars"], r["scores"]): print(chr(c), f"{s:.2f}", *b.astype(int))
    else:
        print(text(r, "raw" if "--raw" in sys.argv else "rules" if "--rules" in sys.argv else "dict"))
