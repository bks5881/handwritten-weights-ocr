"""Read and edit the weights inside an ONNX file by hand (default: word_recognizer.onnx). No training involved.

  python edit_weights.py list                       # every weight tensor: name, shape
  python edit_weights.py show row_bias              # per-character bias currently in the file
  python edit_weights.py bias r=+0.06 l=-0.05       # set the bias of every detector row for those characters
  python edit_weights.py set conv_w 0,0,1,1 0.25    # set one number in any tensor, by index
  python edit_weights.py get conv_w 0,0             # print part of a tensor

A positive bias makes a character easier to detect, a negative one harder (it shifts its match quality).
Biases set with `bias` are also saved to hand_edits.json, so rebuilding the detector keeps them.
"""
import json, sys
from pathlib import Path
import numpy as np, onnx
from onnx import numpy_helper as NH

HERE = Path(__file__).resolve().parent
import os
MODEL = HERE / os.environ.get("MODEL", "word_recognizer.onnx")     # MODEL=text_detector.onnx etc. to edit another file
EDITS, ROWS = HERE / "hand_edits.json", HERE / "detector_rows.json"


def apply_biases(model, biases):
    rows = json.loads(ROWS.read_text())
    for init in model.graph.initializer:
        if init.name.startswith("row_bias_"):
            chars = rows[init.name.split("_")[-1]]
            arr = NH.to_array(init).copy()
            for i, ch in enumerate(chars):
                if ch in biases:
                    arr[0, i, 0, 0] = biases[ch]
            init.CopyFrom(NH.from_array(arr, init.name))


def apply_char_bias(model, biases, labels):
    """page_ocr.onnx: one bias per recogniser row, in `char_bias` [1,R]."""
    for init in model.graph.initializer:
        if init.name == "char_bias":
            arr = NH.to_array(init).copy()
            for i, ch in enumerate(labels):
                if ch in biases: arr[0, i] = biases[ch]
            init.CopyFrom(NH.from_array(arr, "char_bias"))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    model = onnx.load(MODEL)
    T = {i.name: i for i in model.graph.initializer}
    if cmd == "list":
        for n, i in T.items(): print(f"{n:16s} {list(i.dims)}")
    elif cmd == "bias" and "char_bias" in T:            # word_recognizer.onnx / page_ocr.onnx: one bias per recogniser row
        labels = json.loads((HERE / "labels.json").read_text())
        apply_char_bias(model, {a[0]: float(a[2:]) for a in sys.argv[2:]}, labels); onnx.save(model, MODEL)
        print("saved biases in", MODEL.name)
    elif cmd == "show" and "char_bias" in T:
        labels = json.loads((HERE / "labels.json").read_text()); arr = NH.to_array(T["char_bias"])[0]
        seen = {c: float(v) for c, v in zip(labels, arr) if v}
        print(" ".join(f"{c}={v:+.2f}" for c, v in seen.items()) or "all biases are 0")
    elif cmd == "show":
        rows = json.loads(ROWS.read_text()); seen = {}
        for wc, chars in rows.items():
            arr = NH.to_array(T[f"row_bias_{wc}"])[0, :, 0, 0]
            for ch, v in zip(chars, arr): seen[ch] = float(v)
        print(" ".join(f"{c}={v:+.2f}" for c, v in seen.items() if v) or "all biases are 0")
    elif cmd == "bias":
        edits = json.loads(EDITS.read_text()) if EDITS.exists() else {}
        for a in sys.argv[2:]:
            ch, v = a[0], float(a[2:])            # first character is the letter (so "==0.1" works for "=")
            edits[ch] = v
        apply_biases(model, edits); onnx.save(model, MODEL); EDITS.write_text(json.dumps(edits, indent=0))
        print("saved", len(edits), "hand-set biases")
    elif cmd in ("get", "set"):
        arr = NH.to_array(T[sys.argv[2]]).copy()
        idx = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else ()
        if cmd == "get":
            print(arr[idx])
        else:
            arr[idx] = float(sys.argv[4]); T[sys.argv[2]].CopyFrom(NH.from_array(arr, sys.argv[2])); onnx.save(model, MODEL)
            print("set", sys.argv[2], idx, "=", sys.argv[4])


if __name__ == "__main__":
    main()
