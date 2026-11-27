"""Benchmark page_ocr.onnx on real datasets from Hugging Face.
  SROIE 2019 text recognition (priyank-m/SROIE_2019_text_recognition): scanned receipt text lines, printed
  IAM lines (Teklia/IAM-line, validation): real handwritten lines, mostly cursive
python eval_real.py [n_per_dataset]"""
import io, json, re, sys, zipfile
import numpy as np, pyarrow.parquet as pq
from PIL import Image
import page_ocr
from eval_pages import lev

N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 300
clean = lambda s: re.sub(r"\s+", " ", s).strip()


def sroie():
    z = zipfile.ZipFile("../data/real/sroie/test.zip")
    meta = [json.loads(l) for l in z.read("test/metadata.jsonl").decode().splitlines() if l.strip()]
    for m in meta[::max(1, len(meta) // N)][:N]:
        yield Image.open(io.BytesIO(z.read("test/" + m["file_name"]))), m["text"]


def iam():
    rows = pq.read_table("../data/real/iam/data/validation.parquet").to_pylist()
    for r in rows[::max(1, len(rows) // N)][:N]:
        yield Image.open(io.BytesIO(r["image"]["bytes"])), r["text"]


if __name__ == "__main__":
    for name, gen in (("SROIE receipts (printed)", sroie), ("IAM handwriting (cursive)", iam)):
        e = {"rules": 0, "dict": 0}; ei = dict(e); n = 0; shown = 0
        for im, gt in gen():
            gt = clean(gt); n += len(gt)
            try:
                r = page_ocr.run(im)
                outs = {m: clean(page_ocr.text(r, m)) for m in e} if len(r["chars"]) else {m: "" for m in e}
            except Exception as ex:
                outs = {m: "" for m in e}
            for m in e:
                e[m] += lev(gt, outs[m]); ei[m] += lev(gt.lower(), outs[m].lower())
            if shown < 6: print(f"   {gt!r:45s} -> {outs['dict']!r}"); shown += 1
        print(f"{name}: character errors, rules {100 * e['rules'] / n:.1f}% / dictionary {100 * e['dict'] / n:.1f}%"
              f"   (ignoring case: {100 * ei['rules'] / n:.1f}% / {100 * ei['dict'] / n:.1f}%)")
