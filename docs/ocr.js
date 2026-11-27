// Two-model OCR in the browser: text_detector.onnx finds the words, word_recognizer.onnx reads each word.
// This file is the glue between them, a line-by-line port of ocr/ocr2.py (see that file for comments on the method).
/* global ort */
const OCR = (() => {
  const MERGE_GAP = 0.27;
  let detector, recognizer, WORDS;

  async function load(base, onProgress = () => {}) {
    ort.env.wasm.numThreads = 1;
    onProgress("Loading detector…");
    detector = await ort.InferenceSession.create(base + "models/text_detector.onnx", { executionProviders: ["wasm"] });
    onProgress("Loading recogniser…");
    recognizer = await ort.InferenceSession.create(base + "models/word_recognizer.onnx", { executionProviders: ["wasm"] });
    onProgress("Loading word list…");
    const txt = await (await fetch(base + "words.txt")).text();
    WORDS = new Set(txt.split("\n").map(w => w.trim().toLowerCase()).filter(Boolean));
  }

  // ---- image helpers -------------------------------------------------------------------------
  function toGray(imageData) {                      // same weights as PIL's convert("L")
    const { data, width, height } = imageData, g = new Float32Array(width * height);
    for (let i = 0, j = 0; j < g.length; i += 4, j++)
      g[j] = Math.round((data[i] * 299 + data[i + 1] * 587 + data[i + 2] * 114) / 1000);
    return { g, W: width, H: height };
  }

  function label8(mask, W, H) {                     // connected blobs, 8 neighbours
    const lab = new Int32Array(W * H), boxes = [null], stack = new Int32Array(W * H);
    let n = 0;
    for (let s = 0; s < W * H; s++) {
      if (!mask[s] || lab[s]) continue;
      n++; let sp = 0; stack[sp++] = s; lab[s] = n;
      let x0 = W, x1 = 0, y0 = H, y1 = 0;
      while (sp) {
        const p = stack[--sp], x = p % W, y = (p - x) / W;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
          const q = yy * W + xx;
          if (mask[q] && !lab[q]) { lab[q] = n; stack[sp++] = q; }
        }
      }
      boxes.push([x0, y0, x1 + 1, y1 + 1]);
    }
    return { lab, boxes };
  }

  const sinc = x => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
  const lanczos = x => (x > -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0);

  function resample1d(src, sw, sh, dw, horizontal) {   // Lanczos, widened when shrinking (as PIL does)
    const n = horizontal ? sw : sh, out = new Float32Array(horizontal ? dw * sh : sw * dw);
    const scale = n / dw, fs = Math.max(scale, 1), support = 3 * fs;
    for (let i = 0; i < dw; i++) {
      const c = (i + 0.5) * scale;
      const lo = Math.max(0, Math.floor(c - support)), hi = Math.min(n, Math.ceil(c + support));
      const wts = []; let sum = 0;
      for (let k = lo; k < hi; k++) { const w = lanczos((k + 0.5 - c) / fs); wts.push(w); sum += w; }
      if (horizontal) {
        for (let y = 0; y < sh; y++) { let a = 0; for (let k = lo; k < hi; k++) a += src[y * sw + k] * wts[k - lo]; out[y * dw + i] = a / sum; }
      } else {
        for (let x = 0; x < sw; x++) { let a = 0; for (let k = lo; k < hi; k++) a += src[k * sw + x] * wts[k - lo]; out[i * sw + x] = a / sum; }
      }
    }
    return out;
  }

  function resize(src, sw, sh, dw, dh) {
    const tmp = resample1d(src, sw, sh, dw, true), out = resample1d(tmp, dw, sh, dh, false);
    for (let i = 0; i < out.length; i++) out[i] = Math.min(255, Math.max(0, Math.round(out[i])));
    return out;
  }

  // ---- detector + post-processing --------------------------------------------------------------
  async function detect(g, W, H) {
    const res = await detector.run({ image: new ort.Tensor("float32", g, [1, 1, H, W]) });
    const wm = res.word_map.data, ink = res.ink.data;
    const mask = new Uint8Array(W * H), binary = new Uint8Array(W * H);
    for (let i = 0; i < mask.length; i++) { mask[i] = wm[i] > 0.5 ? 1 : 0; binary[i] = ink[i] > 0.45 ? 1 : 0; }
    const { lab, boxes } = label8(mask, W, H);
    let words = [];
    for (let k = 1; k < boxes.length; k++) {
      const [bx0, by0, bx1, by1] = boxes[k];
      let x0 = W, x1 = -1, y0 = H, y1 = -1, cnt = 0;
      for (let y = by0; y < by1; y++) for (let x = bx0; x < bx1; x++) {
        const p = y * W + x;
        if (binary[p] && lab[p] === k) { cnt++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      }
      if (cnt < 2) continue;
      words.push({ ids: [k], x0, x1: x1 + 1, y0, y1: y1 + 1 });
    }
    words.sort((a, b) => (a.y0 + a.y1) / 2 - (b.y0 + b.y1) / 2);
    const lines = [];
    for (const w of words) {
      let placed = false;
      for (let t = lines.length - 1; t >= Math.max(0, lines.length - 3); t--) {
        const ln = lines[t], ov = Math.min(ln.y1, w.y1) - Math.max(ln.y0, w.y0);
        if (ov >= 0.5 * Math.min(ln.y1 - ln.y0, w.y1 - w.y0)) {
          ln.words.push(w); ln.y0 = Math.min(ln.y0, w.y0); ln.y1 = Math.max(ln.y1, w.y1); placed = true; break;
        }
      }
      if (!placed) lines.push({ y0: w.y0, y1: w.y1, words: [w] });
    }
    // a stray dot just above a line (the dot of an "i" on a line with no tall letters) belongs to that line
    lines.sort((a, b) => a.y0 - b.y0);
    const kept = [];
    for (const ln of lines) {
      const p = kept[kept.length - 1], h = ln.y1 - ln.y0;
      if (p && p.y1 - p.y0 < 0.35 * h && ln.y0 - p.y1 < 0.5 * h
          && Math.min(...p.words.map(w => w.x0)) >= Math.min(...ln.words.map(w => w.x0)) - 2
          && Math.max(...p.words.map(w => w.x1)) <= Math.max(...ln.words.map(w => w.x1)) + 2) {
        ln.words = ln.words.concat(p.words); ln.y0 = Math.min(ln.y0, p.y0); kept[kept.length - 1] = ln;
      } else kept.push(ln);
    }
    lines.length = 0; lines.push(...kept);
    for (const ln of lines) {
      ln.words.sort((a, b) => a.x0 - b.x0);
      const n = ln.y1 - ln.y0, prof = new Float64Array(n);
      for (const w of ln.words) for (let y = ln.y0; y < ln.y1; y++) {
        let c = 0;
        for (let x = w.x0; x < w.x1; x++) { const p = y * W + x; if (binary[p] && w.ids.includes(lab[p])) c++; }
        prof[y - ln.y0] += c;
      }
      let mx = 0; for (const v of prof) if (v > mx) mx = v;
      let last = 0; for (let i = 0; i < n; i++) if (prof[i] >= 0.35 * mx) last = i;
      ln.top = ln.y0; ln.base = ln.y0 + last + 1;
      if (ln.base - ln.top < 0.5 * (ln.y1 - ln.y0)) ln.base = ln.y1;
      const bodyN = ln.base - ln.top, headN = Math.max(1, Math.round(0.28 * bodyN));
      let body = 0, head = 0;
      for (let i = 0; i < bodyN; i++) { body += prof[i]; if (i < headN) head += prof[i]; }
      ln.profTop = head / Math.max(body, 1);
      const merged = [];
      for (const w of ln.words) {
        const m = merged[merged.length - 1];
        if (m && w.x0 - m.x1 < MERGE_GAP * (ln.base - ln.top)) {
          m.ids = m.ids.concat(w.ids); m.x1 = Math.max(m.x1, w.x1); m.y0 = Math.min(m.y0, w.y0); m.y1 = Math.max(m.y1, w.y1);
        } else merged.push(w);
      }
      ln.words = merged;
    }
    lines.sort((a, b) => a.y0 - b.y0);
    for (let i = 0; i + 1 < lines.length; i++) {
      const a = lines[i], b = lines[i + 1], Ha = a.base - a.top, Hb = b.base - b.top;
      if (b.profTop > 0.2 && b.base - a.base < 2.2 * Ha && 0.6 * Ha < Hb && Hb < 0.85 * Ha) b.top = b.base - Ha;
    }
    return { lines, ink, lab };
  }

  function wordImage(ink, lab, W, H, w, ln) {
    const Hc = Math.max(ln.base - ln.top, 4), s = 28 / Hc;
    const y0 = Math.round(ln.top - 4 / s), y1 = Math.round(ln.base + 12 / s), x0 = w.x0 - 1, x1 = w.x1 + 1;
    const cw = x1 - x0, ch = y1 - y0, crop = new Float32Array(cw * ch).fill(255);
    for (let y = Math.max(y0, 0); y < Math.min(y1, H); y++) for (let x = Math.max(x0, 0); x < Math.min(x1, W); x++) {
      const p = y * W + x;
      if (w.ids.includes(lab[p])) crop[(y - y0) * cw + (x - x0)] = Math.trunc(255 - ink[p] * 255);
    }
    const wd = Math.max(8, Math.round(cw * s));
    return { data: resize(crop, cw, ch, wd, 44), wd };
  }

  // ---- dictionary decoding (port of page_ocr.py / ocr.py) -----------------------------------------
  const LOOKALIKE = { l: "I1", I: "l1", 1: "lI", 0: "Oo", O: "0o", o: "0O", 5: "Ss", S: "5s", s: "5S", 9: "gq", g: "9q", q: "9g",
    2: "Zz", Z: "2z", z: "2Z", 8: "B", B: "8", c: "C", C: "c", v: "V", V: "v", w: "W", W: "w", x: "X", X: "x", u: "U", U: "u" };
  const isDigit = c => c >= "0" && c <= "9", isUpper = c => c >= "A" && c <= "Z", isLower = c => c >= "a" && c <= "z";
  const isAlpha = c => isUpper(c) || isLower(c), isAlnum = c => isAlpha(c) || isDigit(c);
  const SUFFIXES = [["'s", ""], ["s", ""], ["es", ""], ["ies", "y"], ["ed", ""], ["ed", "e"], ["d", ""], ["ing", ""], ["ing", "e"],
    ["ly", ""], ["er", ""], ["er", "e"], ["est", ""], ["ised", "ize"], ["ising", "ize"]];

  function isWord(w) {
    w = w.toLowerCase();
    if (WORDS.has(w)) return true;
    for (const [suf, add] of SUFFIXES)
      if (w.endsWith(suf) && w.length - suf.length >= 3 && WORDS.has(w.slice(0, w.length - suf.length) + add)) return true;
    for (const suf of ["ed", "ing"]) {
      const n = w.length - suf.length;
      if (w.endsWith(suf) && n >= 4 && w[n - 1] === w[n - 2] && WORDS.has(w.slice(0, n - 1))) return true;
    }
    return false;
  }

  function fixContext(word) {
    const w = [...word], core = w.filter(isAlnum), digits = core.filter(isDigit).length;
    const numeric = digits > 0 && digits >= core.length - digits;
    const NUM = { O: "0", o: "0", l: "1", I: "1", S: "5", Z: "2", B: "8", g: "9", q: "9" };
    for (let i = 0; i < w.length; i++) {
      const c = w[i];
      if (numeric) { w[i] = NUM[c] || c; continue; }
      if (c === "9") w[i] = "g";
      if (c === "0") w[i] = (i === 0 || isUpper(w[i - 1])) && !w.some(isLower) ? "O" : "o";
      if (c === "1") w[i] = "l";
      if (c === "I" || c === "l") {
        const nxt = i + 1 < w.length ? w[i + 1] : "", others = core.filter(x => x !== "I" && x !== "l");
        if (core.length === 1 || (others.length >= 2 && others.every(isUpper))) w[i] = "I";
        else if (i === 0 && nxt && "nstfm'".includes(nxt)) w[i] = "I";
        else w[i] = "l";
      }
    }
    return w.join("");
  }

  function candidates(tc, ts, maxDrop = 0.22, k = 4) {
    const out = new Map(), best = ts[0], top = String.fromCodePoint(Number(tc[0]));
    for (let j = 0; j < tc.length; j++) {
      const c = String.fromCodePoint(Number(tc[j]));
      if (!out.has(c) && best - ts[j] <= maxDrop) out.set(c, best - ts[j]);
    }
    for (const c of LOOKALIKE[top] || "") if (!out.has(c)) out.set(c, 0.005);
    return [...out.entries()].sort((a, b) => a[1] - b[1] || (a[0] !== top) - (b[0] !== top)).slice(0, k + 1);
  }

  function fixWord(cands, budget = 0.3) {
    const top = cands.map(c => c[0][0]).join("");
    const m = top.match(/^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$/s);
    const a = m[1].length, b = top.length - m[3].length, core = cands.slice(a, b);
    if (!core.length) return top;
    const numLike = x => isDigit(x) || ",.-/%:".includes(x);
    const digits = core.filter(c => isDigit(c[0][0])).length;
    if (digits && digits >= core.length / 2) {
      const fixed = core.map(c => (numLike(c[0][0]) ? c[0][0] : (c.find(([x]) => numLike(x)) || c[0])[0])).join("");
      return fixContext(top.slice(0, a) + fixed + top.slice(b));
    }
    const letters = core.map(c => { const f = c.filter(([x]) => isAlpha(x) || x === "'" || x === "-"); return f.length ? f : [c[0]]; });
    let best = null, bestP = budget, count = 0;
    (function dfs(i, s, p) {
      if (p >= bestP || count > 20000) return;
      if (i === letters.length) {
        count++;
        const rest = s.slice(1);
        if ((rest === rest.toLowerCase() || s === s.toUpperCase()) && isWord(s.replaceAll("-", ""))) { best = s; bestP = p; }
        return;
      }
      for (const [x, q] of letters[i]) dfs(i + 1, s + x, p + q);
    })(0, "", 0);
    if (best === null) return fixContext(top);
    return top.slice(0, a) + best + top.slice(b);
  }

  async function recognise(img) {
    const r = await recognizer.run({ image: new ort.Tensor("float32", img.data, [1, 1, 44, img.wd]) });
    const chars = r.chars.data, sep = r.sep.data, tc = r.topk_chars.data, ts = r.topk_scores.data, T = chars.length;
    const out = []; let cur = [];
    for (let c = 0; c <= T; c++) {
      if (c === T || (Number(sep[c]) && cur.length)) { out.push(fixWord(cur)); cur = []; }
      if (c < T) cur.push(candidates(tc.subarray(c * 12, c * 12 + 12), ts.subarray(c * 12, c * 12 + 12)));
    }
    return out.join(" ");
  }

  // ---- public: read(imageData) -> { words: [{text, box:[x0,y0,x1,y1], line}], text, times } ---------
  async function read(imageData, onProgress = () => {}) {
    const { g, W, H } = toGray(imageData), t0 = performance.now();
    onProgress("Finding words…");
    const { lines, ink, lab } = await detect(g, W, H);
    const t1 = performance.now(), total = lines.reduce((n, l) => n + l.words.length, 0);
    const out = []; let done = 0;
    for (let li = 0; li < lines.length; li++) {
      const ln = lines[li];
      for (const w of ln.words) {
        let t = "";
        try { t = await recognise(wordImage(ink, lab, W, H, w, ln)); } catch (e) { t = ""; }
        if (++done % 10 === 0) { onProgress(`Reading words… ${done} of ${total}`); await new Promise(r => setTimeout(r)); }
        if (!t) continue;
        const box = [w.x0, w.y0, w.x1, w.y1], prev = out.length && out[out.length - 1].line === li ? out[out.length - 1] : null;
        if (prev && "0123456789,.".includes(prev.text.slice(-1)) && "0123456789.,".includes(t[0]) && [...(prev.text + t)].some(isDigit)
            && box[0] - prev.box[2] < 0.45 * (ln.base - ln.top)) {
          prev.text += t; prev.box = [prev.box[0], Math.min(prev.box[1], box[1]), box[2], Math.max(prev.box[3], box[3])];
        } else out.push({ text: t, box, line: li });
      }
    }
    const byLine = new Map();
    for (const w of out) { if (!byLine.has(w.line)) byLine.set(w.line, []); byLine.get(w.line).push(w.text); }
    const text = [...byLine.keys()].sort((a, b) => a - b).map(k => byLine.get(k).join(" ")).join("\n");
    return { words: out, text, times: { detect: (t1 - t0) / 1000, recognise: (performance.now() - t1) / 1000 } };
  }

  return { load, read };
})();
