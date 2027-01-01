// Nova's own neural network, written from scratch. No AI libraries, no pre-trained parts.
// It is a small word-level language model: it reads 4 words and learns to guess the next one.
// Layers: word embeddings (32 numbers per word) → hidden layer (128 neurons, tanh) → a score for every word it knows.
// It trains in this background thread by reading everything Nova has learned, and saves itself to data/own-brain.*
const { parentPort, workerData } = require("worker_threads");
const fs = require("fs");
const path = require("path");

const C = 4, D = 32, H = 128, MAXV = 4000;
const META = path.join(workerData.dataDir, "own-brain.json");
const BIN = path.join(workerData.dataDir, "own-brain.bin");

let vocab = null, index = null, V = 0;
let E, W1, b1, W2, b2;                 // the network's numbers ("weights")
let steps = 0, lossAvg = null, lossHistory = [], wordsRead = 0;
let sentences = [];                    // training data as lists of word ids
let training = false, lr = 0.05;

const tokenize = (s) => (String(s).toLowerCase().match(/[a-z0-9']+|[.,!?]/g) || []);
function randn() { return (Math.random() * 2 - 1) * Math.sqrt(3); }

function init(words) {
  vocab = ["<s>", "</s>", "<unk>", ...words]; V = vocab.length;
  index = new Map(vocab.map((w, i) => [w, i]));
  E = new Float32Array(V * D).map(() => randn() * 0.1);
  W1 = new Float32Array(H * C * D).map(() => randn() / Math.sqrt(C * D));
  b1 = new Float32Array(H);
  W2 = new Float32Array(V * H).map(() => randn() / Math.sqrt(H));
  b2 = new Float32Array(V);
}
function load() {
  try {
    const meta = JSON.parse(fs.readFileSync(META, "utf8"));
    const buf = fs.readFileSync(BIN);
    const f = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    vocab = meta.vocab; V = vocab.length; index = new Map(vocab.map((w, i) => [w, i]));
    let o = 0; const take = (n) => { const a = f.slice(o, o + n); o += n; return a; };
    E = take(V * D); W1 = take(H * C * D); b1 = take(H); W2 = take(V * H); b2 = take(V);
    steps = meta.steps || 0; lossAvg = meta.loss || null; lossHistory = meta.lossHistory || []; wordsRead = meta.wordsRead || 0;
    return true;
  } catch { return false; }
}
function save() {
  if (!vocab) return;
  const all = new Float32Array(E.length + W1.length + b1.length + W2.length + b2.length);
  let o = 0; for (const a of [E, W1, b1, W2, b2]) { all.set(a, o); o += a.length; }
  fs.writeFileSync(BIN + ".tmp", Buffer.from(all.buffer)); fs.renameSync(BIN + ".tmp", BIN);
  fs.writeFileSync(META, JSON.stringify({ vocab, steps, loss: lossAvg, lossHistory: lossHistory.slice(-200), wordsRead, C, D, H }));
}

function setCorpus(texts) {
  const docs = texts.map(tokenize).filter((t) => t.length > 2);
  if (!vocab) {
    const freq = new Map();
    for (const d of docs) for (const w of d) freq.set(w, (freq.get(w) || 0) + 1);
    init([...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, MAXV - 3).map(([w]) => w));
  }
  sentences = [];
  for (const d of docs) {
    let cur = [];
    for (const w of d) {
      cur.push(index.has(w) ? index.get(w) : 2);
      if (w === "." || w === "!" || w === "?") { if (cur.length > 3) sentences.push(cur); cur = []; }
    }
    if (cur.length > 3) sentences.push(cur);
  }
}

// One learning step: show it 4 words, let it guess the next, then nudge every weight to make the right word more likely
const x = new Float32Array(C * D), h = new Float32Array(H), logits = new Float32Array(0), dh = new Float32Array(H), dx = new Float32Array(C * D);
let probs = new Float32Array(0);
function forward(ctx) {
  for (let i = 0; i < C; i++) x.set(E.subarray(ctx[i] * D, ctx[i] * D + D), i * D);
  for (let j = 0; j < H; j++) { let s = b1[j]; const row = j * C * D; for (let k = 0; k < C * D; k++) s += W1[row + k] * x[k]; h[j] = Math.tanh(s); }
  if (probs.length !== V) probs = new Float32Array(V);
  let max = -Infinity;
  for (let v = 0; v < V; v++) { let s = b2[v]; const row = v * H; for (let j = 0; j < H; j++) s += W2[row + j] * h[j]; probs[v] = s; if (s > max) max = s; }
  let sum = 0; for (let v = 0; v < V; v++) { probs[v] = Math.exp(probs[v] - max); sum += probs[v]; }
  for (let v = 0; v < V; v++) probs[v] /= sum;
  return probs;
}
function step(ctx, target) {
  const p = forward(ctx);
  const loss = -Math.log(p[target] + 1e-9);
  dh.fill(0);
  for (let v = 0; v < V; v++) {
    const g = p[v] - (v === target ? 1 : 0);
    if (Math.abs(g) < 1e-5) continue;
    const row = v * H;
    for (let j = 0; j < H; j++) { dh[j] += W2[row + j] * g; W2[row + j] -= lr * g * h[j]; }
    b2[v] -= lr * g;
  }
  dx.fill(0);
  for (let j = 0; j < H; j++) {
    const g = dh[j] * (1 - h[j] * h[j]); if (g === 0) continue;
    const row = j * C * D;
    for (let k = 0; k < C * D; k++) { dx[k] += W1[row + k] * g; W1[row + k] -= lr * g * x[k]; }
    b1[j] -= lr * g;
  }
  for (let i = 0; i < C; i++) { const o = ctx[i] * D; for (let d = 0; d < D; d++) E[o + d] -= lr * dx[i * D + d]; }
  return loss;
}
function trainBatch(n) {
  if (!sentences.length) return;
  let total = 0;
  for (let k = 0; k < n; k++) {
    const s = sentences[Math.floor(Math.random() * sentences.length)];
    const seq = [0, 0, 0, 0, ...s, 1];
    const pos = C + Math.floor(Math.random() * (seq.length - C));
    total += step(seq.slice(pos - C, pos), seq[pos]);
    steps++; wordsRead++;
  }
  const l = total / n;
  lossAvg = lossAvg == null ? l : lossAvg * 0.98 + l * 0.02;
  lr = Math.max(0.01, 0.05 * Math.pow(0.5, steps / 400000)); // learns a bit more carefully over time
}

// Writing: start from some words, keep guessing the next word
function generate(seed, maxWords = 24, temp = 0.8) {
  if (!vocab) return "";
  const ctx = [0, 0, 0, 0];
  const out = [];
  for (const w of tokenize(seed).slice(-C)) { ctx.push(index.has(w) ? index.get(w) : 2); ctx.shift(); out.push(w); }
  for (let i = 0; i < maxWords; i++) {
    const p = forward(ctx.slice(-C));
    const cand = [];
    for (let v = 1; v < V; v++) if (v !== 2) cand.push([v, Math.pow(p[v], 1 / temp)]);
    cand.sort((a, b) => b[1] - a[1]); const top = cand.slice(0, 25);
    let r = Math.random() * top.reduce((s, c) => s + c[1], 0), pick = top[0][0];
    for (const [v, pr] of top) { r -= pr; if (r <= 0) { pick = v; break; } }
    if (pick === 1) break;
    out.push(vocab[pick]); ctx.push(pick); ctx.shift();
    if (/^[.!?]$/.test(vocab[pick]) && i > 4) break;
  }
  let s = out.join(" ").replace(/\s+([.,!?])/g, "$1").replace(/\s'\s?/g, "'");
  s = s.charAt(0).toUpperCase() + s.slice(1);
  return /[.!?]$/.test(s) ? s : s + "…";
}

let lastSave = Date.now(), lastReport = Date.now(), lastHist = Date.now();
function loop() {
  if (training && sentences.length) {
    const t0 = Date.now();
    while (Date.now() - t0 < 40) trainBatch(20);          // work ~40ms…
    if (Date.now() - lastHist > 20000) { lossHistory.push(+lossAvg.toFixed(3)); if (lossHistory.length > 200) lossHistory.shift(); lastHist = Date.now(); }
    if (Date.now() - lastReport > 2000) { report(); lastReport = Date.now(); }
    if (Date.now() - lastSave > 60000) { save(); lastSave = Date.now(); }
    setTimeout(loop, 40);                                  // …then rest ~40ms, so it only uses about half of one CPU core
  } else setTimeout(loop, 500);
}
function report() {
  parentPort.postMessage({ type: "status", steps, loss: lossAvg, lossHistory: lossHistory.slice(-60), vocab: V, sentences: sentences.length, wordsRead, training });
}

parentPort.on("message", (m) => {
  if (m.type === "corpus") { setCorpus(m.texts); report(); }
  else if (m.type === "train") { training = !!m.on; report(); if (!m.on) save(); }
  else if (m.type === "generate") parentPort.postMessage({ type: "gen", id: m.id, text: generate(m.seed || "", m.max || 24, m.temp || 0.8) });
  else if (m.type === "save") save();
});
load();
loop();
report();
