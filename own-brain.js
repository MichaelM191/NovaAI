// Nova's own neural network, version 2, written from scratch. No AI libraries, no pre-trained parts.
// A word-level language model: it reads the last 8 words and learns to guess the next one.
// Layers: word embeddings (64 numbers per word) → hidden layer (384 neurons, tanh) → a score for each of 10,000 words.
// About 4.7 million numbers that it tunes itself by reading everything Nova has learned.
//
// Training uses "sampled softmax": each step compares the right next word against 512 randomly
// sampled wrong words instead of all 10,000, which makes training roughly 20x faster.
// Writing (generating text) still uses the full 10,000-word vocabulary.
// The old, smaller network (version 1) is kept in data/backup.
const { parentPort, workerData } = require("worker_threads");
const fs = require("fs");
const path = require("path");

const VERSION = 2, C = 8, D = 64, H = 384, MAXV = 10000, NEG = 512;
const META = path.join(workerData.dataDir, "own-brain.json");
const BIN = path.join(workerData.dataDir, "own-brain.bin");

let vocab = null, index = null, V = 0;
let E, W1, b1, W2, b2;                  // the network's numbers ("weights")
let steps = 0, lossAvg = null, evalLoss = null, lossHistory = [], wordsRead = 0;
let sentences = [], heldOut = [];       // training data, plus a few sentences kept aside to measure real progress
let negTable = null;                    // for picking "wrong" words, common words more often
let logQ = null;                        // correction: how likely each word is to be picked as a "wrong" word
let training = false, lr = 0.03;

const tokenize = (s) => (String(s).toLowerCase().match(/[a-z0-9']+|[.,!?]/g) || []);
const randn = () => (Math.random() * 2 - 1) * Math.sqrt(3);

function init(words) {
  vocab = ["<s>", "</s>", "<unk>", ...words]; V = vocab.length;
  index = new Map(vocab.map((w, i) => [w, i]));
  E = new Float32Array(V * D).map(() => randn() * 0.1);
  W1 = new Float32Array(H * C * D).map(() => randn() / Math.sqrt(C * D));
  b1 = new Float32Array(H);
  W2 = new Float32Array(V * H).map(() => randn() * 0.02);
  b2 = new Float32Array(V);
  steps = 0; lossAvg = null; evalLoss = null; lossHistory = []; wordsRead = 0;
}
function load() {
  try {
    const meta = JSON.parse(fs.readFileSync(META, "utf8"));
    if (meta.version !== VERSION || meta.C !== C || meta.D !== D || meta.H !== H) return false; // old smaller network: start fresh
    const buf = fs.readFileSync(BIN);
    const f = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    vocab = meta.vocab; V = vocab.length; index = new Map(vocab.map((w, i) => [w, i]));
    let o = 0; const take = (n) => { const a = f.slice(o, o + n); o += n; return a; };
    E = take(V * D); W1 = take(H * C * D); b1 = take(H); W2 = take(V * H); b2 = take(V);
    steps = meta.steps || 0; lossAvg = meta.loss || null; evalLoss = meta.evalLoss || null; lossHistory = meta.lossHistory || []; wordsRead = meta.wordsRead || 0;
    return true;
  } catch { return false; }
}
function save() {
  if (!vocab) return;
  const all = new Float32Array(E.length + W1.length + b1.length + W2.length + b2.length);
  let o = 0; for (const a of [E, W1, b1, W2, b2]) { all.set(a, o); o += a.length; }
  fs.writeFileSync(BIN + ".tmp", Buffer.from(all.buffer)); fs.renameSync(BIN + ".tmp", BIN);
  fs.writeFileSync(META, JSON.stringify({ version: VERSION, vocab, steps, loss: lossAvg, evalLoss, lossHistory: lossHistory.slice(-200), wordsRead, C, D, H }));
}

function setCorpus(texts) {
  const docs = texts.map(tokenize).filter((t) => t.length > 2);
  const freq = new Map();
  for (const d of docs) for (const w of d) freq.set(w, (freq.get(w) || 0) + 1);
  if (!vocab) init([...freq.entries()].sort((a, b) => b[1] - a[1]).slice(0, MAXV - 3).map(([w]) => w));
  // negative-sampling table: words drawn in proportion to frequency^0.75 (the usual word2vec choice)
  const counts = new Float64Array(V);
  for (const [w, n] of freq) if (index.has(w)) counts[index.get(w)] = n;
  counts[1] = docs.length; counts[2] = 1;
  const pow = counts.map((n) => Math.pow(n + 1, 0.75)), total = pow.reduce((a, b) => a + b, 0);
  logQ = new Float32Array(V); for (let v = 0; v < V; v++) logQ[v] = Math.log(NEG * pow[v] / total);
  negTable = new Int32Array(200000); let k = 0, acc = 0;
  for (let v = 0; v < V && k < negTable.length; v++) { acc += pow[v] / total; while (k < negTable.length && k / negTable.length < acc) negTable[k++] = v; }
  while (k < negTable.length) negTable[k++] = V - 1;
  const all = [];
  for (const d of docs) {
    let cur = [];
    for (const w of d) {
      cur.push(index.has(w) ? index.get(w) : 2);
      if (w === "." || w === "!" || w === "?") { if (cur.length > 3) all.push(cur); cur = []; }
    }
    if (cur.length > 3) all.push(cur);
  }
  heldOut = []; sentences = [];
  for (const s of all) (Math.random() < 0.01 && heldOut.length < 300 ? heldOut : sentences).push(s);
}

const x = new Float32Array(C * D), pre = new Float32Array(H), h = new Float32Array(H), dh = new Float32Array(H), dx = new Float32Array(C * D);
const cand = new Int32Array(NEG + 1), logit = new Float32Array(NEG + 1);
let probs = new Float32Array(0);
function hidden(ctx) {
  for (let i = 0; i < C; i++) x.set(E.subarray(ctx[i] * D, ctx[i] * D + D), i * D);
  for (let j = 0; j < H; j++) { let s = b1[j]; const row = j * C * D; for (let k = 0; k < C * D; k++) s += W1[row + k] * x[k]; h[j] = Math.tanh(s); }
}
// Full scores over every word (used for writing and for measuring real progress)
function fullProbs(ctx) {
  hidden(ctx);
  if (probs.length !== V) probs = new Float32Array(V);
  let max = -Infinity;
  for (let v = 0; v < V; v++) { let s = b2[v]; const row = v * H; for (let j = 0; j < H; j++) s += W2[row + j] * h[j]; probs[v] = s; if (s > max) max = s; }
  let sum = 0; for (let v = 0; v < V; v++) { probs[v] = Math.exp(probs[v] - max); sum += probs[v]; }
  for (let v = 0; v < V; v++) probs[v] /= sum;
  return probs;
}
// One learning step with sampled softmax: right word vs 512 sampled wrong words
function step(ctx, target) {
  hidden(ctx);
  cand[0] = target;
  for (let n = 1; n <= NEG; n++) { let w = negTable[(Math.random() * negTable.length) | 0]; if (w === target) w = negTable[(Math.random() * negTable.length) | 0]; cand[n] = w; }
  let max = -Infinity;
  // subtract log(how often each word gets sampled), so common words aren't unfairly pushed down
  for (let n = 0; n <= NEG; n++) { const v = cand[n], row = v * H; let s = b2[v]; for (let j = 0; j < H; j++) s += W2[row + j] * h[j]; s -= logQ[v]; logit[n] = s; if (s > max) max = s; }
  let sum = 0; for (let n = 0; n <= NEG; n++) { logit[n] = Math.exp(logit[n] - max); sum += logit[n]; }
  const loss = -Math.log(logit[0] / sum + 1e-9);
  dh.fill(0);
  for (let n = 0; n <= NEG; n++) {
    const g = logit[n] / sum - (n === 0 ? 1 : 0);
    if (Math.abs(g) < 1e-6) continue;
    const v = cand[n], row = v * H;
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
const pad = () => new Array(C).fill(0);
function trainBatch(n) {
  if (!sentences.length) return;
  let total = 0;
  for (let k = 0; k < n; k++) {
    const s = sentences[(Math.random() * sentences.length) | 0];
    const seq = [...pad(), ...s, 1];
    const pos = C + Math.floor(Math.random() * (seq.length - C));
    total += step(seq.slice(pos - C, pos), seq[pos]);
    steps++; wordsRead++;
  }
  const l = total / n;
  lossAvg = lossAvg == null ? l : lossAvg * 0.98 + l * 0.02;
  lr = Math.max(0.008, 0.03 * Math.pow(0.5, steps / 2000000)); // learns more carefully over time
}
// Real progress: full-vocabulary error on sentences it never trains on
function measure() {
  if (!heldOut.length) return null;
  let total = 0, n = 0;
  for (const s of heldOut.slice(0, 120)) {
    const seq = [...pad(), ...s, 1];
    const pos = C + ((seq.length - C) >> 1);
    total += -Math.log(fullProbs(seq.slice(pos - C, pos))[seq[pos]] + 1e-9); n++;
  }
  return total / n;
}

// Writing: start from some words, keep guessing the next word
function generate(seed, maxWords = 24, temp = 0.8) {
  if (!vocab) return "";
  const ctx = pad(), out = [];
  for (const w of tokenize(seed).slice(-C)) { ctx.push(index.has(w) ? index.get(w) : 2); ctx.shift(); out.push(w); }
  for (let i = 0; i < maxWords; i++) {
    const p = fullProbs(ctx.slice(-C));
    const top = [];
    for (let v = 1; v < V; v++) if (v !== 2) top.push([v, Math.pow(p[v], 1 / temp)]);
    top.sort((a, b) => b[1] - a[1]); const pool = top.slice(0, 30);
    let r = Math.random() * pool.reduce((s, c) => s + c[1], 0), pick = pool[0][0];
    for (const [v, pr] of pool) { r -= pr; if (r <= 0) { pick = v; break; } }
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
    while (Date.now() - t0 < 60) trainBatch(10);           // work ~60ms…
    if (Date.now() - lastHist > 20000) { evalLoss = measure(); if (evalLoss) { lossHistory.push(+evalLoss.toFixed(3)); if (lossHistory.length > 200) lossHistory.shift(); } lastHist = Date.now(); }
    if (Date.now() - lastReport > 2000) { report(); lastReport = Date.now(); }
    if (Date.now() - lastSave > 60000) { save(); lastSave = Date.now(); }
    setTimeout(loop, 30);                                    // …then rest ~30ms (about two-thirds of one CPU core)
  } else setTimeout(loop, 500);
}
function report() {
  if (!vocab) return parentPort.postMessage({ type: "status", version: VERSION, steps: 0, loss: null, lossHistory: [], vocab: 0, sentences: 0, wordsRead: 0, training });
  parentPort.postMessage({ type: "status", version: VERSION, steps, loss: evalLoss != null ? evalLoss : lossAvg, trainLoss: lossAvg, lossHistory: lossHistory.slice(-60), vocab: V, sentences: sentences.length, wordsRead, training, params: E.length + W1.length + W2.length + b1.length + b2.length, size: { C, D, H } });
}

parentPort.on("message", (m) => {
  if (m.type === "corpus") { setCorpus(m.texts); report(); }
  else if (m.type === "train") { training = !!m.on; report(); if (!m.on) save(); }
  else if (m.type === "generate") parentPort.postMessage({ type: "gen", id: m.id, text: generate(m.seed || "", m.max || 24, m.temp || 0.8) });
  else if (m.type === "save") save();
});
load();
loop();
setTimeout(() => { if (vocab) report(); }, 100);
