// Nova AI server: serves the app, saves its brain + chats to disk, looks things up on the web,
// and lets Nova teach itself: slowly by default, or non-stop from many free sources (no AI services).
// Everything it teaches itself is also written to readable .txt files in the "knowledge" folder.
// No dependencies. Run with:  node server.js   (optional: PORT=4000, CURIOSITY_SECONDS=60)
const http = require("http");
const fs = require("fs");
const path = require("path");
const os = require("os");

const PORT = Number(process.env.PORT) || 3000;
const CALM_EVERY = Math.max(20, Number(process.env.CURIOSITY_SECONDS) || 60) * 1000; // one topic per minute when non-stop is off
const MAX_SELF_MEMORIES = 150000; // oldest self-learned facts are forgotten past this (keeps the app fast)
const MAX_POOL = 10000;           // max jokes / fun facts / advice kept
const ROOT = __dirname;
const PUBLIC = path.join(ROOT, "public");
const DATA = path.join(ROOT, "data");
const KNOWLEDGE = path.join(ROOT, "knowledge");
fs.mkdirSync(DATA, { recursive: true });
fs.mkdirSync(KNOWLEDGE, { recursive: true });

const STORES = { brain: "brain.json", chats: "chats.json" };
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8" };
const MAX_BODY = 25 * 1024 * 1024;

function send(res, code, body, type = "application/json") {
  res.writeHead(code, { "Content-Type": type, "Cache-Control": "no-store" });
  res.end(body);
}
function readStore(name) {
  try { return fs.readFileSync(path.join(DATA, STORES[name]), "utf8"); } catch { return "null"; }
}
function writeFileAtomic(file, text) {
  const tmp = file + ".tmp";
  fs.writeFileSync(tmp, text);
  fs.renameSync(tmp, file); // atomic swap so a crash never leaves a half-written file
}
function readBody(req) {
  return new Promise((resolve, reject) => {
    let body = "", size = 0;
    req.on("data", (c) => { size += c.length; if (size > MAX_BODY) { reject(new Error("too large")); req.destroy(); } else body += c; });
    req.on("end", () => resolve(body));
    req.on("error", reject);
  });
}
let settingsCache = { at: 0, v: { on: true, nonstop: false } };
function settings() {
  if (Date.now() - settingsCache.at < 1000) return settingsCache.v;
  let v;
  try { const b = JSON.parse(readStore("brain")) || {}; v = { on: b.selfLearning !== false, nonstop: !!(b.nonstop || b.turbo), own: b.ownBrain !== false, llm: b.llm || null }; }
  catch { v = { on: true, nonstop: false, own: true, llm: null }; }
  settingsCache = { at: Date.now(), v };
  return v;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- Polite fetching: each website gets its own pace, and we back off when one says "slow down" ----------
const UA = "NovaAI/1.0 (personal hobby chatbot)";
const PACE = { "wikipedia.org": 1100, "api.dictionaryapi.dev": 600, "api.datamuse.com": 300, "opentdb.com": 5500,
  "uselessfacts.jsph.pl": 1200, "catfact.ninja": 1200, "official-joke-api.appspot.com": 2500, "api.adviceslip.com": 3000, "api.duckduckgo.com": 300 };
const hostState = {};
function hostKey(u) { const h = new URL(u).hostname; return Object.keys(PACE).find((k) => h.endsWith(k)) || h; }
// ---------- Console log: every request, response and brain step, for the "live code output" panel ----------
const consoleLog = []; let consoleId = 0;
function log(type, msg, data) {
  consoleLog.push({ id: ++consoleId, at: Date.now(), type, msg, data: data == null ? undefined : String(data).slice(0, 600) });
  if (consoleLog.length > 2000) consoleLog.splice(0, consoleLog.length - 2000);
}
const short = (u) => u.replace(/^https?:\/\//, "").replace(/(utm_[a-z]+=[^&]*&?)/g, "").slice(0, 140);
const kb = (n) => (n >= 1024 ? (n / 1024).toFixed(1) + "KB" : n + "B");

async function getJSON(u, { quiet404 } = {}) {
  const key = hostKey(u), st = (hostState[key] = hostState[key] || { next: 0, slowUntil: 0 });
  const wait = Math.max(st.next, st.slowUntil) - Date.now();
  st.next = Math.max(Date.now(), st.next, st.slowUntil) + (PACE[key] || 500);
  if (wait > 0) await sleep(wait);
  const t0 = Date.now();
  log("req", `GET ${short(u)}`);
  let r;
  try { r = await fetch(u, { headers: { "User-Agent": UA, Accept: "application/json" }, signal: AbortSignal.timeout(12000) }); }
  catch (e) { log("err", `✗ ${key} · ${e.name === "TimeoutError" ? "timed out" : e.message}`); throw e; }
  const ms = Date.now() - t0;
  if (r.status === 429) {
    const retry = Math.min(300, Number(r.headers.get("retry-after")) || 30);
    log("warn", `← 429 Too Many Requests · ${key} · ${ms}ms · backing off ${retry}s`);
    if (Date.now() > st.slowUntil) think(`${key} asked me to slow down, so I'm giving it ${retry} seconds.`);
    st.slowUntil = Date.now() + retry * 1000;
    throw new Error("HTTP 429");
  }
  const text = await r.text();
  log(r.ok ? "res" : "err", `← ${r.status} ${r.statusText || ""} · ${key} · ${ms}ms · ${kb(Buffer.byteLength(text))}`, text.replace(/\s+/g, " "));
  if (r.status === 404 && quiet404) return null;
  if (!r.ok) throw new Error("HTTP " + r.status);
  return JSON.parse(text);
}
function firstSentences(text, max = 3, limit = 480) {
  // split only where a sentence really ends (". " then a capital letter), so numbers like 8,848.86 stay whole
  const parts = text.replace(/\s+/g, " ").trim().split(/(?<=[.!?])\s+(?=[A-Z"'(\[])/);
  let out = "";
  for (const p of parts.slice(0, max)) { if ((out + " " + p).length > limit && out) break; out += (out ? " " : "") + p; }
  return out.trim();
}
async function wikiSummary(title, full) {
  const p = await getJSON("https://en.wikipedia.org/api/rest_v1/page/summary/" + encodeURIComponent(title.replace(/ /g, "_")), { quiet404: true });
  if (!p || !p.extract || p.type === "disambiguation") return null;
  return { title: p.title, image: (p.thumbnail && p.thumbnail.source) || null, answer: full ? firstSentences(p.extract, 12, 2500) : firstSentences(p.extract), url: (p.content_urls && p.content_urls.desktop && p.content_urls.desktop.page) || "https://en.wikipedia.org/wiki/" + encodeURIComponent(p.title) };
}
// full = more sentences, for Nova's step-by-step reasoning to search through
async function webLookup(q, full) {
  try {
    const d = await getJSON("https://api.duckduckgo.com/?format=json&no_html=1&skip_disambig=1&q=" + encodeURIComponent(q));
    if (d.Answer && typeof d.Answer === "string") return { answer: d.Answer, title: "DuckDuckGo", url: "https://duckduckgo.com/?q=" + encodeURIComponent(q) };
    if (d.AbstractText) return { answer: full ? firstSentences(d.AbstractText, 12, 2500) : firstSentences(d.AbstractText), title: d.Heading || d.AbstractSource || "DuckDuckGo", url: d.AbstractURL || "https://duckduckgo.com/?q=" + encodeURIComponent(q), topic: d.Heading };
    if (d.Definition) return { answer: d.Definition, title: d.DefinitionSource || "Dictionary", url: d.DefinitionURL || "https://duckduckgo.com/?q=" + encodeURIComponent(q) };
  } catch {}
  const s = await getJSON("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=1&srsearch=" + encodeURIComponent(q));
  const hit = s.query && s.query.search && s.query.search[0];
  if (!hit) return null;
  const sum = await wikiSummary(hit.title, full);
  return sum && { answer: sum.answer, title: sum.title + " · Wikipedia", url: sum.url, topic: sum.title };
}

// ---------- Matching self-learned facts (done here so a huge brain stays fast) ----------
const STOP = new Set("a an the is are am was were be to of and or in on at it this that do does did i me my you your so just please can could would what who whom whose which where when why how tell about explain describe define definition meaning mean means know anything something some info information word".split(" "));
const SYN = { u: "you", ur: "your", r: "are", whats: "what", fav: "favorite", favourite: "favorite", colour: "color" };
function stem(w) {
  if (w.length > 5 && w.endsWith("ing")) return w.slice(0, -3);
  if (w.length > 4 && w.endsWith("ed")) return w.slice(0, -2);
  if (w.length > 4 && w.endsWith("ies")) return w.slice(0, -3) + "y";
  if (w.length > 3 && w.endsWith("s") && !w.endsWith("ss")) return w.slice(0, -1);
  return w;
}
function tokens(s) {
  const all = s.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[’']/g, "").replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/).filter(Boolean).map((w) => stem(SYN[w] || w));
  return [...new Set(all.filter((w) => !STOP.has(w)))];
}
const index = new Map(); // token -> Set of memory positions
let memToks = [];
const titleOf = (m) => m.title.replace(/\s*\(.*\)$/, "");
function indexAll() {
  index.clear();
  memToks = self.memories.map((m, i) => { const tk = tokens(titleOf(m)); for (const t of tk) { if (!index.has(t)) index.set(t, new Set()); index.get(t).add(i); } return tk; });
}
function indexOne(i) {
  const tk = tokens(titleOf(self.memories[i]));
  memToks[i] = tk;
  for (const t of tk) { if (!index.has(t)) index.set(t, new Set()); index.get(t).add(i); }
}
function matchSelf(q) {
  const qt = tokens(q);
  if (!qt.length) return null;
  const N = self.memories.length + 1;
  const w = (t) => Math.log(1 + N / ((index.get(t) ? index.get(t).size : 0) + 0.5));
  const cands = new Set();
  for (const t of qt) for (const i of index.get(t) || []) cands.add(i);
  let best = null, bestScore = 0;
  const qTotal = qt.reduce((s, t) => s + w(t), 0);
  for (const i of cands) {
    const mt = memToks[i]; if (!mt || !mt.length || self.memories[i].doubt) continue; // you said this was wrong
    const hitQ = qt.filter((t) => mt.includes(t)).reduce((s, t) => s + w(t), 0);
    const hitM = mt.filter((t) => qt.includes(t)).reduce((s, t) => s + w(t), 0);
    const mTotal = mt.reduce((s, t) => s + w(t), 0);
    const r = hitQ / qTotal, p = hitM / mTotal, f = r && p ? (2 * r * p) / (r + p) : 0;
    if (f > bestScore || (f === bestScore && best != null && self.memories[i].kind === "topic" && self.memories[best].kind !== "topic")) { bestScore = f; best = i; }
  }
  if (best == null) return null;
  const m = self.memories[best];
  // Strict rules, so a near-miss never becomes a confident wrong answer:
  const nums = (s) => (String(s).match(/\d+(?:\.\d+)?/g) || []).sort().join(",");
  if (nums(q) && nums(q) !== nums(m.title)) return { conf: 0, rejected: `numbers differ from "${m.title}"` };   // "root of 81" ≠ "root of 49"
  const need = m.kind === "trivia" || m.kind === "word" ? 0.9 : 0.6;                                         // trivia & dictionary must be near-exact
  if (bestScore < need) return { conf: 0, rejected: `only ${Math.round(bestScore * 100)}% like "${m.title}"` };
  const unknown = qt.filter((t) => !index.has(t));                                                          // a word it has never seen = different topic
  if (unknown.length && bestScore < 0.85) return { conf: 0, rejected: `never seen "${unknown.join(", ")}"` };
  return { conf: bestScore, title: m.title, a: m.a, url: m.url, source: m.source };
}

// ---------- Self state ----------
const SELF_FILE = path.join(DATA, "self.json");
const SEEDS = ["Universe", "Ocean", "Human brain", "Music", "Robot", "Dinosaur", "Volcano", "Ancient Egypt", "Computer", "Mathematics",
  "Black hole", "Octopus", "Rainforest", "Electricity", "Video game", "Moon", "Artificial intelligence", "Chemistry", "Photography", "Invention",
  "Football", "Medicine", "Philosophy", "Mythology", "Space exploration", "Weather", "Language", "Cooking", "Architecture", "Economics",
  "Biology", "Physics", "History", "Art", "Sport", "Technology", "Geography", "Literature", "Film", "Religion"];
let self = (() => {
  try { const s = JSON.parse(fs.readFileSync(SELF_FILE, "utf8")); if (s && Array.isArray(s.memories)) return s; } catch {}
  return { born: Date.now(), memories: [], thoughts: [], queue: [], seen: [] };
})();
for (const m of self.memories) { m.kind = m.kind || "topic"; m.source = m.source || "Wikipedia"; delete m.q; }
self.words = self.words || [];
self.pools = self.pools || { jokes: [], facts: [], advice: [] };
self.sources = self.sources || {};
self.studied = self.studied || self.memories.length;
self.done = self.done || {};
const seen = new Set(self.seen.map((t) => t.toLowerCase()));
const poolSeen = { jokes: new Set(self.pools.jokes), facts: new Set(self.pools.facts), advice: new Set(self.pools.advice) };
indexAll();
setImmediate(() => { buildLinks(); log("think", `connected ${links.size.toLocaleString()} topics into a web of ideas`); });
let dirty = false, studyingNow = [], lastCalm = Date.now() - CALM_EVERY + 5000;
const recentLearned = []; // timestamps, for "learned per minute"

function saveSelf() {
  self.seen = [...seen].slice(-300000);
  writeFileAtomic(SELF_FILE, JSON.stringify(self));
  dirty = false;
}
setInterval(() => { if (dirty) try { saveSelf(); } catch {} }, 15000);
function think(text) {
  if (!self || !self.thoughts) return;
  self.thoughts.push({ at: Date.now(), text });
  if (typeof log === "function") log("think", text);
  if (self.thoughts.length > 500) self.thoughts.splice(0, self.thoughts.length - 500);
  dirty = true;
}
const boring = (t) => /^(list of|lists of|index of|outline of|timeline of|glossary of|bibliography|\d{1,4}( bc| ad)?$|\d{4} in |\d{4}s? |wikipedia|template|category|help:|portal:|iso |isbn|doi )/i.test(t) || t.length > 60;
const pickOne = (a) => a[Math.floor(Math.random() * a.length)];
const shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

// ---------- Readable knowledge files: knowledge/YYYY-MM-DD.txt ----------
const pad = (n) => String(n).padStart(2, "0");
// Live feed: the last things it read, so you can watch what it sees
const live = []; let liveId = 0;
function writeKnowledge(entry) {
  live.push({ id: ++liveId, at: Date.now(), title: entry.title, text: entry.text, url: entry.url || null, source: entry.source, image: entry.image || null, from: entry.from || null, kind: entry.kind || "fun" });
  if (live.length > 200) live.shift();
  const d = new Date();
  const file = path.join(KNOWLEDGE, `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}.txt`);
  const head = `[${pad(d.getHours())}:${pad(d.getMinutes())}] ${entry.title}  (${entry.source})`;
  const text = `${head}\n${entry.text}${entry.url ? `\nSource: ${entry.url}` : ""}\n\n`;
  fs.appendFile(file, text, () => {});
  log("file", `append knowledge/${path.basename(file)} (+${kb(Buffer.byteLength(text))})`);
}

// ---------- Remembering ----------
function counted(source, n = 1) {
  self.sources[source] = (self.sources[source] || 0) + n;
  self.studied += n; dirty = true;
  const now = Date.now();
  for (let i = 0; i < n; i++) recentLearned.push(now);
  while (recentLearned.length && now - recentLearned[0] > 60000) recentLearned.shift();
  if (Math.floor((self.studied - n) / 1000) !== Math.floor(self.studied / 1000)) think(`Milestone: I've now taught myself ${Math.floor(self.studied / 1000) * 1000} things!`);
}
// ---------- Thinking: a map of how topics connect ----------
// Two topics are linked when one made Nova curious about the other, or one's summary mentions the other.
const links = new Map();            // lowercase title -> Set of titles
const topicByName = new Map();      // lowercase short title -> title
const shortTitle = (t) => t.replace(/\s*\(.*\)$/, "");
function link(a, b) {
  if (!a || !b || a === b) return;
  for (const [x, y] of [[a, b], [b, a]]) { const k = x.toLowerCase(); if (!links.has(k)) links.set(k, new Set()); links.get(k).add(y); }
}
function mentionsIn(text) {
  const ws = String(text).toLowerCase().replace(/[^a-z0-9\s'-]/g, " ").split(/\s+/).filter(Boolean), found = new Set();
  for (let i = 0; i < ws.length; i++) for (let n = 1; n <= 4 && i + n <= ws.length; n++) {
    const t = topicByName.get(ws.slice(i, i + n).join(" "));
    if (t) found.add(t);
  }
  return found;
}
function addTopicName(title) { const s = shortTitle(title).toLowerCase(); if (s.length >= 4 && !STOP.has(s)) topicByName.set(s, title); }
function buildLinks() {
  links.clear(); topicByName.clear();
  const topics = self.memories.filter((m) => m.kind === "topic");
  for (const m of topics) addTopicName(m.title);
  for (const m of topics) { link(m.title, m.from); for (const t of mentionsIn(m.a)) link(m.title, t); }
}
function connectNew(title, text, from) {
  addTopicName(title);
  link(title, from);
  const found = [...mentionsIn(text)].filter((t) => t !== title);
  for (const t of found) link(title, t);
  if (found.length >= 2 && Math.random() < 0.2) think(`I noticed something: ${title} connects ${found[0]} and ${found[1]}.`);
}
function findTopic(q) {
  const exact = topicByName.get(shortTitle(String(q)).toLowerCase().replace(/^(the|a|an)\s+/, ""));
  if (exact) return exact;
  const qt = tokens(q); if (!qt.length) return null;
  let best = null, bestScore = 0;
  const cands = new Set(); for (const t of qt) for (const i of index.get(t) || []) cands.add(i);
  for (const i of cands) {
    const m = self.memories[i]; if (m.kind !== "topic") continue;
    const mt = memToks[i]; const hit = qt.filter((t) => mt.includes(t)).length;
    const f = (2 * hit) / (qt.length + mt.length);
    if (f > bestScore) { bestScore = f; best = m.title; }
  }
  return bestScore >= 0.5 ? best : null;
}
function connectionPath(a, b) {
  const start = findTopic(a), goal = findTopic(b);
  if (!start || !goal) return { missing: !start ? a : b };
  if (start === goal) return { path: [start] };
  const prev = new Map([[start.toLowerCase(), null]]), queue = [start];
  while (queue.length && prev.size < 50000) {
    const cur = queue.shift();
    if (cur.toLowerCase() === goal.toLowerCase()) break;
    for (const n of links.get(cur.toLowerCase()) || []) if (!prev.has(n.toLowerCase())) { prev.set(n.toLowerCase(), cur); queue.push(n); }
  }
  if (!prev.has(goal.toLowerCase())) return { start, goal, path: null };
  const path = []; let k = goal;
  while (k) { path.unshift(k); k = prev.get(k.toLowerCase()); }
  return { start, goal, path: path.slice(0, 7) };
}

function remember({ title, a, url, kind, source, from, image }) {
  const key = (kind + ":" + title).toLowerCase();
  if (seen.has(key)) return false;
  seen.add(key);
  self.memories.push({ title, a, url: url || null, kind, source, from: from || null, at: Date.now() });
  if (self.memories.length > MAX_SELF_MEMORIES) { self.memories.splice(0, self.memories.length - MAX_SELF_MEMORIES); indexAll(); }
  else indexOne(self.memories.length - 1);
  counted(source);
  if (kind === "topic") connectNew(title, a, from);
  log("mem", `remember({ kind: "${kind}", title: ${JSON.stringify(title.slice(0, 70))} }) → memory #${self.memories.length.toLocaleString()} · index +${(memToks[self.memories.length - 1] || []).length} tokens`);
  writeKnowledge({ title, text: a, url, source, image, from, kind });
  return true;
}
function rememberPool(type, text, source) {
  text = String(text || "").trim();
  if (!text || poolSeen[type].has(text)) return false;
  poolSeen[type].add(text); self.pools[type].push(text);
  log("mem", `pools.${type}.push(${JSON.stringify(text.slice(0, 60))}${text.length > 60 ? "…" : ""}) → ${self.pools[type].length} ${type}`);
  if (self.pools[type].length > MAX_POOL) self.pools[type].shift();
  counted(source);
  writeKnowledge({ title: { jokes: "Joke", facts: "Fun fact", advice: "Advice" }[type], text, source });
  return true;
}

// ---------- Topic curiosity (Wikipedia) ----------
const topicSeen = (t) => seen.has(("topic:" + t).toLowerCase()) || seen.has(t.toLowerCase());
async function linksOf(title, n) {
  const d = await getJSON("https://en.wikipedia.org/w/api.php?action=query&prop=links&plnamespace=0&pllimit=200&format=json&redirects=1&titles=" + encodeURIComponent(title));
  const pages = Object.values((d.query && d.query.pages) || {});
  const links = (pages[0] && pages[0].links || []).map((l) => l.title).filter((t) => !boring(t) && !topicSeen(t));
  return shuffle(links).slice(0, n);
}
function queue(topic, from, front) {
  if (!topic || topicSeen(topic) || self.queue.some((q) => q.topic.toLowerCase() === topic.toLowerCase())) return;
  self.queue[front ? "unshift" : "push"]({ topic, from });
  if (self.queue.length > 5000) self.queue.length = 5000;
}
async function nextTopic() {
  while (self.queue.length) { const q = self.queue.shift(); if (!topicSeen(q.topic)) return q; }
  const topics = self.memories.filter((m) => m.kind === "topic");
  if (topics.length && Math.random() < 0.7) {
    const base = pickOne(topics.slice(-300));
    const next = await linksOf(base.title, 12).catch(() => []);
    if (next.length) { next.slice(1).forEach((t) => queue(t, base.title)); return { topic: next[0], from: base.title }; }
  }
  const fresh = SEEDS.filter((s) => !topicSeen(s));
  if (fresh.length) return { topic: pickOne(fresh), from: null };
  const r = await getJSON("https://en.wikipedia.org/api/rest_v1/page/random/summary");
  return { topic: r.title, from: null, random: true };
}
async function studyTopic(item, { forced, quiet } = {}) {
  studyingNow.push(item.topic);
  try {
    const sum = await wikiSummary(item.topic);
    if (!sum) { seen.add(("topic:" + item.topic).toLowerCase()); if (forced) think(`I couldn't find a clear answer about "${item.topic}".`); return null; }
    if (topicSeen(sum.title) && !forced) { seen.add(("topic:" + item.topic).toLowerCase()); return null; }
    seen.delete(("topic:" + sum.title).toLowerCase());
    if (!remember({ title: sum.title, a: sum.answer, url: sum.url, kind: "topic", source: "Wikipedia", from: item.from, image: sum.image })) return forced ? sum : null;
    seen.add(sum.title.toLowerCase());
    const fact = sum.answer.split(/(?<=[.!?])\s/)[0];
    if (!quiet || Math.random() < 0.03) think(forced ? `You asked me to study "${sum.title}". ${fact}`
      : item.from ? `Reading about ${item.from} made me ask myself: what is ${sum.title}? ${fact}`
      : item.random ? `I picked a random question for myself: what is ${sum.title}? ${fact}`
      : `I asked myself: what is ${sum.title}? ${fact}`);
    // new words to look up later, taken from what it just read
    for (const w of (sum.answer.toLowerCase().match(/\b[a-z]{7,16}\b/g) || [])) if (!seen.has("word:" + w) && !self.words.includes(w)) self.words.push(w);
    if (self.words.length > 5000) self.words.splice(0, self.words.length - 5000);
    const want = forced ? 4 : self.queue.length < 100 ? 10 : 0;
    if (want) { const ts = await linksOf(sum.title, want).catch(() => []); for (const t of ts) queue(t, sum.title, !!forced); if (ts.length) log("queue", `queue.push(${ts.slice(0, 4).map((t) => JSON.stringify(t)).join(", ")}${ts.length > 4 ? ", …" : ""}) → ${self.queue.length} waiting`); }
    return sum;
  } catch { return null; }
  finally { studyingNow = studyingNow.filter((t) => t !== item.topic); }
}

// ---------- Other free sources ----------
async function studyWord() {
  let w = self.words.shift();
  if (!w) {
    const base = pickOne(self.memories.filter((m) => m.kind === "topic").slice(-100)) || { title: pickOne(SEEDS) };
    const rel = await getJSON("https://api.datamuse.com/words?max=20&ml=" + encodeURIComponent(titleOf(base).toLowerCase()));
    for (const r of rel || []) if (/^[a-z]{4,16}$/.test(r.word) && !seen.has("word:" + r.word)) self.words.push(r.word);
    w = self.words.shift();
    if (!w) return 0;
  }
  if (seen.has("word:" + w)) return 0;
  const d = await getJSON("https://api.dictionaryapi.dev/api/v2/entries/en/" + encodeURIComponent(w), { quiet404: true });
  if (!Array.isArray(d) || !d[0] || !d[0].meanings) { seen.add("word:" + w); return 0; }
  const parts = d[0].meanings.slice(0, 2).map((m) => `(${m.partOfSpeech}) ${m.definitions[0] && m.definitions[0].definition}`).filter((x) => !/undefined/.test(x));
  if (!parts.length) { seen.add("word:" + w); return 0; }
  return remember({ title: d[0].word, a: `${d[0].word}: ${parts.join(" Also ")}`, url: (d[0].sourceUrls || [])[0], kind: "word", source: "Dictionary" }) ? 1 : 0;
}
let triviaToken = null;
async function studyTrivia() {
  if (self.done.trivia && Date.now() - self.done.trivia < 864e5) return -1;
  if (!triviaToken) { const t = await getJSON("https://opentdb.com/api_token.php?command=request"); triviaToken = t.token; }
  const d = await getJSON("https://opentdb.com/api.php?amount=50&encode=url3986&token=" + triviaToken);
  if (d.response_code === 4) { self.done.trivia = Date.now(); triviaToken = null; think("I've learned every trivia question the Open Trivia Database has! I'll check for new ones tomorrow."); return -1; }
  if (d.response_code === 3) { triviaToken = null; return 0; }
  let n = 0;
  for (const q of d.results || []) {
    const question = decodeURIComponent(q.question), ans = decodeURIComponent(q.correct_answer);
    if (remember({ title: question, a: `${ans}.`, kind: "trivia", source: "Trivia" })) n++;
  }
  return n;
}
let dupStreak = 0;
async function studyFun() {
  const before = self.studied;
  const roll = Math.random();
  if (roll < 0.4) { const f = await getJSON("https://uselessfacts.jsph.pl/api/v2/facts/random?language=en"); rememberPool("facts", f.text, "Fun facts"); }
  else if (roll < 0.6) { const f = await getJSON("https://catfact.ninja/fact"); rememberPool("facts", f.fact, "Fun facts"); }
  else if (roll < 0.85) { const js = await getJSON("https://official-joke-api.appspot.com/random_ten"); for (const j of js || []) rememberPool("jokes", `${j.setup} ${j.punchline}`, "Jokes"); }
  else { const a = await getJSON("https://api.adviceslip.com/advice"); rememberPool("advice", a.slip && a.slip.advice, "Advice"); }
  const got = self.studied - before;
  dupStreak = got ? 0 : dupStreak + 1;
  return got;
}

// ---------- The research lanes: each source runs in its own loop while non-stop is on ----------
function lane(name, fn, restMs = 0) {
  (async function loop() {
    for (;;) {
      const s = settings();
      if (!s.on || !s.nonstop) { await sleep(2000); continue; }
      let got = 0;
      try { got = await fn(); } catch (e) { log("err", `lane ${name}: ${e.message}`); await sleep(5000); }
      if (got === -1) await sleep(10 * 60000);          // that source is finished for now
      else if (name === "fun" && dupStreak > 25) { dupStreak = 0; await sleep(10 * 60000); } // mostly repeats, rest a while
      else if (restMs) await sleep(restMs);
    }
  })();
}
lane("topics", () => nextTopic().then((it) => it && studyTopic(it, { quiet: true })).then((r) => (r ? 1 : 0)));
lane("words", studyWord);
lane("trivia", studyTrivia);
lane("fun", studyFun);

// Calm mode (non-stop off): one topic every minute. Plus a progress note every minute while non-stop is on.
let lastReport = Date.now(), reportFrom = self.studied, reportSources = { ...self.sources };
setInterval(async () => {
  const s = settings();
  if (s.on && s.nonstop && Date.now() - lastReport >= 60000) {
    const n = self.studied - reportFrom;
    const parts = Object.entries(self.sources).map(([k, v]) => [k, v - (reportSources[k] || 0)]).filter(([, v]) => v > 0).map(([k, v]) => `${v} ${k.toLowerCase()}`);
    think(n ? `Non-stop research: learned ${n} things in the last minute (${parts.join(", ")}).` : "Non-stop research: the sources are resting, waiting to continue.");
    lastReport = Date.now(); reportFrom = self.studied; reportSources = { ...self.sources };
  }
  if (!s.nonstop) { lastReport = Date.now(); reportFrom = self.studied; reportSources = { ...self.sources }; }
  if (s.on && !s.nonstop && Date.now() - lastCalm >= CALM_EVERY) {
    lastCalm = Date.now();
    const it = await nextTopic().catch(() => null);
    if (it) await studyTopic(it);
  }
}, 1000);

// ---------- Nova's own neural network (trains in a background thread, see own-brain.js) ----------
const { Worker } = require("worker_threads");
let ownStatus = { steps: 0, loss: null, vocab: 0, training: false, lossHistory: [] }, ownWorker = null, genId = 0, lastOwnTrain = null, lastDream = Date.now(), lastOwnLog = 0;
const genWait = new Map();
function ownCorpus() {
  const texts = self.memories.map((m) => m.a).concat(self.pools.facts, self.pools.jokes, self.pools.advice);
  try { const b = JSON.parse(readStore("brain")) || {}; for (const m of b.memories || []) texts.push(String(m.a).split("|")[0]); } catch {}
  return texts.slice(-60000);
}
function ownThink(seed, max) {
  return new Promise((resolve) => {
    if (!ownWorker) return resolve("");
    const id = ++genId; genWait.set(id, resolve);
    ownWorker.postMessage({ type: "generate", id, seed: seed || "", max: max || 24 });
    setTimeout(() => { if (genWait.has(id)) { genWait.delete(id); resolve(""); } }, 4000);
  });
}
try {
  ownWorker = new Worker(path.join(ROOT, "own-brain.js"), { workerData: { dataDir: DATA } });
  ownWorker.on("message", (m) => {
    if (m.type === "status") ownStatus = m;
    else if (m.type === "gen") { const r = genWait.get(m.id); if (r) { genWait.delete(m.id); r(m.text); } }
  });
  ownWorker.on("error", (e) => { log("err", "own neural network crashed: " + e.message); ownWorker = null; });
  ownWorker.postMessage({ type: "corpus", texts: ownCorpus() });
  setInterval(() => ownWorker && ownWorker.postMessage({ type: "corpus", texts: ownCorpus() }), 10 * 60000); // reread what it learned
} catch (e) { log("err", "own neural network didn't start: " + e.message); }
setInterval(async () => {
  if (!ownWorker) return;
  const on = settings().own;
  if (on !== lastOwnTrain) { ownWorker.postMessage({ type: "train", on }); lastOwnTrain = on; log("own", on ? "own neural network: training" : "own neural network: paused"); }
  if (on && ownStatus.steps && Date.now() - lastOwnLog > 15000) { log("own", `own neural network: ${ownStatus.steps.toLocaleString()} training steps · loss ${ownStatus.loss ? ownStatus.loss.toFixed(3) : "?"} (lower = smarter)`); lastOwnLog = Date.now(); }
  if (on && ownStatus.steps > 3000 && Date.now() - lastDream > 4 * 60000) {
    lastDream = Date.now();
    const t = await ownThink("", 22);
    if (t) think(`My own neural network dreamed: "${t}"`);
  }
}, 2000);
process.on("SIGINT", () => { try { ownWorker && ownWorker.postMessage({ type: "save" }); } catch {} });

// ---------- HTTP ----------
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x");

  if (url.pathname === "/api/web") {
    const q = (url.searchParams.get("q") || "").trim().slice(0, 200);
    if (!q) return send(res, 400, '{"error":"missing q"}');
    try {
      const result = await webLookup(q, url.searchParams.get("full") === "1");
      live.push({ id: ++liveId, at: Date.now(), title: "Search: " + q, text: result ? result.answer : "No results found.", url: result ? result.url : null, source: "Web search", image: null, from: "you asked in chat", kind: "search" });
      if (live.length > 200) live.shift();
      if (result && result.topic) { // what you ask about makes Nova curious about related things
        linksOf(result.topic, 4).then((ts) => { ts.forEach((t) => queue(t, result.topic, true)); if (ts.length) think(`You asked about ${result.topic}. Now I'm curious about ${ts.join(", ")}.`); }).catch(() => {});
      }
      return send(res, 200, JSON.stringify(result ? { ok: true, ...result } : { ok: false, reason: "nothing found" }));
    } catch (e) {
      return send(res, 502, JSON.stringify({ ok: false, reason: "offline", detail: String(e.message) }));
    }
  }

  if (url.pathname === "/api/self/match") {
    const mq = String(url.searchParams.get("q") || "").slice(0, 300), t0 = Date.now(), m = matchSelf(mq);
    log("match", `matchSelf(${JSON.stringify(mq)}) → ${m && m.title ? JSON.stringify(m.title.slice(0, 60)) + " " + Math.round(m.conf * 100) + "%" : m && m.rejected ? "rejected: " + m.rejected : "no match"} · searched ${self.memories.length.toLocaleString()} memories in ${Date.now() - t0}ms`);
    return send(res, 200, JSON.stringify(m || { conf: 0 }));
  }
  if (url.pathname === "/api/self/console") {
    const after = Number(url.searchParams.get("after")) || 0;
    return send(res, 200, JSON.stringify({ lines: consoleLog.filter((x) => x.id > after).slice(-400) }));
  }
  if (url.pathname === "/api/self/live") {
    const after = Number(url.searchParams.get("after")) || 0;
    return send(res, 200, JSON.stringify({ items: live.filter((x) => x.id > after).slice(-60), reading: studyingNow }));
  }
  // ---- Real thinking: an offline model run by Ollama on this same computer (never the internet) ----
  if (url.pathname === "/api/llm/status") {
    try {
      const r = await fetch("http://127.0.0.1:11434/api/tags", { signal: AbortSignal.timeout(2500) });
      const d = await r.json();
      return send(res, 200, JSON.stringify({ ok: true, models: (d.models || []).map((m) => ({ name: m.name, size: m.size })) }));
    } catch { return send(res, 200, '{"ok":false}'); }
  }
  if (url.pathname === "/api/llm/chat" && req.method === "POST") {
    try {
      const { model, messages } = JSON.parse(await readBody(req));
      const t0 = Date.now();
      log("llm", `thinking with ${model} · ${messages.length} messages of context`);
      const r = await fetch("http://127.0.0.1:11434/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: AbortSignal.timeout(180000),
        body: JSON.stringify({ model, messages, stream: false, options: { temperature: 0.7, num_predict: 400 } }),
      });
      const d = await r.json();
      if (!r.ok || !d.message) throw new Error(d.error || "HTTP " + r.status);
      log("llm", `← ${model} answered in ${((Date.now() - t0) / 1000).toFixed(1)}s`, d.message.content);
      return send(res, 200, JSON.stringify({ ok: true, text: d.message.content.trim() }));
    } catch (e) { log("err", "offline model: " + e.message); return send(res, 200, JSON.stringify({ ok: false, error: String(e.message) })); }
  }
  // ---- Nova's guidelines: read fresh from guidelines.txt every time, so edits apply right away ----
  if (url.pathname === "/api/guidelines") {
    let raw = "";
    try { raw = fs.readFileSync(path.join(ROOT, "guidelines.txt"), "utf8"); } catch {}
    const sections = { normal: [], "brain off": [] };
    let cur = "normal";
    for (const line of raw.replace(/\r/g, "").split("\n")) {
      const sec = line.trim().match(/^\[(.+)\]$/);
      if (sec) { cur = sec[1].trim().toLowerCase(); if (!sections[cur]) sections[cur] = []; continue; }
      if (/^\s*#/.test(line)) continue; // notes for you
      sections[cur].push(line);
    }
    const tidy = (a) => a.join("\n").replace(/\n{3,}/g, "\n\n").trim();
    return send(res, 200, JSON.stringify({ found: !!raw, normal: tidy(sections.normal), custom: tidy(sections["brain off"]), raw }));
  }
  if (url.pathname === "/api/own/status") return send(res, 200, JSON.stringify({ ...ownStatus, running: !!ownWorker }));
  if (url.pathname === "/api/own/think") {
    const text = await ownThink(String(url.searchParams.get("seed") || "").slice(0, 80), 26);
    log("own", `own neural network wrote: ${JSON.stringify(text)}`);
    return send(res, 200, JSON.stringify({ text, steps: ownStatus.steps, loss: ownStatus.loss }));
  }
  if (url.pathname === "/api/self/connect") {
    const a = String(url.searchParams.get("a") || "").slice(0, 100), b = String(url.searchParams.get("b") || "").slice(0, 100);
    const r = connectionPath(a, b);
    const steps = (r.path || []).map((t) => { const m = self.memories.find((x) => x.kind === "topic" && x.title === t); return { title: t, fact: m ? m.a.split(/(?<=[.!?])\s/)[0] : "" }; });
    log("think", `connect(${JSON.stringify(a)}, ${JSON.stringify(b)}) → ${r.path ? r.path.join(" → ") : r.missing ? "never read about " + r.missing : "no link found yet"}`);
    return send(res, 200, JSON.stringify({ ...r, steps }));
  }
  if (url.pathname === "/api/self/topic") {
    const t = findTopic(String(url.searchParams.get("q") || "").slice(0, 100));
    const m = t && self.memories.find((x) => x.kind === "topic" && x.title === t && !x.doubt);
    return send(res, 200, JSON.stringify(m ? { title: m.title, a: m.a, url: m.url, links: [...(links.get(t.toLowerCase()) || [])].slice(0, 8) } : {}));
  }
  if (url.pathname === "/api/self/doubt" && req.method === "POST") {
    try {
      const { title } = JSON.parse(await readBody(req));
      let n = 0; for (const m of self.memories) if (m.title === title) { m.doubt = (m.doubt || 0) + 1; n++; }
      if (n) { dirty = true; think(`You told me what I said about "${title}" was wrong. I won't use it anymore.`); }
      return send(res, 200, JSON.stringify({ ok: true, n }));
    } catch { return send(res, 400, '{"error":"bad request"}'); }
  }
  if (url.pathname === "/api/self/pool") {
    const p = self.pools[url.searchParams.get("type")] || [];
    return send(res, 200, JSON.stringify(p.length ? { text: pickOne(p) } : {}));
  }

  if (url.pathname === "/api/self" && req.method === "GET") {
    const s = settings();
    const now = Date.now();
    while (recentLearned.length && now - recentLearned[0] > 60000) recentLearned.shift();
    return send(res, 200, JSON.stringify({
      born: self.born, studied: self.studied, total: self.memories.length + self.pools.jokes.length + self.pools.facts.length + self.pools.advice.length,
      on: s.on, nonstop: s.nonstop, perMinute: recentLearned.length, sources: self.sources, studying: studyingNow,
      nextAt: lastCalm + CALM_EVERY, queue: self.queue.slice(0, 12), queued: self.queue.length, thoughts: self.thoughts.slice(-80),
      recent: self.memories.slice(-14).reverse().map((m) => ({ title: m.title.length > 50 ? m.title.slice(0, 47) + "…" : m.title, url: m.url, kind: m.kind })),
      knowledgeFolder: KNOWLEDGE
    }));
  }
  if (url.pathname === "/api/self/study" && req.method === "POST") {
    try {
      const { topic } = JSON.parse(await readBody(req));
      const q = String(topic || "").trim().slice(0, 120);
      if (!q) return send(res, 400, '{"error":"missing topic"}');
      const s = await getJSON("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=1&srsearch=" + encodeURIComponent(q));
      const hit = s.query && s.query.search && s.query.search[0];
      if (!hit) return send(res, 200, '{"ok":false,"reason":"nothing found"}');
      if (self.memories.some((m) => m.kind === "topic" && m.title === hit.title)) return send(res, 200, JSON.stringify({ ok: true, title: hit.title, already: true }));
      const sum = await studyTopic({ topic: hit.title, from: null }, { forced: true });
      return send(res, 200, JSON.stringify(sum ? { ok: true, title: sum.title } : { ok: false, reason: "nothing found" }));
    } catch (e) { return send(res, 502, JSON.stringify({ ok: false, reason: String(e.message).includes("429") ? "slow" : "offline" })); }
  }

  const api = url.pathname.match(/^\/api\/(brain|chats)$/);
  if (api) {
    const name = api[1];
    if (req.method === "GET") return send(res, 200, readStore(name));
    if (req.method === "PUT") {
      try {
        const body = await readBody(req);
        try { JSON.parse(body); } catch { return send(res, 400, '{"error":"bad json"}'); }
        writeFileAtomic(path.join(DATA, STORES[name]), body);
        if (name === "brain") settingsCache.at = 0;
        return send(res, 200, '{"ok":true}');
      } catch (e) { return send(res, 413, JSON.stringify({ error: String(e.message) })); }
    }
    return send(res, 405, '{"error":"method not allowed"}');
  }

  if (req.method !== "GET") return send(res, 405, "Method not allowed", "text/plain");
  let rel = decodeURIComponent(url.pathname);
  if (rel === "/") rel = "/index.html";
  const file = path.normalize(path.join(PUBLIC, rel));
  if (!file.startsWith(PUBLIC)) return send(res, 403, "Forbidden", "text/plain");
  fs.readFile(file, (err, buf) => {
    if (err) return send(res, 404, "Not found", "text/plain");
    send(res, 200, buf, TYPES[path.extname(file)] || "application/octet-stream");
  });
});

process.on("SIGINT", () => { try { if (dirty) saveSelf(); } catch {} process.exit(0); });
server.listen(PORT, "0.0.0.0", () => {
  console.log(`\n  Nova AI is running`);
  console.log(`  On this computer:   http://localhost:${PORT}`);
  for (const list of Object.values(os.networkInterfaces()))
    for (const n of list || []) if (n.family === "IPv4" && !n.internal) console.log(`  On your network:    http://${n.address}:${PORT}`);
  console.log(`  Brain saved in:     ${DATA}`);
  console.log(`  Knowledge files:    ${KNOWLEDGE}`);
  console.log(`  Taught itself:      ${self.studied} things so far\n  Press Ctrl+C to stop.\n`);
});
