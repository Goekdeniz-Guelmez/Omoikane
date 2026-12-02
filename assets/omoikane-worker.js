// Web Worker for the playground: loads one Omoikane checkpoint from Hugging Face (pinned to its current commit and
// kept in the browser's Cache Storage), then tokenizes, prefills and samples with omoikane-engine.js. Nothing leaves
// the browser except the downloads of the public model files.
importScripts("omoikane-engine.js");
var E = self.OmoikaneEngine;
var HF = "https://huggingface.co/";
var CACHE = "omoikane-models-v1";
var BANNED = [0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];   // begin, pad, im_start, think, reserved
var STOP = [1, 4];                                                   // <|end|>, <|im_end|>
var PERSONA = "You are JOSIE (Just One Super Intelligent Entity), an AI assistant trained from scratch by Gökdeniz Gülmez.";

var model = null, tok = null, loaded = null, stopFlag = false, busy = false;
var session = null;   // { mode, st, ids (fed), logits (after the last fed token), pending (sampled, not fed) }

function post(m) { self.postMessage(m); }
function yieldNow() { return new Promise(function (r) { var ch = new MessageChannel(); ch.port1.onmessage = function () { r(); }; ch.port2.postMessage(0); }); }

async function cachedFetch(url) {
  try {
    var c = await caches.open(CACHE), hit = await c.match(url);
    if (hit) return { res: hit, cached: true, cache: c };
    return { res: await fetch(url, { mode: "cors" }), cached: false, cache: c };
  } catch (e) {
    return { res: await fetch(url, { mode: "cors" }), cached: false, cache: null };
  }
}

// stream the safetensors file into one buffer laid out so that the float32 tensor data is 4-byte aligned
async function loadWeights(url, size, onProgress) {
  var got = await cachedFetch(url), res = got.res;
  if (!res.ok) throw new Error("download failed: HTTP " + res.status);
  var total = +res.headers.get("content-length") || size || 0;
  if (!got.cached && got.cache && res.body && res.clone) {
    var copy = res.clone();
    got.cache.put(url, copy).catch(function () { /* storage full or unavailable: fine, just not cached */ });
  }
  var reader = res.body.getReader(), buf = null, shift = 0, pos = 0, head = new Uint8Array(0), parts = [];
  for (;;) {
    var r = await reader.read();
    if (r.done) break;
    var chunk = r.value;
    if (!buf && total) {
      if (head.length + chunk.length < 8) { var h2 = new Uint8Array(head.length + chunk.length); h2.set(head); h2.set(chunk, head.length); head = h2; continue; }
      var first = new Uint8Array(head.length + chunk.length); first.set(head); first.set(chunk, head.length);
      shift = E.alignShift(first.subarray(0, 8));
      buf = new Uint8Array(new ArrayBuffer(total + shift));
      buf.set(first, shift); pos = first.length;
    } else if (buf) {
      buf.set(chunk, shift + pos); pos += chunk.length;
    } else { parts.push(chunk); pos += chunk.length; }
    onProgress(pos, total);
  }
  if (!buf) {   // unknown length: assemble, then realign
    var all = new Uint8Array(pos), o = 0;
    parts.forEach(function (p) { all.set(p, o); o += p.length; });
    shift = E.alignShift(all.subarray(0, 8));
    buf = new Uint8Array(new ArrayBuffer(pos + shift)); buf.set(all, shift);
  }
  return E.parseSafetensors(buf.buffer, shift);
}

async function load(repo) {
  if (loaded === repo && model) { post({ type: "ready", repo: repo, info: loaded && info(), already: true }); return; }
  model = null; tok = null; loaded = null; session = null;
  post({ type: "status", text: "Looking up " + repo + " on Hugging Face…" });
  var meta = await (await fetch(HF + "api/models/" + repo + "?blobs=true", { mode: "cors" })).json();
  if (!meta || !meta.sha) throw new Error(repo + " is not available on Hugging Face yet");
  var sizes = {};
  (meta.siblings || []).forEach(function (s) { sizes[s.rfilename] = s.size; });
  var base = HF + repo + "/resolve/" + meta.sha + "/";
  var cfg = await (await cachedFetch(base + "config.json")).res.clone().json();
  var tj = await (await cachedFetch(base + "tokenizer.json")).res.clone().json();
  // keep the small files cached too
  try { var c = await caches.open(CACHE); ["config.json", "tokenizer.json"].forEach(function (f) { c.match(base + f).then(function (h) { if (!h) c.add(base + f); }); }); } catch (e) { /* no cache */ }
  var t0 = performance.now(), last = 0;
  var T = await loadWeights(base + "model.safetensors", sizes["model.safetensors"], function (got, total) {
    var now = performance.now();
    if (now - last > 120 || got === total) { last = now; post({ type: "progress", loaded: got, total: total }); }
  });
  post({ type: "status", text: "Building the model…" });
  tok = new E.Tokenizer(tj);
  model = new E.Model(cfg, T);
  loaded = repo;
  post({ type: "ready", repo: repo, sha: meta.sha, seconds: (performance.now() - t0) / 1000, info: info() });
}
function info() {
  return { rope: model.theta, layers: model.L, maxLen: model.maxLen, cacheFixed: model.cacheNumbers(model.newState()) };
}

async function prefill(st, ids, report) {
  var lg = null, t0 = performance.now();
  for (var i = 0; i < ids.length; i++) {
    if (st.pos >= model.maxLen) throw new Error("the context is full (" + model.maxLen + " tokens)");
    lg = model.step(ids[i], st, i === ids.length - 1);
    if (report && (i % 8 === 7)) { post({ type: "prefill", done: i + 1, total: ids.length }); await yieldNow(); if (stopFlag) return null; }
  }
  return { logits: lg ? new Float32Array(lg) : null, ms: performance.now() - t0 };
}

async function generate(m) {
  if (!model) throw new Error("no model loaded");
  stopFlag = false; busy = true;
  var p = m.params || {}, st, ids, fresh;
  if (m.mode === "complete") {
    if (m.continue && session && session.mode === "complete" && session.logits) { st = session.st; ids = []; fresh = false; }
    else {
      st = model.newState();
      ids = (m.bos ? [0] : []).concat(tok.encode(m.prompt || ""));
      if (!ids.length) ids = [0];
      session = { mode: "complete", st: st, ids: [], logits: null, pending: null };
      fresh = true;
    }
  } else {
    if (m.reset || !session || session.mode !== "chat") {
      st = model.newState();
      var sys = "<|im_start|>system\n" + PERSONA + (m.system ? "\n\n" + m.system : "") + "<|im_end|>\n";
      session = { mode: "chat", st: st, ids: [], logits: null, pending: null };
      ids = tok.encode(sys);
    } else { st = session.st; ids = []; }
    if (session.pending != null) { ids.push(session.pending); session.pending = null; }
    if (session.ids.length && session.ids[session.ids.length - 1] !== 4 && ids[0] !== 4) ids.unshift(4);   // close an unfinished reply
    if (session.ids.length) ids = ids.concat(tok.encode("\n"));
    ids = ids.concat(tok.encode("<|im_start|>user\n" + (m.text || "") + "<|im_end|>\n<|im_start|>assistant\n"));
  }
  if (session.pending != null && m.mode === "complete") { ids.unshift(session.pending); session.pending = null; }
  var pre = { logits: session.logits, ms: 0 };
  if (ids.length) {
    pre = await prefill(st, ids, ids.length > 24);
    if (!pre) { busy = false; post({ type: "done", id: m.id, reason: "stopped", stats: stats(st, 0, 0, 0) }); return; }
    ids.forEach(function (x) { session.ids.push(x); });
  }
  post({ type: "started", id: m.id, promptTokens: ids.length, prefillMs: pre.ms, context: st.pos });
  // the repetition penalty covers this reply's own tokens only: penalising the whole context (as transformers'
  // generate() does) also penalises the JOSIE persona in the system prompt, and the model then invents names
  var logits = pre.logits, seen = new Set(), random = E.rng((Math.random() * 4294967296) >>> 0);
  var dec = tok.streamDecoder(true), n = 0, t0 = performance.now(), reason = "length", max = Math.max(1, p.maxTokens || 128);
  while (n < max) {
    await yieldNow();
    if (stopFlag) { reason = "stopped"; break; }
    if (st.pos >= model.maxLen) { reason = "context"; break; }
    var top = E.topN(logits, 5).map(function (c) { return { id: c.id, p: c.p, text: tok.decode([c.id], false) }; });
    var next = E.sample(logits, { temperature: p.temperature, topK: p.topK, topP: p.topP, repetitionPenalty: p.repetitionPenalty,
                                  seen: seen, banned: BANNED, random: random });
    n++;
    if (STOP.indexOf(next) >= 0) {
      reason = "stop"; session.pending = next;
      post({ type: "token", id: m.id, token: next, text: "", top: top, stop: true, n: n, tps: n / ((performance.now() - t0) / 1000) });
      break;
    }
    var text = dec(next);
    seen.add(next);
    logits = model.step(next, st, true);
    session.ids.push(next);
    session.logits = logits = new Float32Array(logits);
    post({ type: "token", id: m.id, token: next, text: text, top: top, n: n, tps: n / ((performance.now() - t0) / 1000),
           context: st.pos, cache: model.cacheNumbers(st) });
  }
  session.logits = logits;
  busy = false;
  post({ type: "done", id: m.id, reason: reason, stats: stats(st, n, performance.now() - t0, pre.ms) });
}
function stats(st, n, ms, prefillMs) {
  return { tokens: n, tps: ms > 0 ? n / (ms / 1000) : 0, context: st.pos, cache: model ? model.cacheNumbers(st) : 0, prefillMs: prefillMs };
}

self.onmessage = function (ev) {
  var m = ev.data;
  if (m.type === "stop") { stopFlag = true; return; }
  if (m.type === "reset") { session = null; post({ type: "reset" }); return; }
  var job = m.type === "load" ? load(m.repo) : m.type === "generate" ? generate(m) : null;
  if (job) job.catch(function (e) { busy = false; post({ type: "error", id: m.id, message: String(e && e.message || e) }); });
};
