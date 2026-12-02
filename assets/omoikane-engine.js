// Omoikane-50M-A27M inference in plain JavaScript (CPU, float32), for the in-browser playground.
// A token-by-token port of modeling_omoikane_mlx.py (the decode path): Gated DeltaNet layers with their recurrent
// state and short-convolution buffer, MLA layers with a latent cache of 112 numbers per token (weight absorption:
// the cached latent is never expanded to per-head keys and values), sigmoid-routed MoE with group-limited top-4 and a
// shared expert, dense SwiGLU in layers 0 and 9, tied output head. The MTP layer is not needed to generate and is
// skipped. Also: the byte-level BPE tokenizer of tokenizer.json, and sampling. No dependencies; works in a Web
// Worker (importScripts) and in Node (require).
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.OmoikaneEngine = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ------------------------------------------------------------------ safetensors
  // buf: ArrayBuffer holding the file starting at byte `shift`, where shift makes the tensor data 4-byte aligned.
  function parseSafetensors(buf, shift) {
    shift = shift || 0;
    var dv = new DataView(buf, shift);
    var n = Number(dv.getBigUint64 ? dv.getBigUint64(0, true) : dv.getUint32(0, true));
    var headerBytes = new Uint8Array(buf, shift + 8, n);
    var header = JSON.parse(new TextDecoder().decode(headerBytes));
    var base = shift + 8 + n, out = {};
    if (base % 4 !== 0) throw new Error("tensor data is not 4-byte aligned (shift " + shift + ")");
    Object.keys(header).forEach(function (name) {
      if (name === "__metadata__") return;
      var t = header[name];
      if (t.dtype !== "F32") throw new Error("expected F32 tensors, got " + t.dtype + " for " + name);
      var off = t.data_offsets;
      out[name] = { shape: t.shape, data: new Float32Array(buf, base + off[0], (off[1] - off[0]) / 4) };
    });
    return out;
  }
  // the shift that aligns the data of a safetensors file whose first 8 bytes are `first8`
  function alignShift(first8) {
    var n = Number(new DataView(first8.buffer, first8.byteOffset, 8).getBigUint64(0, true));
    return (4 - ((8 + n) % 4)) % 4;
  }

  // ------------------------------------------------------------------ tokenizer (byte-level BPE)
  function bytesToUnicode() {
    var bs = [], i;
    for (i = 33; i <= 126; i++) bs.push(i);
    for (i = 161; i <= 172; i++) bs.push(i);
    for (i = 174; i <= 255; i++) bs.push(i);
    var cs = bs.slice(), n = 0;
    for (i = 0; i < 256; i++) if (bs.indexOf(i) < 0) { bs.push(i); cs.push(256 + n); n++; }
    var enc = new Array(256), dec = {};
    bs.forEach(function (b, j) { enc[b] = String.fromCharCode(cs[j]); dec[String.fromCharCode(cs[j])] = b; });
    return { enc: enc, dec: dec };
  }
  function escapeRe(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

  function Tokenizer(json) {
    var m = json.model;
    this.vocab = new Map();
    this.tokens = [];
    var self = this;
    Object.keys(m.vocab).forEach(function (t) { self.vocab.set(t, m.vocab[t]); self.tokens[m.vocab[t]] = t; });
    this.ranks = new Map();
    m.merges.forEach(function (p, i) { self.ranks.set(Array.isArray(p) ? p[0] + " " + p[1] : p, i); });
    this.added = (json.added_tokens || []).map(function (a) { return { id: a.id, content: a.content, special: a.special }; });
    this.added.forEach(function (a) { self.tokens[a.id] = a.content; });
    this.addedById = {};
    this.added.forEach(function (a) { self.addedById[a.id] = a; });
    var sorted = this.added.map(function (a) { return a.content; }).sort(function (a, b) { return b.length - a.length; });
    this.addedRe = sorted.length ? new RegExp("(" + sorted.map(escapeRe).join("|") + ")") : null;
    this.addedMap = {};
    this.added.forEach(function (a) { self.addedMap[a.content] = a.id; });
    // the pre-tokenizer of tokenizer.json, with the case-insensitive contraction group spelled out for older engines
    this.re = /'(?:[sStT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    var b2u = bytesToUnicode();
    this.byteEnc = b2u.enc;
    this.byteDec = b2u.dec;
    this.cache = new Map();
    this.utf8 = new TextEncoder();
  }
  Tokenizer.prototype.bpe = function (word) {
    var hit = this.cache.get(word);
    if (hit) return hit;
    var parts = Array.from(word);
    while (parts.length > 1) {
      var best = -1, bestRank = Infinity;
      for (var i = 0; i < parts.length - 1; i++) {
        var r = this.ranks.get(parts[i] + " " + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      var a = parts[best], b = parts[best + 1], merged = [];
      for (var j = 0; j < parts.length; j++) {
        if (j < parts.length - 1 && parts[j] === a && parts[j + 1] === b) { merged.push(a + b); j++; }
        else merged.push(parts[j]);
      }
      parts = merged;
    }
    var self = this, ids = parts.map(function (p) { var id = self.vocab.get(p); if (id === undefined) throw new Error("token not in vocab: " + p); return id; });
    if (this.cache.size > 50000) this.cache.clear();
    this.cache.set(word, ids);
    return ids;
  };
  Tokenizer.prototype.encodePlain = function (text) {
    var out = [], self = this;
    var pieces = text.match(this.re) || [];
    pieces.forEach(function (p) {
      var bytes = self.utf8.encode(p), s = "";
      for (var i = 0; i < bytes.length; i++) s += self.byteEnc[bytes[i]];
      var ids = self.bpe(s);
      for (var k = 0; k < ids.length; k++) out.push(ids[k]);
    });
    return out;
  };
  // added tokens (<|im_start|>, <think>, ...) in the text become their single ids, as in tokenizers
  Tokenizer.prototype.encode = function (text) {
    if (!this.addedRe) return this.encodePlain(text);
    var out = [], self = this;
    text.split(this.addedRe).forEach(function (seg, i) {
      if (!seg) return;
      if (i % 2 === 1) out.push(self.addedMap[seg]);
      else self.encodePlain(seg).forEach(function (id) { out.push(id); });
    });
    return out;
  };
  // bytes of one token (special added tokens give no bytes when skipSpecial)
  Tokenizer.prototype.tokenBytes = function (id, skipSpecial) {
    var a = this.addedById[id];
    if (a) return a.special && skipSpecial ? new Uint8Array(0) : this.utf8.encode(a.content);
    var t = this.tokens[id] || "", out = new Uint8Array(t.length);
    for (var i = 0; i < t.length; i++) out[i] = this.byteDec[t[i]];
    return out;
  };
  Tokenizer.prototype.decode = function (ids, skipSpecial) {
    var chunks = ids.map(function (id) { return this.tokenBytes(id, skipSpecial !== false); }, this), n = 0;
    chunks.forEach(function (c) { n += c.length; });
    var all = new Uint8Array(n), o = 0;
    chunks.forEach(function (c) { all.set(c, o); o += c.length; });
    return new TextDecoder().decode(all);
  };
  // streaming decoder: feed ids one by one, get text that is complete so far (multi-byte characters may span tokens)
  Tokenizer.prototype.streamDecoder = function (skipSpecial) {
    var td = new TextDecoder("utf-8"), self = this;
    return function (id) { return td.decode(self.tokenBytes(id, skipSpecial !== false), { stream: true }); };
  };

  // ------------------------------------------------------------------ math kernels
  function matvec(W, off, rows, cols, x, out) {   // out[r] = W[off + r*cols : ...] . x  (torch Linear layout [out, in])
    for (var r = 0; r < rows; r++) {
      var b = off + r * cols, s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
      for (; i + 3 < cols; i += 4) {
        s0 += W[b + i] * x[i]; s1 += W[b + i + 1] * x[i + 1];
        s2 += W[b + i + 2] * x[i + 2]; s3 += W[b + i + 3] * x[i + 3];
      }
      for (; i < cols; i++) s0 += W[b + i] * x[i];
      out[r] = s0 + s1 + s2 + s3;
    }
    return out;
  }
  function rmsnorm(x, w, eps, out, off, n) {    // over x[off .. off+n)
    off = off || 0; n = n || x.length;
    var s = 0;
    for (var i = 0; i < n; i++) s += x[off + i] * x[off + i];
    var r = 1 / Math.sqrt(s / n + eps);
    for (i = 0; i < n; i++) out[off + i] = x[off + i] * r * w[i];
    return out;
  }
  function silu(x) { return x / (1 + Math.exp(-x)); }
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  function softplus(x) { return x > 20 ? x : Math.log1p(Math.exp(x)); }

  // ------------------------------------------------------------------ model
  function Model(config, T) {
    var g = config.gdn_config, m = config.mla_config, e = config.moe_config;
    this.cfg = config;
    this.d = config.hidden_size;
    this.L = config.num_hidden_layers;
    this.V = config.vocab_size;
    this.eps = config.rms_norm_eps || 1e-6;
    this.maxLen = config.max_position_embeddings || 4096;
    this.gH = g.num_heads; this.gK = g.head_dim_k; this.gV = g.head_dim_v; this.kc = g.short_conv_kernel || 4;
    this.mH = m.num_heads; this.dn = m.qk_nope_head_dim; this.dr = m.qk_rope_head_dim; this.dv = m.v_head_dim;
    this.rank = m.kv_lora_rank; this.qr = m.q_lora_rank; this.theta = m.rope_theta;
    this.E = e.n_routed_experts; this.topk = e.num_experts_per_tok; this.I = e.moe_intermediate_size;
    this.nGroup = (e.group_limited_routing || {}).n_group || 1; this.topkGroup = (e.group_limited_routing || {}).topk_group || 1;
    this.normTopk = e.norm_topk_prob !== false; this.rscale = e.routed_scaling_factor || 1;
    this.dI = config.intermediate_size;
    var P = function (name) { var t = T["model." + name]; if (!t) throw new Error("missing tensor model." + name); return t.data; };
    this.emb = P("embed_tokens.weight");
    this.norm = P("norm.weight");
    var self = this;
    this.layers = [];
    for (var l = 0; l < this.L; l++) {
      var pre = "layers." + l + ".", isMla = config.mla_layer_indices.indexOf(l) >= 0, dense = config.dense_layer_indices.indexOf(l) >= 0;
      var L = { mla: isMla, dense: dense, ln1: P(pre + "input_layernorm.weight"), ln2: P(pre + "post_attention_layernorm.weight") };
      var a = pre + "self_attn.";
      if (isMla) {
        L.qa = P(a + "q_a_proj.weight"); L.qaN = P(a + "q_a_layernorm.weight"); L.qb = P(a + "q_b_proj.weight");
        L.kva = P(a + "kv_a_proj_with_mqa.weight"); L.kvaN = P(a + "kv_a_layernorm.weight"); L.kvb = P(a + "kv_b_proj.weight");
        L.og = P(a + "o_gate_proj.weight"); L.o = P(a + "o_proj.weight");
      } else {
        L.q = P(a + "q_proj.weight"); L.k = P(a + "k_proj.weight"); L.v = P(a + "v_proj.weight"); L.g = P(a + "g_proj.weight");
        L.a = P(a + "a_proj.weight"); L.b = P(a + "b_proj.weight"); L.o = P(a + "o_proj.weight");
        L.Alog = P(a + "A_log"); L.dtb = P(a + "dt_bias"); L.oN = P(a + "o_norm.weight");
        var cq = P(a + "q_conv1d.weight"), ck = P(a + "k_conv1d.weight"), cv = P(a + "v_conv1d.weight");
        var conv = new Float32Array(cq.length + ck.length + cv.length);
        conv.set(cq, 0); conv.set(ck, cq.length); conv.set(cv, cq.length + ck.length);
        L.conv = conv;   // [1152, kernel] after squeezing the middle 1
        L.negA = new Float32Array(this.gH);
        for (var hh = 0; hh < this.gH; hh++) L.negA[hh] = -Math.exp(L.Alog[hh]);
      }
      var f = pre + "mlp.";
      if (dense) { L.gp = P(f + "gate_proj.weight"); L.up = P(f + "up_proj.weight"); L.dp = P(f + "down_proj.weight"); }
      else {
        L.rw = P(f + "gate.weight"); L.rb = P(f + "gate.e_score_correction_bias");
        L.egu = P(f + "experts.gate_up_proj"); L.edp = P(f + "experts.down_proj");
        L.sgp = P(f + "shared_experts.gate_proj.weight"); L.sup = P(f + "shared_experts.up_proj.weight"); L.sdp = P(f + "shared_experts.down_proj.weight");
      }
      this.layers.push(L);
    }
    this.invFreq = new Float32Array(this.dr / 2);
    for (var i = 0; i < this.dr / 2; i++) this.invFreq[i] = Math.pow(this.theta, -(2 * i) / this.dr);
    // scratch buffers
    var d = this.d, D3 = 3 * this.gH * this.gK;
    this.s = {
      x: new Float32Array(d), h: new Float32Array(d), y: new Float32Array(d), t: new Float32Array(d),
      q: new Float32Array(this.gH * this.gK), k: new Float32Array(this.gH * this.gK), v: new Float32Array(this.gH * this.gV),
      g: new Float32Array(this.gH * this.gV), a: new Float32Array(this.gH), b: new Float32Array(this.gH),
      qkv: new Float32Array(D3), o: new Float32Array(Math.max(this.gH * this.gV, this.mH * this.dv)),
      qlat: new Float32Array(this.qr), qn: new Float32Array(this.qr), mq: new Float32Array(this.mH * (this.dn + this.dr)),
      ckv: new Float32Array(this.rank + this.dr), cn: new Float32Array(this.rank), gate: new Float32Array(this.mH * this.dv),
      qabs: new Float32Array(this.rank), ctx: new Float32Array(this.rank), qrope: new Float32Array(this.dr),
      scores: new Float32Array(this.maxLen), rs: new Float32Array(this.E), corr: new Float32Array(this.E),
      hI: new Float32Array(Math.max(2 * this.I, this.dI)), uI: new Float32Array(Math.max(this.I, this.dI)),
      act: new Float32Array(Math.max(this.I, this.dI)), ey: new Float32Array(d), logits: new Float32Array(this.V)
    };
  }

  Model.prototype.newState = function () {
    var st = { pos: 0, layers: [] }, D3 = 3 * this.gH * this.gK;
    for (var l = 0; l < this.L; l++) {
      if (this.layers[l].mla) st.layers.push({ c: new Float32Array(this.maxLen * this.rank), kpe: new Float32Array(this.maxLen * this.dr), n: 0 });
      else st.layers.push({ conv: new Float32Array((this.kc - 1) * D3), S: new Float32Array(this.gH * this.gK * this.gV) });
    }
    return st;
  };
  // numbers held by the decoding cache of a state (fixed GDN states and buffers + 112 per token per MLA layer)
  Model.prototype.cacheNumbers = function (st) {
    var n = 0, self = this;
    st.layers.forEach(function (ls, l) { n += self.layers[l].mla ? ls.n * (self.rank + self.dr) : ls.conv.length + ls.S.length; });
    return n;
  };

  Model.prototype.rope = function (x, off, pos) {   // rotate-half RoPE on x[off .. off+dr)
    var h = this.dr / 2;
    for (var i = 0; i < h; i++) {
      var f = pos * this.invFreq[i], c = Math.cos(f), s = Math.sin(f), x1 = x[off + i], x2 = x[off + h + i];
      x[off + i] = x1 * c - x2 * s;
      x[off + h + i] = x2 * c + x1 * s;
    }
  };

  Model.prototype.gdn = function (L, ls, h, out) {
    var s = this.s, H = this.gH, K = this.gK, Vd = this.gV, d = this.d, D3 = 3 * H * K, kc = this.kc;
    matvec(L.q, 0, H * K, d, h, s.q); matvec(L.k, 0, H * K, d, h, s.k); matvec(L.v, 0, H * Vd, d, h, s.v);
    matvec(L.g, 0, H * Vd, d, h, s.g); matvec(L.a, 0, H, d, h, s.a); matvec(L.b, 0, H, d, h, s.b);
    var qkv = s.qkv;
    qkv.set(s.q, 0); qkv.set(s.k, H * K); qkv.set(s.v, 2 * H * K);
    // causal depthwise conv: weights [D3, kc]; buffer holds the previous kc-1 inputs, oldest first
    var buf = ls.conv, w = L.conv, c, j, y = new Float32Array(D3);
    for (c = 0; c < D3; c++) {
      var acc = w[c * kc + kc - 1] * qkv[c];
      for (j = 0; j < kc - 1; j++) acc += w[c * kc + j] * buf[j * D3 + c];
      y[c] = silu(acc);
    }
    for (j = 0; j < kc - 2; j++) buf.copyWithin(j * D3, (j + 1) * D3, (j + 2) * D3);
    buf.set(qkv, (kc - 2) * D3);
    var o = s.o, S = ls.S;
    for (var hd = 0; hd < H; hd++) {
      var qo = hd * K, ko = H * K + hd * K, vo = 2 * H * K + hd * Vd, i, nq = 0, nk = 0;
      for (i = 0; i < K; i++) { nq += y[qo + i] * y[qo + i]; nk += y[ko + i] * y[ko + i]; }
      nq = 1 / Math.sqrt(nq + 1e-12); nk = 1 / Math.sqrt(nk + 1e-12);
      var alpha = Math.exp(L.negA[hd] * softplus(s.a[hd] + L.dtb[hd])), beta = sigmoid(s.b[hd]);
      var So = hd * K * Vd, kk, vv;
      for (i = 0; i < K * Vd; i++) S[So + i] *= alpha;
      // delta = (v - S^T k) * beta ; S += k delta^T ; o = S^T q
      var delta = new Float32Array(Vd);
      for (vv = 0; vv < Vd; vv++) delta[vv] = y[vo + vv];
      for (kk = 0; kk < K; kk++) {
        var kv = y[ko + kk] * nk, row = So + kk * Vd;
        for (vv = 0; vv < Vd; vv++) delta[vv] -= S[row + vv] * kv;
      }
      for (vv = 0; vv < Vd; vv++) delta[vv] *= beta;
      for (vv = 0; vv < Vd; vv++) o[hd * Vd + vv] = 0;
      for (kk = 0; kk < K; kk++) {
        var kv2 = y[ko + kk] * nk, qv = y[qo + kk] * nq, row2 = So + kk * Vd;
        for (vv = 0; vv < Vd; vv++) {
          var nv = S[row2 + vv] + kv2 * delta[vv];
          S[row2 + vv] = nv;
          o[hd * Vd + vv] += nv * qv;
        }
      }
      rmsnorm(o, L.oN, this.eps, o, hd * Vd, Vd);
    }
    for (i = 0; i < H * Vd; i++) o[i] *= silu(s.g[i]);
    return matvec(L.o, 0, d, H * Vd, o, out);
  };

  Model.prototype.mla = function (L, ls, h, pos, out) {
    var s = this.s, d = this.d, H = this.mH, dn = this.dn, dr = this.dr, dv = this.dv, R = this.rank, qh = dn + dr;
    matvec(L.qa, 0, this.qr, d, h, s.qlat);
    matvec(L.kva, 0, R + dr, d, h, s.ckv);
    matvec(L.og, 0, H * dv, d, h, s.gate);
    rmsnorm(s.qlat, L.qaN, this.eps, s.qn);
    matvec(L.qb, 0, H * qh, this.qr, s.qn, s.mq);
    rmsnorm(s.ckv, L.kvaN, this.eps, s.cn, 0, R);
    this.rope(s.ckv, R, pos);
    var n = ls.n;
    if (n >= this.maxLen) throw new Error("context is full (" + this.maxLen + " tokens)");
    ls.c.set(s.cn.subarray(0, R), n * R);
    ls.kpe.set(s.ckv.subarray(R, R + dr), n * dr);
    ls.n = ++n;
    var scale = 1 / Math.sqrt(dn + dr), o = s.o, sc = s.scores, i, j, r;
    for (var hd = 0; hd < H; hd++) {
      var qo = hd * qh, wk = hd * (dn + dv) * R, wv = wk + dn * R;
      // absorbed query: W_UK^T q_nope (rank R), and the rotated rope part
      for (r = 0; r < R; r++) s.qabs[r] = 0;
      for (i = 0; i < dn; i++) {
        var qi = s.mq[qo + i], row = wk + i * R;
        for (r = 0; r < R; r++) s.qabs[r] += L.kvb[row + r] * qi;
      }
      for (i = 0; i < dr; i++) s.qrope[i] = s.mq[qo + dn + i];
      this.rope(s.qrope, 0, pos);
      var mx = -Infinity;
      for (j = 0; j < n; j++) {
        var cj = j * R, pj = j * dr, dot = 0;
        for (r = 0; r < R; r++) dot += s.qabs[r] * ls.c[cj + r];
        for (i = 0; i < dr; i++) dot += s.qrope[i] * ls.kpe[pj + i];
        dot *= scale;
        sc[j] = dot;
        if (dot > mx) mx = dot;
      }
      var sum = 0;
      for (j = 0; j < n; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
      for (r = 0; r < R; r++) s.ctx[r] = 0;
      for (j = 0; j < n; j++) {
        var p = sc[j] / sum, cj2 = j * R;
        for (r = 0; r < R; r++) s.ctx[r] += p * ls.c[cj2 + r];
      }
      matvec(L.kvb, wv, dv, R, s.ctx, o.subarray(hd * dv, hd * dv + dv));
    }
    for (i = 0; i < H * dv; i++) o[i] *= sigmoid(s.gate[i]);
    return matvec(L.o, 0, d, H * dv, o, out);
  };

  Model.prototype.mlp = function (gp, up, dp, I, h, out, acc, weight) {
    var s = this.s, d = this.d;
    matvec(gp, 0, I, d, h, s.hI); matvec(up, 0, I, d, h, s.uI);
    for (var i = 0; i < I; i++) s.act[i] = silu(s.hI[i]) * s.uI[i];
    matvec(dp, 0, d, I, s.act, s.ey);
    for (i = 0; i < d; i++) out[i] = acc ? out[i] + weight * s.ey[i] : s.ey[i];
    return out;
  };

  Model.prototype.moe = function (L, h, out, trace) {
    var s = this.s, d = this.d, E = this.E, I = this.I, e, i;
    matvec(L.rw, 0, E, d, h, s.rs);
    for (e = 0; e < E; e++) { s.rs[e] = sigmoid(s.rs[e]); s.corr[e] = s.rs[e] + L.rb[e]; }
    var allowed = new Array(E).fill(true);
    if (this.nGroup > 1) {
      var per = E / this.nGroup, gs = [];
      for (var g = 0; g < this.nGroup; g++) {
        var v = Array.prototype.slice.call(s.corr, g * per, g * per + per).sort(function (a, b) { return b - a; });
        gs.push(v[0] + v[1]);
      }
      var thr = gs.slice().sort(function (a, b) { return a - b; })[this.nGroup - this.topkGroup];
      for (e = 0; e < E; e++) allowed[e] = gs[Math.floor(e / per)] >= thr;
    }
    var idx = [];
    for (e = 0; e < E; e++) if (allowed[e]) idx.push(e);
    idx.sort(function (a, b) { return s.corr[b] - s.corr[a]; });
    var sel = idx.slice(0, this.topk), sum = 0;
    sel.forEach(function (k) { sum += s.rs[k]; });
    for (i = 0; i < d; i++) out[i] = 0;
    for (var j = 0; j < sel.length; j++) {
      var k = sel[j], w = (this.normTopk ? s.rs[k] / (sum + 1e-20) : s.rs[k]) * this.rscale;
      var gu = k * 2 * I * d;   // gate_up_proj [E, 2I, D]: rows 0..I-1 gate, I..2I-1 up
      matvec(L.egu, gu, I, d, h, s.hI);
      matvec(L.egu, gu + I * d, I, d, h, s.uI);
      for (i = 0; i < I; i++) s.act[i] = silu(s.hI[i]) * s.uI[i];
      matvec(L.edp, k * d * I, d, I, s.act, s.ey);
      for (i = 0; i < d; i++) out[i] += w * s.ey[i];
    }
    if (trace) trace.push(sel);
    return this.mlp(L.sgp, L.sup, L.sdp, I, h, out, true, 1);
  };

  // one token through the model; returns the logits (Float32Array, reused) or null when wantLogits is false
  Model.prototype.step = function (token, st, wantLogits, trace) {
    var s = this.s, d = this.d, x = s.x, i;
    x.set(this.emb.subarray(token * d, token * d + d));
    for (var l = 0; l < this.L; l++) {
      var L = this.layers[l];
      rmsnorm(x, L.ln1, this.eps, s.h);
      if (L.mla) this.mla(L, st.layers[l], s.h, st.pos, s.y); else this.gdn(L, st.layers[l], s.h, s.y);
      for (i = 0; i < d; i++) x[i] += s.y[i];
      rmsnorm(x, L.ln2, this.eps, s.h);
      if (L.dense) this.mlp(L.gp, L.up, L.dp, this.dI, s.h, s.y, false, 1);
      else this.moe(L, s.h, s.y, trace);
      for (i = 0; i < d; i++) x[i] += s.y[i];
    }
    st.pos++;
    if (!wantLogits) return null;
    rmsnorm(x, this.norm, this.eps, s.t);
    return matvec(this.emb, 0, this.V, d, s.t, s.logits);
  };

  // ------------------------------------------------------------------ sampling
  function rng(seed) {
    var a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  // top-n of the plain distribution (temperature 1, no penalty): what the model itself predicts
  function topN(logits, n) {
    var best = [];
    for (var i = 0; i < logits.length; i++) {
      if (best.length < n || logits[i] > best[best.length - 1][1]) {
        best.push([i, logits[i]]);
        best.sort(function (a, b) { return b[1] - a[1]; });
        if (best.length > n) best.pop();
      }
    }
    var mx = best[0][1], z = 0;
    for (i = 0; i < logits.length; i++) z += Math.exp(logits[i] - mx);
    return best.map(function (b) { return { id: b[0], p: Math.exp(b[1] - mx) / z }; });
  }
  // opts: temperature (0 = greedy), topK, topP, minP, repetitionPenalty, seen (Set of ids the penalty applies to), random()
  function sample(logits, opts) {
    var V = logits.length, l = new Float32Array(logits), i;
    var rp = opts.repetitionPenalty || 1;
    if (rp !== 1 && opts.seen) opts.seen.forEach(function (id) { l[id] = l[id] < 0 ? l[id] * rp : l[id] / rp; });
    if (opts.banned) opts.banned.forEach(function (id) { l[id] = -Infinity; });
    if (!opts.temperature) { var bi = 0; for (i = 1; i < V; i++) if (l[i] > l[bi]) bi = i; return bi; }
    var cand = [];
    for (i = 0; i < V; i++) cand.push(i);
    cand.sort(function (a, b) { return l[b] - l[a]; });
    var K = opts.topK > 0 ? Math.min(opts.topK, V) : V;
    cand = cand.slice(0, K);
    var mx = l[cand[0]], p = cand.map(function (id) { return Math.exp((l[id] - mx) / opts.temperature); });
    var z = p.reduce(function (a, b) { return a + b; }, 0);
    p = p.map(function (x) { return x / z; });
    if (opts.topP > 0 && opts.topP < 1) {
      var c = 0, keep = 0;
      while (keep < p.length) { c += p[keep]; keep++; if (c >= opts.topP) break; }
      cand = cand.slice(0, keep); p = p.slice(0, keep);
      z = p.reduce(function (a, b) { return a + b; }, 0);
      p = p.map(function (x) { return x / z; });
    }
    if (opts.minP > 0) {   // min-p: drop candidates less likely than minP times the most likely one
      var floor = opts.minP * p[0], m = 1;
      while (m < p.length && p[m] >= floor) m++;
      cand = cand.slice(0, m); p = p.slice(0, m);
      z = p.reduce(function (a, b) { return a + b; }, 0);
      p = p.map(function (x) { return x / z; });
    }
    var u = (opts.random || Math.random)(), acc = 0;
    for (i = 0; i < p.length; i++) { acc += p[i]; if (u < acc) return cand[i]; }
    return cand[cand.length - 1];
  }

  return { parseSafetensors: parseSafetensors, alignShift: alignShift, Tokenizer: Tokenizer, Model: Model,
           sample: sample, topN: topN, rng: rng };
});
