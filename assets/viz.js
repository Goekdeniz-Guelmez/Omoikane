// Omoikane-50M-A27M project page: four animated explainers.
//   1. the forward pass of one token through the stack
//   2. what the decoding cache holds as the context grows
//   3. one Gated DeltaNet head forgetting and overwriting (toy size)
//   4. routing a token to 4 of 16 experts, and the bias that balances them (simulated scores)
// Shapes, parameter counts and cache sizes are the model's (paper: configuration table, layer-by-layer figure).
// The words, the chosen experts and the toy state are illustrative. No dependencies.
(function () {
  "use strict";
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function h(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function fmt(n) { return Math.round(n).toLocaleString("en-US"); }
  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(a, r) {
    for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(r() * (i + 1)), x = a[i]; a[i] = a[j]; a[j] = x; }
    return a;
  }
  function restartClass(el, cls) { el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); }

  // ------------------------------------------------------------------ step player
  // Shows step i, waits dur(i), moves on. Runs only while the user wants it to and the panel is on screen.
  function Player(n, render, dur) {
    var i = 0, last = 0, timer = null, wanted = !reduce, visible = false, running = false, subs = [];
    function schedule() { clearTimeout(timer); if (running) timer = setTimeout(function () { go(i + 1); }, dur(i)); }
    function emit() { subs.forEach(function (f) { f(); }); }
    function go(k) { last = i; i = ((k % n) + n) % n; render(i, last); schedule(); emit(); }
    function sync() { var r = wanted && visible; if (r !== running) { running = r; schedule(); emit(); } }
    var api = {
      go: go,
      next: function () { go(i + 1); },
      prev: function () { go(i - 1); },
      restart: function () { go(0); },
      play: function () { wanted = true; sync(); emit(); },
      pause: function () { wanted = false; sync(); emit(); },
      toggle: function () { if (wanted) api.pause(); else api.play(); },
      visible: function (v) { visible = v; sync(); },
      get i() { return i; },
      get wanted() { return wanted; },
      on: function (f) { subs.push(f); },
      init: function () { render(0, 0); emit(); }
    };
    return api;
  }

  function controls(head, p, extra) {
    var box = h("div", "vzControls");
    (extra || []).forEach(function (b) { box.appendChild(b); });
    var prev = h("button", null, "←"), play = h("button", "vzPlay", "Pause"), next = h("button", null, "→"), again = h("button", null, "↺");
    [prev, play, next, again].forEach(function (b) { b.type = "button"; box.appendChild(b); });
    prev.setAttribute("aria-label", "Previous step");
    next.setAttribute("aria-label", "Next step");
    again.setAttribute("aria-label", "Start again");
    prev.addEventListener("click", function () { p.pause(); p.prev(); });
    next.addEventListener("click", function () { p.pause(); p.next(); });
    again.addEventListener("click", function () { p.restart(); });
    play.addEventListener("click", function () { p.toggle(); });
    p.on(function () { play.textContent = p.wanted ? "Pause" : "Play"; });
    head.appendChild(box);
    return box;
  }

  function whenVisible(el, p) {
    if (!("IntersectionObserver" in window)) { p.visible(true); return; }
    new IntersectionObserver(function (es) {
      es.forEach(function (e) { p.visible(e.isIntersecting); });
    }, { threshold: 0.2 }).observe(el);
  }

  function ticks(container, labels, p) {
    var bar = h("div", "vzTicks");
    var buttons = labels.map(function (label, j) {
      var b = h("button");
      b.type = "button";
      b.setAttribute("aria-label", "Step " + (j + 1) + ": " + label);
      b.title = label;
      b.addEventListener("click", function () { p.pause(); p.go(j); });
      bar.appendChild(b);
      return b;
    });
    container.appendChild(bar);
    return function (i) {
      buttons.forEach(function (b, j) { b.classList.toggle("on", j === i); b.classList.toggle("done", j < i); });
    };
  }

  // ------------------------------------------------------------------ 1. forward pass
  var WORDS = ["the", "model", "thinks", "many", "thoughts", "together"];
  var STACK = {
    tok: { kick: "Input", title: "A token id", body: "The tokenizer cuts text into pieces from a 16,384-entry byte-level vocabulary, and each piece is an integer. The model reads up to 4,096 of them at once (1,024 in pre-training).", read: [["Shape", "[1, L] token ids"], ["Parameters", "—"], ["Cache", "—"]] },
    emb: { kick: "Embedding", title: "One row of the table", body: "The id picks one 384-number row of the embedding table. That vector is the residual stream: from here on every block reads a normalised copy of it and adds its output back.", read: [["Shape", "[1, L] → [1, L, 384]"], ["Parameters", "6.29M, the same matrix as the output head"], ["Cache", "—"]] },
    gdn: { title: "Gated DeltaNet", body: "One fused projection gives q, k and v, an output gate, and a decay α and write strength β for each of the 6 heads; a width-4 causal convolution mixes in the last few tokens. Each head decays its 64 × 64 state, recalls what it holds under k, writes v in its place and reads the result with q. There are no positions: order comes from the recurrence alone.", read: [["Shape", "[1, L, 384] → [1, L, 384]"], ["Parameters", "746.6k"], ["Cache", "6 × 64 × 64 state + 3 × 1,152 conv inputs, fixed whatever the length"]] },
    mla: { title: "Latent attention", body: "The token is squeezed into a 96-number key–value latent and a 16-number rotary key, and only these 112 numbers are cached. Six heads expand them into keys and values and attend with exact softmax over every earlier token, with rotary positions on 16 of their 64 query and key dimensions and a sigmoid output gate.", read: [["Shape", "[1, L, 384] → [1, L, 384]"], ["Parameters", "550.2k"], ["Cache", "+112 numbers per token (c_KV 96 + k_R 16)"]] },
    dense: { title: "Dense SwiGLU", body: "A gated feed-forward block, 384 → 1,152 → 384, applied to each token on its own. The first and the last layer are dense; the eight between them use experts.", read: [["Shape", "[1, L, 384] → [1, L, 384]"], ["Parameters", "1.33M"], ["Cache", "none"]] },
    moe: { title: "Mixture of experts", body: "A sigmoid router scores all 16 experts. Only the 2 best of 4 groups are eligible; the token goes to the 4 best experts in them, mixed by their normalised scores, plus the shared expert that every token uses. The other 12 do no work for this token.", read: [["Shape", "[1, L, 384] → [1, L, 384]"], ["Parameters", "3.77M, of which 1.11M active per token"], ["Cache", "none"]] },
    norm: { kick: "After layer 9", title: "Final RMSNorm", body: "After ten layers the residual stream is normalised once more, ready to be read out.", read: [["Shape", "[1, L, 384]"], ["Parameters", "384"], ["Cache", "—"]] },
    head: { kick: "Output", title: "Tied head", body: "The embedding matrix, transposed, turns the 384 numbers into 16,384 logits, one per vocabulary entry. In training they are scored against the actual next token with a fused, chunked cross-entropy that never holds all the logits at once; when generating, the next token is drawn from their softmax.", read: [["Shape", "[1, L, 384] → [1, L, 16,384]"], ["Parameters", "shared with the embedding"], ["Cache", "—"]] },
    mtp: { kick: "Training only", title: "Multi-token prediction", body: "One extra layer joins the trunk's last hidden state (before the final norm) with the embedding of the next token and predicts the token after it, t + 2, through the same norm and head, at a loss weight of 0.1. It can be dropped for inference or used as a drafter: its guess matches the trunk's own 65.7% of the time.", read: [["Shape", "[1, L, 2 × 384] → [1, L, 384]"], ["Parameters", "2.17M"], ["Cache", "—"]] },
    pos: { kick: "Positions", title: "Only three blocks see order", body: "Rotary position embeddings enter only the two MLA layers (3 and 7) and the MTP block, on 16 of their query and key dimensions. The eight Gated DeltaNet layers have no positional encoding and keep a state of the same size at every position. Extending the context from 1,024 to 4,096 tokens therefore meant raising the rotary base of these blocks and a short phase of training at the new length.", read: [["Rotary dims", "16 of 64 query/key dims"], ["RoPE θ", "10⁵ → 2 × 10⁶ for Base-4K"], ["GDN layers", "8 of 10, no positions"]] }
  };
  var COLOR = { gdn: "var(--gdn)", mla: "var(--mla)", moe: "var(--moe)", dense: "var(--dense)", mtp: "var(--mtp)" };

  function buildStack(mount, panel) {
    mount.innerHTML = "";
    var wrap = h("div", "vzStack"), diag = h("div", "vzDiagram"), info = h("div", "vzInfo");
    wrap.appendChild(diag);
    wrap.appendChild(info);
    mount.appendChild(wrap);

    var rail = h("div", "vzRail", "<span>residual stream · [1, L, 384]</span>");
    var pulse = h("div", "vzPulse");
    diag.appendChild(rail);
    diag.appendChild(pulse);

    var nodes = {};
    nodes.tok = h("div", "vzNode io", '<b class="vzTok">“the”</b><small>token id · one of 16,384</small>');
    nodes.emb = h("div", "vzNode emb", "<b>Embedding</b><small>16,384 × 384 · 6.29M · tied to the head</small>");
    diag.appendChild(nodes.tok);
    diag.appendChild(nodes.emb);
    var layers = h("div", "vzLayers");
    diag.appendChild(layers);
    var steps = [{ k: "tok" }, { k: "emb" }];
    for (var l = 0; l < 10; l++) {
      var isMla = l === 3 || l === 7, isDense = l === 0 || l === 9;
      var row = h("div", "vzLayer");
      row.appendChild(h("span", "vzIdx", "L" + l));
      var m = h("div", "vzBlock " + (isMla ? "mla" : "gdn"),
        isMla ? "<b>MLA</b><small>550.2k</small>" : "<b>Gated DeltaNet</b><small>746.6k</small>");
      var f;
      if (isDense) {
        f = h("div", "vzBlock dense", "<b>Dense SwiGLU</b><small>1.33M</small>");
      } else {
        f = h("div", "vzBlock moe", "<b>MoE</b><small>3.77M · 1.11M active</small>");
        var ex = h("div", "vzExperts");
        for (var g = 0; g < 4; g++) {
          var gr = h("span", "vzGroup");
          for (var e = 0; e < 4; e++) gr.appendChild(h("i"));
          ex.appendChild(gr);
        }
        ex.appendChild(h("i", "vzShared"));
        f.appendChild(ex);
      }
      var tag = h("span", "vzCacheTag " + (isMla ? "mla" : "gdn"), isMla ? "+112 / token" : "fixed state");
      tag.setAttribute("data-pop", isMla ? "+112" : "↻ state");
      row.appendChild(m);
      row.appendChild(f);
      row.appendChild(tag);
      layers.appendChild(row);
      nodes["m" + l] = m;
      (function (mixKind, ffnKind, mEl, fEl) {
        [[mEl, mixKind], [fEl, ffnKind]].forEach(function (pair) {
          if (!pair[1]) return;
          pair[0].classList.add("vzLink");
          pair[0].title = "Open this block in “Inside each block”";
          pair[0].addEventListener("click", function () { document.dispatchEvent(new CustomEvent("omo:block", { detail: pair[1] })); });
        });
      })(isMla ? "mla" : "gdn", isDense ? null : "moe", m, f);
      nodes["f" + l] = f;
      nodes["c" + l] = tag;
      steps.push({ k: "m" + l, l: l, t: isMla ? "mla" : "gdn" });
      steps.push({ k: "f" + l, l: l, t: isDense ? "dense" : "moe" });
    }
    var bottom = h("div", "vzBottom");
    nodes.norm = h("div", "vzNode norm", "<b>Final RMSNorm</b><small>384</small>");
    nodes.mtp = h("div", "vzNode mtp", '<b>MTP layer</b><small class="vzMtpWord">predicts token t+2</small>');
    bottom.appendChild(nodes.norm);
    bottom.appendChild(nodes.mtp);
    diag.appendChild(bottom);
    nodes.head = h("div", "vzNode head", '<b>Tied head</b><small class="vzHeadWord">384 → 16,384 logits</small><span class="vzLogits"></span>');
    diag.appendChild(nodes.head);
    var logits = nodes.head.querySelector(".vzLogits");
    for (var b = 0; b < 48; b++) logits.appendChild(h("i"));
    steps.push({ k: "norm" }, { k: "head" }, { k: "mtp", t: "mtp" });

    var kick = h("span", "vzKick"), title = h("h4"), body = h("p"), read = h("dl", "vzRead");
    info.appendChild(kick);
    info.appendChild(title);
    info.appendChild(body);
    info.appendChild(read);
    var legend = h("div", "vzLegend");
    [["gdn", "Gated DeltaNet"], ["mla", "Latent attention"], ["dense", "Dense FFN"], ["moe", "Experts"], ["mtp", "MTP"]].forEach(function (x) {
      legend.appendChild(h("span", null, '<i style="--c:' + COLOR[x[0]] + '"></i>' + x[1]));
    });
    info.appendChild(legend);

    function showInfo(t, kickText, color) {
      kick.textContent = kickText || t.kick || "";
      kick.style.setProperty("--ic", color || "var(--mla)");
      title.textContent = t.title;
      body.textContent = t.body;
      read.innerHTML = "";
      t.read.forEach(function (r) { read.appendChild(h("div", null, "<dt>" + r[0] + "</dt><dd>" + r[1] + "</dd>")); });
    }

    var word = 0, gen = 0, cur = 0;
    function picks(l) {
      var r = rng(1000 + word * 37 + l * 11);
      var groups = shuffle([0, 1, 2, 3], r).slice(0, 2);
      var cand = [];
      groups.forEach(function (gg) { for (var k = 0; k < 4; k++) cand.push(gg * 4 + k); });
      return { groups: groups, experts: shuffle(cand, r).slice(0, 4) };
    }
    function setPicks(l, stage) {
      var blk = nodes["f" + l];
      if (!blk.classList.contains("moe")) return;
      var p = picks(l);
      blk.querySelectorAll(".vzGroup").forEach(function (gr, gi) { gr.classList.toggle("elig", stage >= 1 && p.groups.indexOf(gi) >= 0); });
      blk.querySelectorAll(".vzGroup i").forEach(function (d, di) { d.classList.toggle("pick", stage >= 2 && p.experts.indexOf(di) >= 0); });
      blk.querySelector(".vzShared").classList.toggle("pick", stage >= 2);
    }
    function place(animate) {
      var n = nodes[steps[cur].k], d = diag.getBoundingClientRect(), r = n.getBoundingClientRect();
      if (!animate) pulse.style.transition = "none";
      pulse.style.transform = "translate(" + (r.left - d.left) + "px," + (r.top - d.top + r.height / 2) + "px)";
      pulse.style.setProperty("--pc", COLOR[steps[cur].t] || "var(--vz-text)");
      if (!animate) { void pulse.offsetWidth; pulse.style.transition = ""; }
    }

    var p = Player(steps.length, render, function (i) {
      var k = steps[i].k;
      if (k === "tok" || k === "emb") return 2600;
      if (k === "head") return 3600;
      if (k === "mtp") return 4200;
      if (k === "norm") return 1500;
      return steps[i].t === "moe" ? 2300 : 2000;
    });
    var setTicks = ticks(mount, steps.map(function (s) {
      var t = STACK[s.t || s.k];
      return (s.l != null ? "L" + s.l + " " : "") + t.title;
    }), p);

    function render(i, last) {
      gen++;
      var my = gen;
      if (i === 0 && last === steps.length - 1) word = (word + 1) % (WORDS.length - 2);
      cur = i;
      wrap.classList.remove("posMode");
      posBtn.setAttribute("aria-pressed", "false");
      nodes.tok.querySelector(".vzTok").textContent = "“" + WORDS[word] + "”";
      nodes.head.querySelector(".vzHeadWord").textContent = "384 → 16,384 logits · target “" + WORDS[word + 1] + "”";
      nodes.mtp.querySelector(".vzMtpWord").textContent = "predicts t+2 · “" + WORDS[word + 2] + "”";
      steps.forEach(function (s, j) {
        nodes[s.k].classList.toggle("on", j === i);
        nodes[s.k].classList.toggle("done", j < i);
      });
      for (var ll = 0; ll < 10; ll++) {
        var mi = 2 + 2 * ll;
        nodes["c" + ll].classList.toggle("lit", mi <= i);
        var fi = mi + 1;
        setPicks(ll, fi < i ? 2 : 0);
      }
      var s = steps[i];
      place(true);
      var t = STACK[s.t || s.k];
      showInfo(t, s.l != null ? "Layer " + s.l + " · " + (s.k.charAt(0) === "m" ? "token mixer" : "feed-forward") : null, COLOR[s.t]);
      if (s.k.charAt(0) === "m" && s.l != null) restartClass(nodes["c" + s.l], "pop");
      if (s.t === "moe") {
        setTimeout(function () { if (my === gen) setPicks(s.l, 1); }, 450);
        setTimeout(function () { if (my === gen) setPicks(s.l, 2); }, 1100);
      }
      var r = rng(500 + word), target = 17 + Math.floor(r() * 14);
      Array.prototype.forEach.call(logits.children, function (bar, bi) {
        var on = s.k === "head" || s.k === "mtp";
        bar.style.height = on ? (bi === target ? 92 : 8 + r() * 52) + "%" : "8%";
        bar.classList.toggle("tgt", on && bi === target);
      });
      setTicks(i);
    }

    var posBtn = h("button", "vzToggle", "Positions");
    posBtn.type = "button";
    posBtn.setAttribute("aria-pressed", "false");
    posBtn.title = "Show where position information enters the model";
    posBtn.addEventListener("click", function () {
      var on = !wrap.classList.contains("posMode");
      if (on) {
        p.pause();
        wrap.classList.add("posMode");
        posBtn.setAttribute("aria-pressed", "true");
        showInfo(STACK.pos, null, "var(--mla)");
      } else {
        render(p.i, p.i);
      }
    });
    controls(panel.querySelector(".vzHead"), p, [posBtn]);
    p.init();
    place(false);
    if ("ResizeObserver" in window) new ResizeObserver(function () { place(false); }).observe(diag);
    else window.addEventListener("resize", function () { place(false); });
    whenVisible(panel, p);
  }

  // ------------------------------------------------------------------ 2. decode cache
  function buildCache(mount, panel) {
    var FIXED = 6 * 64 * 64 + 3 * 1152;      // GDN state + short-convolution inputs per layer: 28,032 numbers
    var PER_MLA = 96 + 16;                   // KV latent + shared rotary key per token: 112
    var PER_ATT = 2 * 6 * 64;                // keys + values per token, standard MHA with the same heads: 768
    var T = 4096, MAX = PER_ATT * T;
    var CROSS = Math.floor(8 * FIXED / (10 * PER_ATT - 2 * PER_MLA)) + 1;
    var GROW = 2 * PER_MLA, GROW_ATT = 10 * PER_ATT;

    mount.innerHTML = "";
    var wrap = h("div", "vzCache"), cols = h("div", "cCols"), side = h("div", "cSide");
    wrap.appendChild(cols);
    wrap.appendChild(side);
    mount.appendChild(wrap);

    function column(name, note, kind) {
      var col = h("div", "cCol");
      col.appendChild(h("h4", null, "<span>" + name + "</span><span>" + note + "</span>"));
      var rows = [];
      for (var l = 0; l < 10; l++) {
        var type = kind === "att" ? "att" : (l === 3 || l === 7 ? "mla" : "gdn");
        var lab = "L" + l + " · " + (type === "att" ? "attn" : type === "mla" ? "MLA" : "GDN");
        var row = h("div", "cRow " + type, '<span class="lab">' + lab + '</span><span class="cTrack"><i class="cBar"></i></span><span class="val"></span>');
        col.appendChild(row);
        rows.push({ type: type, bar: row.querySelector(".cBar"), val: row.querySelector(".val") });
      }
      var tot = h("div", "cTotal", "<span>Total</span><b></b>");
      col.appendChild(tot);
      cols.appendChild(col);
      return { rows: rows, total: tot.querySelector("b") };
    }
    var omo = column("Omoikane-50M-A27M", "8 GDN + 2 MLA", "omo");
    var att = column("All-attention, same heads", "10 × MHA", "att");

    side.innerHTML =
      '<span class="cKick">Tokens in the context</span>' +
      '<div class="cBig">0</div>' +
      '<input class="cSlider" type="range" min="0" max="' + T + '" step="1" value="0" aria-label="Tokens in the context">' +
      '<dl class="vzRead cStats">' +
      "<div><dt>Omoikane</dt><dd class='cO'></dd></div>" +
      "<div><dt>All-attention</dt><dd class='cA'></dd></div>" +
      "<div><dt>Per new token</dt><dd>" + fmt(GROW) + " against " + fmt(GROW_ATT) + " numbers: " + (GROW_ATT / GROW).toFixed(0) + "× less growth</dd></div>" +
      "</dl><p class='cMsg'></p>";
    var big = side.querySelector(".cBig"), slider = side.querySelector(".cSlider");
    var outO = side.querySelector(".cO"), outA = side.querySelector(".cA"), msg = side.querySelector(".cMsg");

    function set(t) {
      t = Math.max(0, Math.min(T, Math.round(t)));
      omo.rows.forEach(function (r) {
        var v = r.type === "gdn" ? FIXED : PER_MLA * t;
        r.bar.style.width = (v / MAX * 100) + "%";
        r.val.textContent = fmt(v);
      });
      att.rows.forEach(function (r) {
        var v = PER_ATT * t;
        r.bar.style.width = (v / MAX * 100) + "%";
        r.val.textContent = fmt(v);
      });
      var o = 8 * FIXED + GROW * t, a = GROW_ATT * t;
      omo.total.textContent = fmt(o);
      att.total.textContent = fmt(a);
      big.textContent = fmt(t);
      slider.value = t;
      outO.textContent = fmt(o) + " numbers";
      outA.textContent = fmt(a) + " numbers" + (t >= CROSS ? " · " + (a / o).toFixed(1) + "× Omoikane's" : "");
      if (t === 0) msg.textContent = "Before the first token each GDN layer already holds its fixed state, 28,032 numbers: " + fmt(8 * FIXED) + " across the eight layers. Attention caches start empty.";
      else if (t < CROSS) msg.textContent = "Up to token " + (CROSS - 1) + " the fixed GDN states are the larger cache. They never grow: each new token is folded into them in place.";
      else msg.textContent = "From token " + CROSS + " on Omoikane holds less, and the gap widens by " + fmt(GROW_ATT - GROW) + " numbers with every token. Only the two MLA layers grow, by 112 numbers each.";
    }

    var wanted = !reduce, visible = false, running = false, raf = 0, t0 = 0, cur = 0;
    var GROW_MS = 12000, HOLD_MS = 2600;
    function frame(now) {
      var el = now - t0;
      if (el > GROW_MS + HOLD_MS) { t0 = now; el = 0; }
      var q = Math.min(1, el / GROW_MS);
      cur = T * q * q * q;
      set(cur);
      raf = requestAnimationFrame(frame);
    }
    function sync() {
      var r = wanted && visible;
      if (r === running) return;
      running = r;
      wrap.classList.toggle("playing", r);
      if (r) { t0 = performance.now() - GROW_MS * Math.cbrt(cur / T); raf = requestAnimationFrame(frame); }
      else cancelAnimationFrame(raf);
    }
    var subs = [];
    var api = {
      play: function () { wanted = true; if (cur >= T) cur = 0; sync(); emit(); },
      pause: function () { wanted = false; sync(); emit(); },
      toggle: function () { if (wanted) api.pause(); else api.play(); },
      visible: function (v) { visible = v; sync(); },
      prev: function () { cur = Math.max(0, cur - (cur > 64 ? 256 : 8)); set(cur); },
      next: function () { cur = Math.min(T, cur + (cur >= 64 ? 256 : 8)); set(cur); },
      restart: function () { cur = 0; set(0); if (running) t0 = performance.now(); },
      get wanted() { return wanted; },
      on: function (f) { subs.push(f); }
    };
    function emit() { subs.forEach(function (f) { f(); }); }
    slider.addEventListener("input", function () { api.pause(); cur = +slider.value; set(cur); });
    controls(panel.querySelector(".vzHead"), api);
    set(0);
    emit();
    whenVisible(panel, api);
  }

  // ------------------------------------------------------------------ 3. gated delta rule (toy head)
  function buildDelta(mount, panel) {
    var K = 8;
    function unit(v) { var s = Math.sqrt(v.reduce(function (a, x) { return a + x * x; }, 0)); return v.map(function (x) { return x / s; }); }
    var KEYS = {
      A: unit([1, 1, 0, 0, 0, 0, 0, 0]),
      B: unit([0, 0.25, 1, 1, 0.8, 0, 0, 0]),
      C: unit([0, 0, 0, 0, 0.2, 1, 1, 1])
    };
    var SCRIPT = [
      { key: "A", v: [0.9, -0.6, 0.3, 0.8, -0.9, 0.2, 0.6, -0.4], a: 0.95, b: 1, label: "key A",
        note: "Key A arrives with its value v. The state is empty, so it recalls nothing, and the whole value is written under k." },
      { key: "B", v: [0.4, 0.9, -0.8, 0.1, 0.5, -0.6, -0.3, 0.9], a: 0.95, b: 1, label: "key B",
        note: "Key B, almost orthogonal to A, is written alongside it. A's entry is barely touched." },
      { key: "A", v: [-0.7, 0.8, -0.5, -0.2, 0.6, 0.9, -0.8, 0.3], a: 0.95, b: 1, label: "key A, new value",
        note: "Key A returns with a different value. The rule first recalls the old value and writes only the difference, so the new value replaces the old one instead of piling on top of it." },
      { key: "C", v: [-0.5, -0.3, 0.9, -0.9, 0.2, 0.4, 0.8, -0.7], a: 0.3, b: 1, label: "key C, small α",
        note: "A small α: the gate decides to forget. Everything stored so far shrinks to 30% before C is written." },
      { key: "B", v: [-0.8, 0.2, 0.7, 0.6, -0.4, -0.9, 0.5, 0.1], a: 0.95, b: 0.5, label: "key B, β = 0.5",
        note: "β = 0.5, a half-strength write: what the state returns for B moves only halfway to the new value." }
    ];
    function zeros() { var m = []; for (var i = 0; i < K; i++) { m.push([]); for (var j = 0; j < K; j++) m[i].push(0); } return m; }
    function recall(S, k) { var r = []; for (var j = 0; j < K; j++) { var s = 0; for (var i = 0; i < K; i++) s += S[i][j] * k[i]; r.push(s); } return r; }
    function dist(a, b) { return Math.sqrt(a.reduce(function (s, x, j) { return s + (x - b[j]) * (x - b[j]); }, 0)); }
    var snaps = [], S = zeros();
    SCRIPT.forEach(function (tk) {
      var k = KEYS[tk.key];
      var before = S.map(function (r) { return r.slice(); });
      var dec = S.map(function (r) { return r.map(function (x) { return x * tk.a; }); });
      var r1 = recall(dec, k);
      var e = tk.v.map(function (x, j) { return x - r1[j]; });
      var after = dec.map(function (row, i) { return row.map(function (x, j) { return x + tk.b * k[i] * e[j]; }); });
      var r2 = recall(after, k);
      snaps.push({ tk: tk, k: k, before: before, dec: dec, r1: r1, e: e, after: after, r2: r2 });
      S = after;
    });
    var PH = 5;

    mount.innerHTML = "";
    var wrap = h("div", "vzDelta"), mat = h("div", "dMat"), side = h("div", "dSide");
    wrap.appendChild(mat);
    wrap.appendChild(side);
    mount.appendChild(wrap);
    function gridRow(label, cls, n, lead) {
      var row = h("div", "dRow " + (cls || ""));
      row.appendChild(h("span", "dLab", label));
      if (lead) row.appendChild(lead);
      var cells = [];
      for (var j = 0; j < n; j++) { var c = h("i", "dCell"); row.appendChild(c); cells.push(c); }
      mat.appendChild(row);
      return cells;
    }
    var vCells = gridRow("v", "dTop", K, h("i", "dCorner dKLab", "k"));
    var kCells = [], sCells = [];
    for (var i = 0; i < K; i++) {
      var kc = h("i", "dCell dKey");
      kCells.push(kc);
      sCells.push(gridRow(i === 0 ? "S" : "", "dState", K, kc));
    }
    mat.appendChild(h("div", "dSpacer"));
    var rCells = gridRow("Sᵀk", "dRec", K, h("i", "dCorner"));
    var eCells = gridRow("v − Sᵀk", "dErr", K, h("i", "dCorner"));
    mat.appendChild(h("p", "dAxis", "rows: key dimensions (k on the left) · columns: value dimensions"));

    side.innerHTML =
      '<span class="cKick dStep"></span><div class="dTok"></div>' +
      '<div class="dGates"><div><span>α · keep</span><b class="dA"></b><span class="dMeter"><i class="dAm"></i></span></div>' +
      '<div><span>β · write</span><b class="dB"></b><span class="dMeter"><i class="dBm"></i></span></div></div>' +
      '<div class="dEq"><span data-ph="1">1 · decay&nbsp;&nbsp; S ← α S</span>' +
      '<span data-ph="2">2 · recall&nbsp; r = Sᵀk</span>' +
      '<span data-ph="3">3 · write&nbsp;&nbsp; S ← S + β k (v − r)ᵀ</span>' +
      '<span class="full">together: S_t = α_t (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ</span></div>' +
      '<p class="dCap"></p><dl class="vzRead"><div><dt>Recall error</dt><dd class="dE"></dd></div></dl>';
    var q = function (s) { return side.querySelector(s); };

    function color(x) {
      var a = Math.min(1, Math.abs(x) / 0.85);
      return x >= 0 ? "rgba(255,139,76," + (0.08 + 0.92 * a).toFixed(3) + ")" : "rgba(51,181,212," + (0.08 + 0.92 * a).toFixed(3) + ")";
    }
    function paint(cells, vals) { cells.forEach(function (c, j) { c.style.background = vals ? color(vals[j]) : ""; }); }
    function paintS(M) { sCells.forEach(function (row, i) { paint(row, M[i]); }); }

    var CAP = [
      null,
      "Decay: the whole state is multiplied by α, so old memories fade a little at every token.",
      "Recall: r = Sᵀk is what the state currently returns for this key. The error v − r is what still has to change.",
      "Write: S ← S + β k (v − r)ᵀ. This is one gradient step on ½‖Sᵀk − v‖² with learning rate β: the delta rule.",
      null
    ];
    var p = Player(snaps.length * PH, render, function (i) { var ph = i % PH; return ph === 0 ? 3200 : ph === 4 ? 2800 : 2200; });
    var setTicks = ticks(mount, (function () {
      var l = [];
      snaps.forEach(function (s, t) { ["token", "decay", "recall", "write", "check"].forEach(function (ph) { l.push("Token " + (t + 1) + " · " + ph); }); });
      return l;
    })(), p);

    function render(i) {
      var t = Math.floor(i / PH), ph = i % PH, s = snaps[t], tk = s.tk;
      q(".dStep").textContent = "Token " + (t + 1) + " of " + snaps.length;
      q(".dTok").textContent = tk.label;
      q(".dA").textContent = tk.a.toFixed(2);
      q(".dB").textContent = tk.b.toFixed(2);
      q(".dAm").style.width = tk.a * 100 + "%";
      q(".dBm").style.width = tk.b * 100 + "%";
      side.querySelectorAll(".dEq [data-ph]").forEach(function (sp) {
        var n = +sp.getAttribute("data-ph");
        sp.classList.toggle("on", n === ph);
        sp.classList.toggle("done", ph > n || ph === 4);
      });
      paint(kCells, s.k);
      paint(vCells, tk.v);
      var M = ph === 0 ? s.before : ph < 3 ? s.dec : s.after;
      paintS(M);
      var r = ph >= 2 ? (ph === 4 ? s.r2 : s.r1) : null;
      paint(rCells, r);
      paint(eCells, r ? tk.v.map(function (x, j) { return x - r[j]; }) : null);
      var err0 = dist(tk.v, recall(ph === 0 ? s.before : s.dec, s.k)), err1 = dist(tk.v, s.r2);
      q(".dE").textContent = ph >= 3 ? "‖v − Sᵀk‖ " + err0.toFixed(2) + " → " + err1.toFixed(2) : ph === 2 ? "‖v − Sᵀk‖ " + err0.toFixed(2) : "—";
      var cap = ph === 0 ? tk.note : ph === 4
        ? (tk.b === 1 ? "Check: for key " + tk.key + " the state now returns v itself; the recall error is " + err1.toFixed(2) + "." : "Check: with β = " + tk.b + " the error only halves, from " + err0.toFixed(2) + " to " + err1.toFixed(2) + ".")
        : CAP[ph].replace("α,", "α = " + tk.a + ",");
      q(".dCap").textContent = cap;
      wrap.setAttribute("data-ph", ph);
      setTicks(i);
    }
    controls(panel.querySelector(".vzHead"), p);
    p.init();
    whenVisible(panel, p);
  }

  // ------------------------------------------------------------------ 4. MoE routing (simulated scores)
  function buildMoe(mount, panel) {
    var E = 16, WIN = 6, N = 36, U = 0.08;
    var WORDS4 = ["a", "hybrid", "model", "thinks", "many", "thoughts", "together", "on", "one", "small", "desk", "."];
    var r = rng(7), pop = [];
    for (var e = 0; e < E; e++) pop.push((e < 4 ? 1.1 : 0) + (e === 9 ? 0.6 : 0) + (r() - 0.5) * 0.4);
    var bias = [], win = [];
    for (e = 0; e < E; e++) { bias.push(0); win.push(0); }
    var seq = [], history = [];
    for (var t = 0; t < N; t++) {
      var s = [], c = [];
      for (e = 0; e < E; e++) { var z = pop[e] + (r() - 0.5) * 2.2 - 0.6; s.push(1 / (1 + Math.exp(-z))); c.push(s[e] + bias[e]); }
      var gs = [0, 1, 2, 3].map(function (g) { var v = c.slice(g * 4, g * 4 + 4).sort(function (a, b) { return b - a; }); return v[0] + v[1]; });
      var elig = [0, 1, 2, 3].sort(function (a, b) { return gs[b] - gs[a]; }).slice(0, 2);
      var cand = [];
      elig.forEach(function (g) { for (var k = 0; k < 4; k++) cand.push(g * 4 + k); });
      cand.sort(function (a, b) { return c[b] - c[a]; });
      var sel = cand.slice(0, 4), sum = sel.reduce(function (a, k) { return a + s[k]; }, 0);
      var w = {};
      sel.forEach(function (k) { w[k] = s[k] / sum; win[k]++; });
      var rec = { t: t, word: WORDS4[t % WORDS4.length], s: s, c: c, bias: bias.slice(), gs: gs, elig: elig, sel: sel, w: w, win: win.slice(), hist: history.slice() };
      if ((t + 1) % WIN === 0) {
        var mean = 4 * WIN / E;
        var nb = bias.map(function (b, k) { return b + U * Math.sign(mean - win[k]); });
        var groupsLoad = [0, 1, 2, 3].map(function (g) { return win.slice(g * 4, g * 4 + 4).reduce(function (a, x) { return a + x; }, 0); });
        rec.balance = { delta: nb.map(function (b, k) { return b - bias[k]; }), groups: groupsLoad, newBias: nb };
        history.push(groupsLoad);
        rec.histAfter = history.slice();
        bias = nb;
        win = [];
        for (e = 0; e < E; e++) win.push(0);
      }
      seq.push(rec);
    }
    var steps = [];
    seq.forEach(function (rec, ti) { for (var ph = 0; ph < 4; ph++) steps.push({ ti: ti, ph: ph }); if (rec.balance) steps.push({ ti: ti, ph: 4 }); });

    mount.innerHTML = "";
    var wrap = h("div", "vzMoe"), main = h("div", "mMain"), side = h("div", "mSide");
    wrap.appendChild(main);
    wrap.appendChild(side);
    mount.appendChild(wrap);
    var wordsBox = h("div", "mWords");
    main.appendChild(wordsBox);
    var wordEls = WORDS4.map(function (wd) { var sp = h("span", null, wd); wordsBox.appendChild(sp); return sp; });
    var groupsBox = h("div", "mGroups");
    main.appendChild(groupsBox);
    var groupEls = [], exEls = [];
    for (var g = 0; g < 4; g++) {
      var gr = h("div", "mGroup", '<header><span>Group ' + (g + 1) + '</span><b class="gs"></b></header>');
      for (var k = 0; k < 4; k++) {
        var id = g * 4 + k;
        var ex = h("div", "mEx", '<span class="id">E' + (id + 1) + '</span><span class="bar"><i></i></span><span class="w"></span>' +
          '<span class="load"><i></i></span><span class="b"></span>');
        gr.appendChild(ex);
        exEls.push(ex);
      }
      groupsBox.appendChild(gr);
      groupEls.push(gr);
    }
    var shared = h("div", "mShared", "<span>Shared expert</span><span>every token · width 192</span>");
    main.appendChild(shared);
    side.innerHTML = '<span class="cKick mPh"></span><h4 class="mTitle"></h4><p class="mCap"></p>' +
      '<div class="mHist"><span>Tokens per group, each window of ' + WIN + ' tokens</span><div class="mHistRows"></div></div>';
    var qs = function (sel) { return side.querySelector(sel); };

    var TITLES = ["Score", "Pick groups", "Top 4", "Combine", "Balance"];
    var CAPS = [
      "The router gives each of the 16 experts a sigmoid score (bars). For choosing, each score is shifted by the expert's bias b.",
      "Each group is ranked by the sum of its two best shifted scores. Only the best 2 of 4 groups stay eligible.",
      "The 4 best shifted scores among the 8 eligible experts win. Their outputs are mixed by their raw scores, normalised to sum to one (the percentages).",
      "The four routed experts and the shared expert add their outputs to the residual stream. The other 12 experts did no work for this token.",
      null
    ];
    function histRows(list) {
      return list.map(function (gl, wi) {
        return '<div class="mHRow"><span>' + (wi + 1) + "</span>" + gl.map(function (x, gi) {
          return '<i style="width:' + (x / (4 * WIN) * 100) + '%" class="g' + gi + '" title="Group ' + (gi + 1) + ": " + x + '"></i>';
        }).join("") + "</div>";
      }).join("");
    }

    var p = Player(steps.length, render, function (i) { return [1700, 1600, 1900, 1400, 3400][steps[i].ph]; });
    function render(i) {
      var st = steps[i], rec = seq[st.ti], ph = st.ph;
      wordEls.forEach(function (el, wi) {
        var pos = rec.t % WORDS4.length;
        el.classList.toggle("on", wi === pos);
        el.classList.toggle("done", wi < pos);
      });
      var bias = ph === 4 ? rec.balance.newBias : rec.bias;
      exEls.forEach(function (el, k) {
        var gi = Math.floor(k / 4), eligible = rec.elig.indexOf(gi) >= 0, picked = rec.sel.indexOf(k) >= 0;
        el.querySelector(".bar i").style.width = (rec.s[k] * 100) + "%";
        el.classList.toggle("out", ph >= 1 && ph < 4 && !eligible);
        el.classList.toggle("pick", ph >= 2 && ph < 4 && picked);
        el.querySelector(".w").textContent = ph >= 2 && ph < 4 && picked ? Math.round(rec.w[k] * 100) + "%" : rec.s[k].toFixed(2);
        el.querySelector(".load i").style.width = Math.min(100, rec.win[k] / WIN * 100) + "%";
        var bEl = el.querySelector(".b");
        var d = ph === 4 ? rec.balance.delta[k] : 0;
        bEl.textContent = "b " + (bias[k] >= 0 ? "+" : "−") + Math.abs(bias[k]).toFixed(2) + (d > 0 ? " ↑" : d < 0 ? " ↓" : "");
        bEl.className = "b" + (d > 0 ? " up" : d < 0 ? " down" : "");
      });
      groupEls.forEach(function (gr, gi) {
        gr.classList.toggle("elig", ph >= 1 && ph < 4 && rec.elig.indexOf(gi) >= 0);
        gr.classList.toggle("out", ph >= 1 && ph < 4 && rec.elig.indexOf(gi) < 0);
        gr.querySelector(".gs").textContent = ph >= 1 && ph < 4 ? rec.gs[gi].toFixed(2) : "";
      });
      shared.classList.toggle("on", ph === 3);
      qs(".mPh").textContent = "Token " + (rec.t + 1) + " · “" + rec.word + "”";
      qs(".mTitle").textContent = TITLES[ph];
      var cap = CAPS[ph];
      if (ph === 4) {
        var gl = rec.balance.groups;
        cap = "After every optimiser step each expert's bias moves by u against its load: busy experts down (↓), idle ones up (↑). The bias only changes who is picked, not how outputs are weighted. This window: " +
          gl.join(" · ") + " tokens per group.";
      }
      qs(".mCap").textContent = cap;
      qs(".mHistRows").innerHTML = histRows(ph === 4 ? rec.histAfter : rec.hist) || '<div class="mHRow empty">after the first ' + WIN + " tokens</div>";
      setTicks(i);
    }
    var setTicks = ticks(mount, steps.map(function (st) { return "Token " + (st.ti + 1) + " · " + TITLES[st.ph]; }), p);
    controls(panel.querySelector(".vzHead"), p);
    p.init();
    whenVisible(panel, p);
  }

  // ------------------------------------------------------------------ 5. inside each block (dataflow)
  // Node positions are in SVG user units. Shapes and parameter counts are the model's (they add up to the paper's
  // 746,572 / 550,176 / 3,766,288 per block); the numbers inside the small visuals are illustrative.
  var NS = "http://www.w3.org/2000/svg";
  function sv(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function heat(x) {
    var a = Math.min(1, Math.abs(x) / 0.8);
    return x >= 0 ? "rgba(255,139,76," + (0.06 + 0.94 * a).toFixed(3) + ")" : "rgba(51,181,212," + (0.06 + 0.94 * a).toFixed(3) + ")";
  }
  var BLOCKS = {
    gdn: {
      label: "Gated DeltaNet", color: "var(--gdn)", vb: [1000, 750], where: "layers 0–2, 4–6, 8 and 9",
      nodes: [
        { id: "in", x: 380, y: 14, w: 240, h: 48, t: "x̂ = RMSNorm(x)", s: "[1, L, 384]", k: "io" },
        { id: "proj", x: 150, y: 100, w: 700, h: 50, t: "Fused projection", s: "384 → 1,548 · 594,432 parameters", k: "gdn" },
        { id: "qkv", x: 110, y: 200, w: 260, h: 50, t: "q, k, v", s: "3 × 384 = 1,152 channels", k: "gdn" },
        { id: "ab", x: 530, y: 200, w: 200, h: 50, t: "a, b", s: "6 + 6, one each per head", k: "gate" },
        { id: "g", x: 790, y: 200, w: 150, h: 50, t: "g", s: "output gate · 384", k: "gate" },
        { id: "conv", x: 110, y: 290, w: 260, h: 78, t: "Causal conv · SiLU", s: "width 4, one filter per channel", k: "gdn" },
        { id: "gates", x: 500, y: 290, w: 260, h: 78, t: "Gates α, β", s: "α = exp(−eᴬ·softplus(a+δ)) · β = σ(b)", k: "gate" },
        { id: "heads", x: 110, y: 400, w: 260, h: 50, t: "6 heads of 64", s: "ℓ2-normalise q and k", k: "gdn" },
        { id: "rule", x: 110, y: 490, w: 650, h: 98, t: "Gated delta rule", s: "S ← α (I − β k kᵀ) S + β k vᵀ", s2: "o = Sᵀ q · 6 states of 64 × 64", k: "state" },
        { id: "gate", x: 110, y: 622, w: 830, h: 46, t: "RMSNorm(o) ⊙ SiLU(g)", s: "per head · [1, L, 6 × 64]", k: "gate" },
        { id: "wo", x: 380, y: 696, w: 240, h: 46, t: "W_o · add to residual", s: "384 → 384 · 147,456", k: "io" }
      ],
      edges: [
        { id: "in-proj", a: "in", b: "proj" },
        { id: "proj-qkv", a: "proj", b: "qkv", ax: 240 },
        { id: "proj-ab", a: "proj", b: "ab", ax: 630 },
        { id: "proj-g", a: "proj", b: "g", ax: 865 },
        { id: "qkv-conv", a: "qkv", b: "conv" },
        { id: "ab-gates", a: "ab", b: "gates", bx: 630 },
        { id: "conv-heads", a: "conv", b: "heads" },
        { id: "heads-rule", a: "heads", b: "rule", bx: 240 },
        { id: "gates-rule", a: "gates", b: "rule", ax: 630, bx: 630 },
        { id: "rule-gate", a: "rule", b: "gate", bx: 435 },
        { id: "g-gate", a: "g", b: "gate", bx: 865 },
        { id: "gate-wo", a: "gate", b: "wo" }
      ],
      steps: [
        { n: ["in"], e: [], title: "Normalised input", body: "The block reads an RMS-normalised copy of the residual stream: one 384-number vector per token.", read: [["Shape", "[1, L, 384]"]] },
        { n: ["proj"], e: ["in-proj"], title: "One fused projection", body: "A single matrix multiplication makes everything the block needs: queries, keys and values (384 each, 6 heads of 64), the output gate g (384), and one decay input a and one write input b per head.", read: [["Shape", "[1, L, 384] → [1, L, 1,548]"], ["Parameters", "594,432"]] },
        { n: ["qkv", "ab", "g"], e: ["proj-qkv", "proj-ab", "proj-g"], title: "Split", body: "The 1,548 outputs are split three ways: the 1,152 channels of q, k and v go to the short convolution, a and b to the gates, and g waits for the output.", read: [["Shape", "1,152 + 12 + 384"]] },
        { n: ["conv"], e: ["qkv-conv"], title: "Short convolution", body: "A causal depthwise convolution of width 4, then SiLU, mixes each q, k and v channel with the same channel of the three tokens before. When decoding, those three inputs are all it keeps.", read: [["Shape", "[1, L, 1,152]"], ["Parameters", "4,608"], ["Cache", "3 × 1,152 numbers"]] },
        { n: ["heads"], e: ["conv-heads"], title: "Heads", body: "q, k and v are split into 6 heads of 64, and q and k are ℓ2-normalised per head. No 1/√64 scale is needed: the norm after the rule would remove it anyway.", read: [["Shape", "6 × [1, L, 64] each for q, k, v"]] },
        { n: ["gates"], e: ["ab-gates"], title: "Gates", body: "For each head and token: the decay α = exp(−eᴬ · softplus(a + δ)) and the write strength β = σ(b), both between 0 and 1. A and δ are learned per head and kept in fp32, as in Mamba-2.", read: [["Shape", "6 α and 6 β per token"], ["Parameters", "12 (A and δ)"]] },
        { n: ["rule"], e: ["heads-rule", "gates-rule"], title: "Gated delta rule", body: "Each head keeps a 64 × 64 state S. Per token it decays S by α, recalls what S holds for k, writes the correction towards v with strength β, and reads the result with q: o = Sᵀq. Training cuts the sequence into chunks of 128 and solves them in the WY form with a custom Metal kernel; decoding runs one token at a time.", read: [["State", "6 × 64 × 64, fixed whatever the length"], ["Cost", "O(H·K·V) per token at every position"]] },
        { n: ["gate"], e: ["rule-gate", "g-gate"], title: "Output gate", body: "Each head's output is RMS-normalised, with one 64-wide gain shared by the heads, and multiplied element by element by SiLU(g).", read: [["Shape", "[1, L, 6 × 64]"], ["Parameters", "64"]] },
        { n: ["wo"], e: ["gate-wo"], title: "Back to the residual stream", body: "W_o maps the 384 gated numbers back to the residual stream, where they are added to the block's input.", read: [["Shape", "[1, L, 384] → [1, L, 384]"], ["Parameters", "147,456 · block total 746,572"]] }
      ]
    },
    mla: {
      label: "MLA", color: "var(--mla)", vb: [1000, 700], where: "layers 3 and 7 (and the MTP block)",
      nodes: [
        { id: "in", x: 380, y: 14, w: 240, h: 48, t: "x̂ = RMSNorm(x)", s: "[1, L, 384]", k: "io" },
        { id: "down", x: 100, y: 100, w: 800, h: 50, t: "Fused down-projection", s: "384 → 688 · 264,192 parameters", k: "mla" },
        { id: "cq", x: 60, y: 200, w: 200, h: 56, t: "Query latent c_Q", s: "192 · RMSNorm", k: "mla" },
        { id: "ckv", x: 300, y: 200, w: 200, h: 56, t: "KV latent c_KV", s: "96 · RMSNorm", k: "cache" },
        { id: "kr", x: 540, y: 200, w: 180, h: 56, t: "Rotary key k_R", s: "16 · RoPE (position)", k: "cache" },
        { id: "z", x: 760, y: 200, w: 180, h: 56, t: "Gate z", s: "384", k: "gate" },
        { id: "upq", x: 60, y: 300, w: 200, h: 78, t: "Queries", s: "192 → 6 × (48 + 16)", s2: "RoPE on the 16", k: "mla" },
        { id: "cache", x: 300, y: 300, w: 420, h: 112, t: "KV cache", s: "112 numbers per token", k: "cache" },
        { id: "upkv", x: 300, y: 442, w: 420, h: 56, t: "Keys and values", s: "96 → 6 × (48 + 64) for every cached token", k: "mla" },
        { id: "attn", x: 60, y: 530, w: 660, h: 82, t: "Causal softmax attention", s: "6 heads · softmax(qᵀk / √64)", s2: "exact recall of any earlier token", k: "mla" },
        { id: "out", x: 60, y: 642, w: 880, h: 46, t: "concat ⊙ σ(z) · W_O · add to residual", s: "384 → 384 · 147,456", k: "io" }
      ],
      edges: [
        { id: "in-down", a: "in", b: "down" },
        { id: "down-cq", a: "down", b: "cq", ax: 160 },
        { id: "down-ckv", a: "down", b: "ckv", ax: 400 },
        { id: "down-kr", a: "down", b: "kr", ax: 630 },
        { id: "down-z", a: "down", b: "z", ax: 850 },
        { id: "cq-upq", a: "cq", b: "upq" },
        { id: "ckv-cache", a: "ckv", b: "cache", bx: 400 },
        { id: "kr-cache", a: "kr", b: "cache", bx: 630 },
        { id: "cache-upkv", a: "cache", b: "upkv" },
        { id: "upq-attn", a: "upq", b: "attn", bx: 160 },
        { id: "upkv-attn", a: "upkv", b: "attn", bx: 510 },
        { id: "attn-out", a: "attn", b: "out", bx: 390 },
        { id: "z-out", a: "z", b: "out", bx: 850 }
      ],
      steps: [
        { n: ["in"], e: [], title: "Normalised input", body: "The block reads an RMS-normalised copy of the residual stream: one 384-number vector per token.", read: [["Shape", "[1, L, 384]"]] },
        { n: ["down"], e: ["in-down"], title: "Fused down-projection", body: "One matrix multiplication compresses the token into a 192-number query latent, a 96-number key–value latent, a 16-number rotary key shared by all heads, and a 384-number output gate.", read: [["Shape", "[1, L, 384] → [1, L, 688]"], ["Parameters", "264,192"]] },
        { n: ["cq", "ckv", "kr", "z"], e: ["down-cq", "down-ckv", "down-kr", "down-z"], title: "Latents", body: "Both latents are RMS-normalised. The rotary key receives the token's position here, with RoPE on its 16 dimensions (base 10⁵ in Base, 2 × 10⁶ from Base-4K on).", read: [["Shapes", "192 · 96 · 16 · 384"], ["Parameters", "288 (two norms)"]] },
        { n: ["cache"], e: ["ckv-cache", "kr-cache"], title: "Into the cache", body: "Only the key–value latent and the rotary key depend on past tokens, so they are all the layer keeps: 96 + 16 = 112 numbers per token. Multi-head attention with the same heads would keep 2 × 6 × 64 = 768.", read: [["Cache", "+112 numbers per token"], ["Same heads, MHA", "768 per token"]] },
        { n: ["upq"], e: ["cq-upq"], title: "Queries", body: "The query latent is expanded to 6 heads, each with 48 position-free dimensions and 16 rotary ones; RoPE rotates the 16.", read: [["Shape", "192 → 6 × (48 + 16)"], ["Parameters", "73,728"]] },
        { n: ["upkv"], e: ["cache-upkv"], title: "Keys and values", body: "Every cached latent is expanded to a 48-dimensional key part and a 64-dimensional value per head. Each key gets the shared rotary key appended, so queries and keys have 48 + 16 = 64 dimensions, the same as the values, and fused attention kernels apply.", read: [["Shape", "96 → 6 × (48 + 64)"], ["Parameters", "64,512"]] },
        { n: ["attn"], e: ["upq-attn", "upkv-attn"], title: "Attention", body: "Each head takes a causal softmax over every earlier token, scaled by 1/√64, and mixes their values. This is exact retrieval: any cached token can be read back, however far away it is.", read: [["Shape", "6 × [1, L, 64]"], ["Scale", "1 / √(48 + 16)"]] },
        { n: ["out"], e: ["attn-out", "z-out"], title: "Gate and output", body: "The six head outputs are concatenated, multiplied by σ(z), projected by W_O back to 384 numbers and added to the residual stream.", read: [["Parameters", "147,456 · block total 550,176"]] }
      ]
    },
    moe: {
      label: "MoE", color: "var(--moe)", vb: [1000, 724], where: "the feed-forward block of layers 1–8",
      nodes: [
        { id: "in", x: 380, y: 14, w: 240, h: 48, t: "x̂ = RMSNorm(x)", s: "[1, L, 384]", k: "io" },
        { id: "router", x: 200, y: 98, w: 600, h: 92, t: "Router", s: "σ(x̂ · r_e) for 16 experts · fp32", k: "moe" },
        { id: "groups", x: 120, y: 222, w: 760, h: 72, t: "Best 2 of 4 groups", s: "each group ranked by the sum of its 2 best (score + bias)", k: "moe" },
        { id: "topk", x: 300, y: 326, w: 400, h: 52, t: "Top 4 of the 8 eligible", s: "weights: raw scores normalised to sum to 1", k: "moe" },
        { id: "experts", x: 40, y: 412, w: 700, h: 146, t: "Routed experts", s: "16 × SwiGLU 384 → 192 → 384 · 221,184 each", k: "moe" },
        { id: "shared", x: 770, y: 412, w: 190, h: 146, t: "Shared expert", s: "every token", s2: "221,184", k: "moe" },
        { id: "combine", x: 200, y: 594, w: 600, h: 50, t: "Σ w · FFN_e(x̂) + FFN_shared(x̂)", s: "add to residual · 1.11M of 3.77M active", k: "io" },
        { id: "balance", x: 200, y: 670, w: 600, h: 48, t: "Balance, after the optimiser step", s: "b_e ← b_e + u · sign(c̄ − c_e)", k: "plain", dashed: true }
      ],
      edges: [
        { id: "in-router", a: "in", b: "router" },
        { id: "router-groups", a: "router", b: "groups" },
        { id: "groups-topk", a: "groups", b: "topk" },
        { id: "topk-experts", a: "topk", b: "experts", bx: 390 },
        { id: "in-shared", pts: [[620, 38], [865, 38], [865, 412]] },
        { id: "experts-combine", a: "experts", b: "combine", ax: 390, bx: 450 },
        { id: "shared-combine", a: "shared", b: "combine", ax: 865, bx: 700 },
        { id: "combine-balance", a: "combine", b: "balance", dashed: true }
      ],
      steps: [
        { n: ["in"], e: [], title: "Normalised input", body: "The feed-forward block reads its own RMS-normalised copy of the residual stream, after the token mixer has added its output.", read: [["Shape", "[1, L, 384]"]] },
        { n: ["router"], e: ["in-router"], title: "Router scores", body: "Each of the 16 experts has a router vector; its score is a sigmoid of the dot product with the token, computed in fp32.", read: [["Shape", "16 scores in (0, 1)"], ["Parameters", "6,144 + 16 biases"]] },
        { n: ["groups"], e: ["router-groups"], title: "Best 2 of 4 groups", body: "For choosing only, each score is shifted by the expert's balancing bias. A group is ranked by the sum of its two best shifted scores, and only the best 2 of the 4 groups stay eligible: a structured sparsity prior at this scale.", read: [["Eligible", "8 of 16 experts"]] },
        { n: ["topk"], e: ["groups-topk"], title: "Top 4", body: "The 4 best shifted scores among the 8 eligible experts win. Their raw, unshifted scores, normalised to sum to one, become the mixing weights.", read: [["Chosen", "4 of 16"], ["Weights", "s_e / Σ s (ρ = 1)"]] },
        { n: ["experts", "shared"], e: ["topk-experts", "in-shared"], title: "Experts run", body: "The four chosen SwiGLU experts and the shared expert process the token; the other 12 do no work for it. In training all tokens go to their experts in one batched, dropless dispatch.", read: [["Per expert", "384 → 192 → 384 · 221,184"], ["Active", "4 + 1 experts"]] },
        { n: ["combine"], e: ["experts-combine", "shared-combine"], title: "Combine", body: "The weighted sum of the four routed outputs, plus the shared expert's output, is added to the residual stream.", read: [["Shape", "[1, L, 384]"], ["Active", "1.11M of 3.77M parameters"]] },
        { n: ["balance"], e: ["combine-balance"], title: "Balance", body: "After every optimiser step each expert's bias moves by u against its load in that step: busy experts down, idle ones up (u = 3 × 10⁻³ in pre-training, 10⁻³ after; frozen once 98% of a phase's tokens are seen). It changes which experts are chosen, never how they are weighted; a small sequence-level balance loss, weight 10⁻⁴, adds a guard.", read: [["u", "3 × 10⁻³, then 10⁻³"], ["Balance loss", "λ = 10⁻⁴"]] }
      ]
    }
  };

  function edgePath(e, N) {
    if (e.pts) return "M" + e.pts.map(function (p) { return p[0] + " " + p[1]; }).join(" L");
    var a = N[e.a], b = N[e.b];
    var x1 = e.ax != null ? e.ax : a.x + a.w / 2, y1 = a.y + a.h, x2 = e.bx != null ? e.bx : b.x + b.w / 2, y2 = b.y;
    if (x1 === x2) return "M" + x1 + " " + y1 + " L" + x2 + " " + y2;
    var my = (y1 + y2) / 2;
    return "M" + x1 + " " + y1 + " C" + x1 + " " + my + " " + x2 + " " + my + " " + x2 + " " + y2;
  }
  var KIND = { gdn: "var(--gdn)", state: "var(--gdn)", mla: "var(--mla)", cache: "var(--mla)", moe: "var(--moe)", gate: "var(--mtp)", io: "var(--vz-text)", plain: "var(--dense)" };

  // the small live visuals inside the diagrams (illustrative values)
  var MINI = {
    gdn: function (svg, N) {
      var c = N.conv, conv = [];
      for (var i = 0; i < 4; i++) conv.push(sv("rect", { x: c.x + 14 + i * 30, y: c.y + 50, width: 24, height: 16, rx: 3, "class": "mTok" }, svg));
      sv("text", { x: c.x + 140, y: c.y + 62, "class": "fS" }, svg).textContent = "t−3 … t";
      var gt = N.gates, bars = {};
      [["α", 0], ["β", 1]].forEach(function (x) {
        var X = gt.x + 14 + x[1] * 124;
        sv("text", { x: X, y: gt.y + 64, "class": "fS" }, svg).textContent = x[0];
        sv("rect", { x: X + 14, y: gt.y + 56, width: 90, height: 6, rx: 3, "class": "mTrack" }, svg);
        bars[x[0]] = sv("rect", { x: X + 14, y: gt.y + 56, width: 0, height: 6, rx: 3, "class": "mFill gate" }, svg);
      });
      var r = N.rule, cells = [];
      for (var hd = 0; hd < 6; hd++) {
        var x0 = r.x + 300 + hd * 56, y0 = r.y + 16, hc = [];
        for (var a = 0; a < 6; a++) for (var b = 0; b < 6; b++) hc.push(sv("rect", { x: x0 + b * 8, y: y0 + a * 8, width: 7, height: 7, rx: 1.5, fill: heat(0) }, svg));
        sv("text", { x: x0, y: y0 + 64, "class": "fS" }, svg).textContent = "head " + (hd + 1);
        cells.push(hc);
      }
      function unit(v) { var s = Math.sqrt(v.reduce(function (q, x) { return q + x * x; }, 0)) || 1; return v.map(function (x) { return x / s; }); }
      function states(t) {   // the six toy states after t tokens, by the delta rule itself
        var S = [];
        for (var hh = 0; hh < 6; hh++) { S.push([]); for (var q = 0; q < 36; q++) S[hh].push(0); }
        for (var tk = 1; tk <= t; tk++) {
          var rr = rng(4000 + tk);
          for (hh = 0; hh < 6; hh++) {
            var k = unit([0, 0, 0, 0, 0, 0].map(function () { return rr() < 0.4 ? rr() : 0; }).map(function (x, i) { return i === Math.floor(rr() * 6) ? 1 : x; }));
            var v = [0, 0, 0, 0, 0, 0].map(function () { return rr() * 1.6 - 0.8; });
            var al = 0.8 + rr() * 0.19, be = 0.4 + rr() * 0.55, Sh = S[hh];
            for (q = 0; q < 36; q++) Sh[q] *= al;
            var rec = [0, 1, 2, 3, 4, 5].map(function (j) { var s = 0; for (var i = 0; i < 6; i++) s += Sh[i * 6 + j] * k[i]; return s; });
            for (var i2 = 0; i2 < 6; i2++) for (var j = 0; j < 6; j++) Sh[i2 * 6 + j] += be * k[i2] * (v[j] - rec[j]);
          }
        }
        return S;
      }
      return function (stepIdx, token) {
        var r2 = rng(9000 + token), al = 0.8 + r2() * 0.19, be = 0.4 + r2() * 0.55;
        conv.forEach(function (el, i) { el.classList.toggle("lit", stepIdx >= 3); el.classList.toggle("now", stepIdx === 3 && i === 3); });
        bars["α"].setAttribute("width", stepIdx >= 5 ? 90 * al : 0);
        bars["β"].setAttribute("width", stepIdx >= 5 ? 90 * be : 0);
        var S = states(stepIdx >= 6 ? token : token - 1);
        cells.forEach(function (hc, hh) { hc.forEach(function (el, q) { el.setAttribute("fill", heat(S[hh][q])); }); });
      };
    },
    mla: function (svg, N) {
      var c = N.cache, rows = [], MAXR = 11;
      for (var i = 0; i < MAXR; i++) {
        var y = c.y + 14 + i * 8.6;
        rows.push([sv("rect", { x: c.x + 200, y: y, width: 150, height: 6, rx: 2, "class": "mRow lat" }, svg),
                   sv("rect", { x: c.x + 354, y: y, width: 26, height: 6, rx: 2, "class": "mRow rope" }, svg)]);
      }
      sv("text", { x: c.x + 200, y: c.y + 108, "class": "fS mLab" }, svg).textContent = "latent 96 · rotary 16";
      var sub = svg.querySelector('[data-id="cache"] .fS');
      var a = N.attn, bars = [];
      for (i = 0; i < MAXR; i++) bars.push(sv("rect", { x: a.x + 380 + i * 24, y: a.y + 66, width: 18, height: 0, rx: 2, "class": "mFill mla" }, svg));
      sv("text", { x: a.x + 380, y: a.y + 78, "class": "fS mLab" }, svg).textContent = "weights over cached tokens";
      return function (stepIdx, token) {
        var n = ((token - 1) % MAXR) + 1, shown = stepIdx >= 3 ? n : n - 1;
        rows.forEach(function (rw, i) {
          rw.forEach(function (el) { el.classList.toggle("on", i < shown); el.classList.toggle("new", stepIdx === 3 && i === n - 1); });
        });
        sub.textContent = shown + (shown === 1 ? " token · " : " tokens · ") + fmt(112 * shown) + " numbers";
        var r = rng(7000 + token), lg = [];
        for (var i2 = 0; i2 < n; i2++) lg.push(0.35 * (i2 - n) / 3 + r() * 1.6 + (i2 === Math.floor(r() * n) ? 1.8 : 0));
        var mx = Math.max.apply(null, lg), ex = lg.map(function (x) { return Math.exp(x - mx); }), sm = ex.reduce(function (q, x) { return q + x; }, 0);
        bars.forEach(function (el, i3) {
          var w = i3 < n && stepIdx >= 6 ? ex[i3] / sm : 0;
          el.setAttribute("height", 44 * w);
          el.setAttribute("y", a.y + 66 - 44 * w);
        });
      };
    },
    moe: function (svg, N) {
      var R = N.router, rb = [];
      for (var e = 0; e < 16; e++) {
        sv("rect", { x: R.x + 14 + e * 35.5, y: R.y + 52, width: 26, height: 30, rx: 2, "class": "mTrack" }, svg);
        rb.push(sv("rect", { x: R.x + 14 + e * 35.5, y: R.y + 82, width: 26, height: 0, rx: 2, "class": "mFill moe" }, svg));
      }
      var G = N.groups, chips = [];
      for (var g = 0; g < 4; g++) {
        var gx = G.x + 470 + g * 72;
        var rect = sv("rect", { x: gx, y: G.y + 14, width: 64, height: 44, rx: 8, "class": "mChip" }, svg);
        var t1 = sv("text", { x: gx + 10, y: G.y + 32, "class": "fS" }, svg);
        t1.textContent = "group " + (g + 1);
        var t2 = sv("text", { x: gx + 10, y: G.y + 49, "class": "fT mSmall" }, svg);
        chips.push({ rect: rect, val: t2 });
      }
      var X = N.experts, boxes = [];
      for (e = 0; e < 16; e++) {
        var gi = Math.floor(e / 4), bx = X.x + 16 + gi * 170 + (e % 4) * 40;
        var b = sv("rect", { x: bx, y: X.y + 62, width: 34, height: 58, rx: 6, "class": "mExp" }, svg);
        var lb = sv("text", { x: bx + 5, y: X.y + 80, "class": "fS mSmall" }, svg);
        lb.textContent = "E" + (e + 1);
        var wt = sv("text", { x: bx + 4, y: X.y + 112, "class": "fS mW" }, svg);
        boxes.push({ b: b, w: wt });
      }
      var S = N.shared, sh = sv("rect", { x: S.x + 16, y: S.y + 74, width: 158, height: 46, rx: 8, "class": "mExp" }, svg);
      return function (stepIdx, token) {
        var r = rng(3000 + token), s = [], bias = [], c = [];
        for (var e2 = 0; e2 < 16; e2++) {
          var z = (r() + r() + r() - 1.5) * 2.2 - 0.2;
          s.push(1 / (1 + Math.exp(-z)));
          bias.push((r() - 0.5) * 0.08);
          c.push(s[e2] + bias[e2]);
        }
        var gs = [0, 1, 2, 3].map(function (g2) { var v = c.slice(g2 * 4, g2 * 4 + 4).sort(function (p, q) { return q - p; }); return v[0] + v[1]; });
        var elig = [0, 1, 2, 3].sort(function (p, q) { return gs[q] - gs[p]; }).slice(0, 2), cand = [];
        elig.forEach(function (g2) { for (var k = 0; k < 4; k++) cand.push(g2 * 4 + k); });
        cand.sort(function (p, q) { return c[q] - c[p]; });
        var sel = cand.slice(0, 4), sum = sel.reduce(function (q, k) { return q + s[k]; }, 0);
        rb.forEach(function (el, i) {
          var hgt = stepIdx >= 1 ? 30 * s[i] : 0;
          el.setAttribute("height", hgt);
          el.setAttribute("y", R.y + 82 - hgt);
          el.classList.toggle("pick", stepIdx >= 3 && sel.indexOf(i) >= 0);
          el.classList.toggle("dim", stepIdx >= 2 && elig.indexOf(Math.floor(i / 4)) < 0);
        });
        chips.forEach(function (ch, g2) {
          ch.val.textContent = stepIdx >= 2 ? gs[g2].toFixed(2) : "–";
          ch.rect.classList.toggle("pick", stepIdx >= 2 && elig.indexOf(g2) >= 0);
        });
        boxes.forEach(function (bx2, i) {
          var on = stepIdx >= 4 && sel.indexOf(i) >= 0;
          bx2.b.classList.toggle("pick", on);
          bx2.w.textContent = on ? Math.round(s[i] / sum * 100) + "%" : "";
        });
        sh.classList.toggle("pick", stepIdx >= 4);
      };
    }
  };

  function drawBlock(key) {
    var B = BLOCKS[key], N = {};
    B.nodes.forEach(function (n) { N[n.id] = n; });
    var svg = sv("svg", { viewBox: "0 0 " + B.vb[0] + " " + B.vb[1], role: "img", "aria-label": B.label + " block, data flow" });
    var defs = sv("defs", {}, svg);
    ["dim", "on"].forEach(function (m) {
      var mk = sv("marker", { id: "fa-" + key + "-" + m, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
      sv("path", { d: "M0 1 L10 5 L0 9 z", "class": "fArrow " + m }, mk);
    });
    var E = {};
    B.edges.forEach(function (e) {
      var d = edgePath(e, N), target = N[e.b] || N.shared;
      var p = sv("path", { d: d, "class": "fE" + (e.dashed ? " dashed" : ""), "marker-end": "url(#fa-" + key + "-dim)" }, svg);
      p.style.setProperty("--c", KIND[target.k] || "var(--vz-text)");
      E[e.id] = { el: p, d: d, c: KIND[target.k] || "var(--vz-text)" };
    });
    var G = {};
    B.nodes.forEach(function (n) {
      var g = sv("g", { "class": "fN " + n.k + (n.dashed ? " dashed" : ""), "data-id": n.id }, svg);
      sv("rect", { x: n.x, y: n.y, width: n.w, height: n.h, rx: 10, "class": "box" }, g);
      sv("text", { x: n.x + 14, y: n.y + 22, "class": "fT" }, g).textContent = n.t;
      if (n.s) sv("text", { x: n.x + 14, y: n.y + 39, "class": "fS" }, g).textContent = n.s;
      if (n.s2) sv("text", { x: n.x + 14, y: n.y + 55, "class": "fS" }, g).textContent = n.s2;
      G[n.id] = g;
    });
    var particles = sv("g", {}, svg);
    var mini = MINI[key](svg, N);
    return { B: B, svg: svg, E: E, G: G, particles: particles, mini: mini, key: key };
  }

  function buildBlocks(mount, panel) {
    mount.innerHTML = "";
    var wrap = h("div", "vzBlocks"), stage = h("div", "fWrap"), info = h("div", "vzInfo");
    wrap.appendChild(stage);
    wrap.appendChild(info);
    mount.appendChild(wrap);
    var kick = h("span", "vzKick"), title = h("h4"), body = h("p"), read = h("dl", "vzRead");
    [kick, title, body, read].forEach(function (x) { info.appendChild(x); });
    var tickHolder = h("div");
    mount.appendChild(tickHolder);

    var subs = [], cur = null, visible = false, token = 1;
    var proxy = {
      go: function (k) { cur.p.go(k); }, next: function () { cur.p.next(); }, prev: function () { cur.p.prev(); },
      restart: function () { cur.p.restart(); }, play: function () { cur.p.play(); }, pause: function () { cur.p.pause(); },
      toggle: function () { cur.p.toggle(); }, get wanted() { return cur ? cur.p.wanted : !reduce; },
      on: function (f) { subs.push(f); }
    };
    var tabs = ["gdn", "mla", "moe"].map(function (k) {
      var b = h("button", "vzToggle vzTab", BLOCKS[k].label);
      b.type = "button";
      b.setAttribute("aria-pressed", "false");
      b.style.setProperty("--tc", BLOCKS[k].color);
      b.addEventListener("click", function () { select(k); });
      b.dataset.k = k;
      return b;
    });

    function select(key) {
      var wasWanted = cur ? cur.p.wanted : !reduce;
      if (cur) { cur.p.pause(); cur.p.visible(false); }
      tabs.forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.k === key ? "true" : "false"); });
      stage.innerHTML = "";
      tickHolder.innerHTML = "";
      var D = drawBlock(key);
      stage.appendChild(D.svg);
      var steps = D.B.steps;
      var p = Player(steps.length, function (i, last) {
        if (i === 0 && last === steps.length - 1) token++;
        var st = steps[i];
        Object.keys(D.G).forEach(function (id) {
          var idx = -1;
          steps.forEach(function (s2, j) { if (s2.n.indexOf(id) >= 0 && idx < 0) idx = j; });
          D.G[id].classList.toggle("on", st.n.indexOf(id) >= 0);
          D.G[id].classList.toggle("done", idx >= 0 && idx < i);
        });
        D.particles.innerHTML = "";
        Object.keys(D.E).forEach(function (id) {
          var on = st.e.indexOf(id) >= 0, idx = -1;
          steps.forEach(function (s2, j) { if (s2.e.indexOf(id) >= 0 && idx < 0) idx = j; });
          var E = D.E[id];
          E.el.classList.toggle("on", on);
          E.el.classList.toggle("done", idx >= 0 && idx < i);
          E.el.setAttribute("marker-end", "url(#fa-" + key + "-" + (on ? "on" : "dim") + ")");
          if (on && !reduce) {
            var c = sv("circle", { r: 5, "class": "fP" }, D.particles);
            c.style.setProperty("--c", E.c);
            sv("animateMotion", { dur: "1.1s", repeatCount: "indefinite", path: E.d }, c);
          }
        });
        D.mini(i, token);
        kick.textContent = D.B.label + " · " + D.B.where + " · token " + token;
        kick.style.setProperty("--ic", D.B.color);
        title.textContent = st.title;
        body.textContent = st.body;
        read.innerHTML = "";
        st.read.forEach(function (r) { read.appendChild(h("div", null, "<dt>" + r[0] + "</dt><dd>" + r[1] + "</dd>")); });
        setTicks(i);
      }, function (i) { return i === 0 ? 1800 : 2700; });
      var setTicks = ticks(tickHolder, steps.map(function (s2) { return s2.title; }), p);
      p.on(function () { subs.forEach(function (f) { f(); }); });
      cur = { p: p, key: key };
      p.init();
      if (!wasWanted) p.pause();
      p.visible(visible);
    }

    controls(panel.querySelector(".vzHead"), proxy, tabs);
    select("gdn");
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (cur) cur.p.visible(visible); }, { threshold: 0.2 }).observe(panel);
    } else { visible = true; cur.p.visible(true); }
    // the forward-pass animation sends block clicks here
    document.addEventListener("omo:block", function (ev) {
      select(ev.detail);
      panel.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    });
  }

  // ------------------------------------------------------------------ boot
  var BUILD = { stack: buildStack, blocks: buildBlocks, cache: buildCache, delta: buildDelta, moe: buildMoe };
  document.querySelectorAll("[data-viz]").forEach(function (mount) {
    var fn = BUILD[mount.getAttribute("data-viz")];
    if (fn) fn(mount, mount.closest(".vizPanel"));
  });
})();
