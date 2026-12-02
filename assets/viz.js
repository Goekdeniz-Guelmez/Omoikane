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

  // ------------------------------------------------------------------ boot
  var BUILD = { stack: buildStack, cache: buildCache, delta: buildDelta, moe: buildMoe };
  document.querySelectorAll("[data-viz]").forEach(function (mount) {
    var fn = BUILD[mount.getAttribute("data-viz")];
    if (fn) fn(mount, mount.closest(".vizPanel"));
  });
})();
