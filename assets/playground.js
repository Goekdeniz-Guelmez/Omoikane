// Playground: text completion with the base models and a chat with the fine-tuned ones, running in the visitor's
// browser (assets/omoikane-worker.js). One worker holds one model at a time.
(function () {
  "use strict";
  var root = document.getElementById("playground");
  if (!root) return;
  var HFAPI = "https://huggingface.co/api/models/";
  var REPOS = {
    "Base": "Goekdeniz-Guelmez/Omoikane-50M-A27M-Base",
    "Base-4K": "Goekdeniz-Guelmez/Omoikane-50M-A27M-Base-4K",
    "Instruct": "Goekdeniz-Guelmez/Omoikane-50M-A27M-Instruct",
    "Chat": "Goekdeniz-Guelmez/Omoikane-50M-A27M-Chat"
  };
  var SIZES = {};
  var worker = null, loadedRepo = null, loadingRepo = null, current = null, genId = 0;
  function $(sel, el) { return (el || root).querySelector(sel); }
  function $$(sel, el) { return Array.prototype.slice.call((el || root).querySelectorAll(sel)); }
  function fmt(n) { return Math.round(n).toLocaleString("en-US"); }
  function mb(bytes) { return Math.round(bytes / 1e6) + " MB"; }
  function show(text) { return text.replace(/\n/g, "↵\n").replace(/\t/g, "⇥"); }

  // ---------------------------------------------------------------- panes and tabs
  var panes = {};
  $$(".pgPane").forEach(function (p) { panes[p.getAttribute("data-pane")] = p; });
  var active = "complete";
  $$(".pgTab").forEach(function (b) {
    b.addEventListener("click", function () {
      active = b.getAttribute("data-pane");
      $$(".pgTab").forEach(function (x) { x.setAttribute("aria-selected", x === b ? "true" : "false"); });
      Object.keys(panes).forEach(function (k) { panes[k].hidden = k !== active; });
      refresh();
    });
  });
  var choice = { complete: "Base", chat: "Instruct" };
  $$(".pgModel").forEach(function (b) {
    b.addEventListener("click", function () {
      if (b.disabled) return;
      var pane = b.closest(".pgPane").getAttribute("data-pane");
      choice[pane] = b.getAttribute("data-model");
      refresh();
    });
  });

  function paneEl(sel) { return $(sel, panes[active]); }
  function refresh() {
    Object.keys(panes).forEach(function (k) {
      var p = panes[k], name = choice[k], repo = REPOS[name], isLoaded = loadedRepo === repo;
      $$(".pgModel", p).forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-model") === name ? "true" : "false"); });
      var btn = $(".pgLoadBtn", p);
      btn.hidden = isLoaded;
      btn.disabled = !!loadingRepo;
      btn.textContent = "Load " + name + (SIZES[repo] ? " · " + mb(SIZES[repo]) : " · 193 MB");
      $(".pgReady", p).hidden = !isLoaded;
      $(".pgReady", p).textContent = isLoaded ? name + " is loaded and runs on this device" : "";
      $$(".pgNeedsModel", p).forEach(function (el) { el.disabled = !isLoaded || !!current; });
      $$(".pgStop", p).forEach(function (el) { el.disabled = !current; });
    });
  }

  // ---------------------------------------------------------------- worker
  function ensureWorker() {
    if (worker) return worker;
    worker = new Worker("assets/omoikane-worker.js");
    worker.onmessage = function (ev) { onMessage(ev.data); };
    worker.onerror = function (e) { status("The model could not start: " + (e.message || "worker error"), true); loadingRepo = null; refresh(); };
    return worker;
  }
  function status(text, isError) {
    var el = paneEl(".pgStatus");
    el.textContent = text || "";
    el.classList.toggle("err", !!isError);
  }
  function progress(f) {
    var bar = paneEl(".pgProgress");
    bar.hidden = f == null;
    if (f != null) bar.firstElementChild.style.width = (f * 100).toFixed(1) + "%";
  }
  function load(name) {
    var repo = REPOS[name];
    if (loadingRepo || loadedRepo === repo) return;
    loadingRepo = repo;
    loadedRepo = null;
    ensureWorker().postMessage({ type: "load", repo: repo });
    status("Starting…");
    progress(0);
    refresh();
  }
  $$(".pgLoadBtn").forEach(function (b) { b.addEventListener("click", function () { load(choice[active]); }); });

  function onMessage(m) {
    if (m.type === "status") status(m.text);
    else if (m.type === "progress") {
      progress(m.total ? m.loaded / m.total : null);
      status("Downloading the weights from Hugging Face: " + mb(m.loaded) + (m.total ? " of " + mb(m.total) : ""));
    } else if (m.type === "ready") {
      loadingRepo = null;
      loadedRepo = m.repo;
      progress(null);
      status(m.already ? "" : "Ready in " + m.seconds.toFixed(1) + " s. The weights stay in your browser's cache for next time.");
      refresh();
    } else if (m.type === "prefill" && current) {
      current.onPrefill(m);
    } else if (m.type === "started" && current && m.id === current.id) {
      current.onStart(m);
    } else if (m.type === "token" && current && m.id === current.id) {
      current.onToken(m);
    } else if (m.type === "done" && current && m.id === current.id) {
      var c = current;
      current = null;
      c.onDone(m);
      refresh();
    } else if (m.type === "error") {
      var was = current;
      current = null;
      if (loadingRepo) { loadingRepo = null; progress(null); }
      status(m.message, true);
      if (was && was.onDone) was.onDone({ reason: "error", stats: null });
      refresh();
    }
  }
  function params(pane) {
    var v = function (n) { return parseFloat($("[name=" + n + "]", pane).value); };
    return { temperature: v("temperature"), topP: v("topP"), topK: Math.round(v("topK")), repetitionPenalty: v("repetitionPenalty"), maxTokens: Math.round(v("maxTokens")) };
  }
  // live values next to the sliders
  $$(".pgSet input[type=range]").forEach(function (inp) {
    var out = inp.parentElement.querySelector("output");
    var upd = function () { out.textContent = inp.name === "topK" && +inp.value === 0 ? "off" : inp.value; };
    inp.addEventListener("input", upd);
    upd();
  });
  function setStats(pane, s) {
    if (!s) return;
    $(".pgSpeed", pane).textContent = s.tps ? s.tps.toFixed(1) + " tok/s" : "–";
    $(".pgCtx", pane).textContent = s.context != null ? fmt(s.context) + " tokens" : "–";
    $(".pgCache", pane).textContent = s.cache != null ? fmt(s.cache) + " numbers" : "–";
  }

  // ---------------------------------------------------------------- complete
  var cp = panes.complete, prompt = $("[name=prompt]", cp), doc = $(".pgDoc", cp), inspector = $(".pgInspect", cp);
  var toks = [];
  $$(".pgEx", cp).forEach(function (b) { b.addEventListener("click", function () { prompt.value = b.getAttribute("data-text"); prompt.focus(); }); });
  function inspect(i) {
    var t = toks[i];
    if (!t) return;
    $$(".pgTok.sel", doc).forEach(function (el) { el.classList.remove("sel"); });
    t.el.classList.add("sel");
    var top = t.top, chosenIn = top.some(function (c) { return c.id === t.id; });
    inspector.innerHTML = "<span>Token " + (i + 1) + ": the model's top 5</span>" + top.map(function (c) {
      return '<div class="' + (c.id === t.id ? "chosen" : "") + '"><code>' + escapeHtml(show(c.text)) + "</code><i style=\"width:" +
        (c.p * 100).toFixed(1) + '%"></i><b>' + (c.p * 100).toFixed(1) + "%</b></div>";
    }).join("") + (chosenIn ? "" : '<p>Sampled outside the top 5: <code>' + escapeHtml(show(t.text)) + "</code></p>");
  }
  function escapeHtml(s) { return s.replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  doc.addEventListener("mouseover", function (e) { var el = e.target.closest(".pgTok"); if (el) inspect(+el.dataset.i); });
  doc.addEventListener("click", function (e) { var el = e.target.closest(".pgTok"); if (el) inspect(+el.dataset.i); });

  function runComplete(cont) {
    if (current || !loadedRepo) return;
    var id = ++genId, pane = cp, caret = document.createElement("span");
    caret.className = "pgCaret";
    if (!cont) {
      doc.innerHTML = "";
      toks = [];
      var pr = document.createElement("span");
      pr.className = "pgPrompt";
      pr.textContent = prompt.value;
      doc.appendChild(pr);
      inspector.innerHTML = "<span>Hover a generated token to see what else the model considered.</span>";
    }
    doc.appendChild(caret);
    current = {
      id: id,
      onPrefill: function (m) { status("Reading the prompt: " + m.done + " of " + m.total + " tokens"); },
      onStart: function (m) { status(m.promptTokens ? "Prompt: " + m.promptTokens + " tokens in " + (m.prefillMs / 1000).toFixed(1) + " s" : ""); },
      onToken: function (m) {
        if (m.stop) {
          var end = document.createElement("span");
          end.className = "pgEnd";
          end.textContent = "end of text";
          doc.insertBefore(end, caret);
          return;
        }
        var el = document.createElement("span");
        el.className = "pgTok";
        el.dataset.i = toks.length;
        el.textContent = m.text;
        doc.insertBefore(el, caret);
        toks.push({ id: m.token, text: m.text, top: m.top, el: el });
        setStats(pane, m);
      },
      onDone: function (m) {
        caret.remove();
        setStats(pane, m.stats);
        if (m.reason === "stopped") status("Stopped.");
        else if (m.reason === "context") status("The context is full.");
        else if (m.reason !== "error") status("");
        $(".pgContinue", cp).hidden = false;
      }
    };
    ensureWorker().postMessage({ type: "generate", id: id, mode: "complete", prompt: prompt.value, bos: $("[name=bos]", cp).checked,
                                 continue: !!cont, params: params(cp) });
    refresh();
  }
  $(".pgGo", cp).addEventListener("click", function () { runComplete(false); });
  $(".pgContinue", cp).addEventListener("click", function () { runComplete(true); });
  prompt.addEventListener("keydown", function (e) { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runComplete(false); } });

  // ---------------------------------------------------------------- chat
  var ch = panes.chat, log = $(".pgLog", ch), input = $("[name=message]", ch);
  var chatFresh = true;
  function bubble(role, text) {
    var b = document.createElement("div");
    b.className = "pgMsg " + role;
    b.innerHTML = '<span class="who">' + (role === "user" ? "You" : "JOSIE") + '</span><div class="txt"></div>';
    $(".txt", b).textContent = text || "";
    log.appendChild(b);
    log.scrollTop = log.scrollHeight;
    var empty = $(".pgEmpty", ch);
    if (empty) empty.hidden = true;
    return b;
  }
  function send(text) {
    text = (text || "").trim();
    if (!text || current || !loadedRepo) return;
    bubble("user", text);
    input.value = "";
    var b = bubble("assistant", ""), txt = $(".txt", b), id = ++genId, acc = "";
    b.classList.add("typing");
    current = {
      id: id,
      onPrefill: function (m) { status("Reading the conversation: " + m.done + " of " + m.total + " tokens"); },
      onStart: function () { status(""); },
      onToken: function (m) {
        if (m.stop) return;
        acc += m.text;
        txt.textContent = acc.replace(/^\s+/, "");
        log.scrollTop = log.scrollHeight;
        setStats(ch, m);
      },
      onDone: function (m) {
        b.classList.remove("typing");
        if (!acc.trim()) txt.textContent = m.reason === "stopped" ? "(stopped)" : "(no reply)";
        setStats(ch, m.stats);
        if (m.reason === "stopped") status("Stopped.");
        else if (m.reason === "context") status("The conversation fills the 4,096-token context. Start a new chat.");
      }
    };
    ensureWorker().postMessage({ type: "generate", id: id, mode: "chat", text: text, reset: chatFresh,
                                 system: $("[name=system]", ch).value.trim(), params: params(ch) });
    chatFresh = false;
    refresh();
  }
  $(".pgSend", ch).addEventListener("click", function () { send(input.value); });
  input.addEventListener("keydown", function (e) { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input.value); } });
  $$(".pgEx", ch).forEach(function (b) { b.addEventListener("click", function () { send(b.getAttribute("data-text")); }); });
  $(".pgNew", ch).addEventListener("click", function () {
    if (current) return;
    $$(".pgMsg", log).forEach(function (m) { m.remove(); });
    var empty = $(".pgEmpty", ch);
    if (empty) empty.hidden = false;
    chatFresh = true;
    setStats(ch, { tps: 0, context: 0, cache: 0 });
  });
  $("[name=system]", ch).addEventListener("change", function () { chatFresh = true; });

  $$(".pgStop").forEach(function (b) { b.addEventListener("click", function () { if (worker && current) worker.postMessage({ type: "stop" }); }); });

  // ---------------------------------------------------------------- availability and sizes, once the section is near
  var looked = false;
  function lookUp() {
    if (looked || !window.fetch) return;
    looked = true;
    Object.keys(REPOS).forEach(function (name) {
      fetch(HFAPI + REPOS[name] + "?blobs=true").then(function (r) { return r.ok ? r.json() : null; }).then(function (j) {
        var btn = $('.pgModel[data-model="' + name + '"]');
        if (!j || !j.sha) {
          if (btn) { btn.disabled = true; btn.title = "Not on Hugging Face yet"; }
          return;
        }
        (j.siblings || []).forEach(function (s) { if (s.rfilename === "model.safetensors" && s.size) SIZES[REPOS[name]] = s.size; });
        if (btn && btn.disabled) { btn.disabled = false; btn.title = ""; var soon = btn.querySelector("small"); if (soon) soon.remove(); }
        refresh();
      }).catch(function () { /* offline: keep the defaults */ });
    });
  }
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(function (es) { if (es[0].isIntersecting) lookUp(); }, { rootMargin: "400px" }).observe(root);
  } else lookUp();
  if (typeof Worker === "undefined") {
    status("This browser cannot run the model (no Web Workers).", true);
  }
  refresh();
})();
