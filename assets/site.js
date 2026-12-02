// Omoikane-50M-A27M project page: scroll edge, reveal on scroll, code tabs, copy buttons. No dependencies.
(function () {
  var root = document.documentElement;
  root.classList.remove("no-js");
  root.classList.add("js");

  // glass edge once the page has scrolled
  function updateEdge() { root.classList.toggle("has-scrolled", window.scrollY > 18); }
  updateEdge();
  window.addEventListener("scroll", updateEdge, { passive: true });

  // reveal on scroll, staggered inside grids
  var revealed = document.querySelectorAll("[data-reveal]");
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce || !("IntersectionObserver" in window)) {
    revealed.forEach(function (el) { el.classList.add("is-revealed"); });
  } else {
    document.querySelectorAll(".modelCards, .depthGrid, .figureGrid").forEach(function (grid) {
      Array.prototype.forEach.call(grid.children, function (child, i) { child.style.setProperty("--reveal-index", i); });
    });
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-revealed");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.08 });
    revealed.forEach(function (el) { observer.observe(el); });
  }

  // tabs (usage snippets)
  document.querySelectorAll("[role=tablist]").forEach(function (list) {
    var tabs = list.querySelectorAll("[role=tab]");
    function select(tab) {
      tabs.forEach(function (t) {
        var on = t === tab;
        t.setAttribute("aria-selected", on ? "true" : "false");
        t.tabIndex = on ? 0 : -1;
        document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
      });
    }
    tabs.forEach(function (tab, i) {
      tab.addEventListener("click", function () { select(tab); });
      tab.addEventListener("keydown", function (e) {
        var d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (!d) return;
        var next = tabs[(i + d + tabs.length) % tabs.length];
        select(next);
        next.focus();
      });
    });
  });

  // technical report: the links stay "coming soon" until the PDF named in <html data-report> is on the server
  var reportUrl = root.getAttribute("data-report");
  if (reportUrl && location.protocol !== "file:" && window.fetch) {
    fetch(reportUrl, { method: "HEAD", cache: "no-store" }).then(function (res) {
      var type = res.headers.get("content-type") || "";
      if (!res.ok || type.indexOf("pdf") === -1) return;
      root.classList.add("reportReady");
      document.querySelectorAll("[data-report-link]").forEach(function (a) {
        a.href = reportUrl;
        a.removeAttribute("aria-disabled");
        if (a.getAttribute("data-report-link") === "download") a.setAttribute("download", reportUrl.split("/").pop());
      });
    }).catch(function () {});
  }

  // copy buttons: data-copy points at the element whose text is copied
  document.querySelectorAll("[data-copy]").forEach(function (button) {
    var label = button.querySelector("span");
    var original = label ? label.textContent : "";
    button.addEventListener("click", function () {
      var target = button.getAttribute("data-copy");
      var el = target === "active-tab"
        ? document.querySelector(".codePanel pre:not([hidden])")
        : document.getElementById(target);
      if (!el || !navigator.clipboard) return;
      navigator.clipboard.writeText(el.textContent.trim()).then(function () {
        if (label) {
          label.textContent = "Copied";
          setTimeout(function () { label.textContent = original; }, 1600);
        }
      });
    });
  });
})();
