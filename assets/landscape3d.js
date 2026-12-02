// Interactive 3D loss landscape for the hero.
// Data: assets/data/landscapes.json, exported from runs/landscape/{base,base-4k,instruct}/landscape.json: for each
// phase the next-token loss measured on a 25 x 25 grid of the plane spanned by the two directions the saved weight
// snapshots moved most, and the snapshots projected onto that plane. Drawn like the Blender render of the paper:
// log10 loss, smoothed by bicubic interpolation, viridis colours (dark = low), contour lines evenly spaced in log loss,
// direction 1 drawn 1.35x wider, relief 0.42 x the widest extent. Plain WebGL 1, no dependencies; if WebGL or the
// data are missing, the static render stays in place.
(function () {
  "use strict";
  var hero = document.querySelector(".heroImage");
  var canvas = hero && hero.querySelector(".heroCanvas");
  if (!canvas || !window.fetch) return;
  var gl = canvas.getContext("webgl", { antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: false });
  if (!gl) return;
  var DERIV = !!gl.getExtension("OES_standard_derivatives");
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  var UP = 4, XSTRETCH = 1.35, ZFRAC = 0.42, ZS = 2 * ZFRAC;
  var VIRIDIS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
  var DEF = { az: -92, el: 55, dist: 3.1 * 0.94 };   // the render's camera: elevation 55, azimuth -92 degrees
  var PHASES = ["Base", "Base-4K", "Instruct"];

  // ---------------------------------------------------------------- small math
  function rgb(hex) { return [parseInt(hex.slice(1, 3), 16) / 255, parseInt(hex.slice(3, 5), 16) / 255, parseInt(hex.slice(5, 7), 16) / 255]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }
  function lookAt(eye, at, up) {
    var z = norm(sub(eye, at)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
  }
  function mul(a, b) {
    var o = new Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  }
  function cr(p0, p1, p2, p3, t) {
    var t2 = t * t, t3 = t2 * t;
    return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
  }
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function fmtLoss(x) { return x >= 10 ? x.toFixed(1) : x.toFixed(x >= 1 ? 3 : 4); }
  function fmtInt(x) { return Math.round(x).toLocaleString("en-US"); }

  // ---------------------------------------------------------------- one phase's surface
  function build(name, d) {
    var nA = d.a.length, nB = d.b.length, N = (nA - 1) * UP + 1, M = (nB - 1) * UP + 1;
    var G = d.loss.map(function (row) { return row.map(function (x) { return Math.log10(x); }); });
    var lo = Infinity, hi = -Infinity;
    G.forEach(function (row) { row.forEach(function (x) { lo = Math.min(lo, x); hi = Math.max(hi, x); }); });
    // bicubic (Catmull-Rom) upsampling of log10 loss, rows (over a) then columns (over b), clipped to the measured range
    var R = G.map(function (row) {
      var out = new Float64Array(N);
      for (var q = 0; q < N; q++) {
        var u = q / UP, j = Math.min(Math.floor(u), nA - 2), t = u - j;
        out[q] = cr(row[Math.max(j - 1, 0)], row[j], row[j + 1], row[Math.min(j + 2, nA - 1)], t);
      }
      return out;
    });
    var Hn = new Float32Array(N * M);
    for (var p = 0; p < M; p++) {
      var v = p / UP, i = Math.min(Math.floor(v), nB - 2), s = v - i;
      for (var q2 = 0; q2 < N; q2++) {
        var val = cr(R[Math.max(i - 1, 0)][q2], R[i][q2], R[i + 1][q2], R[Math.min(i + 2, nB - 1)][q2], s);
        Hn[p * N + q2] = (Math.min(hi, Math.max(lo, val)) - lo) / (hi - lo);
      }
    }
    var A0 = d.a[0], A1 = d.a[nA - 1], B0 = d.b[0], B1 = d.b[nB - 1];
    var X0 = A0 * XSTRETCH, X1 = A1 * XSTRETCH;
    var span = Math.max(X1 - X0, B1 - B0), cx = (X0 + X1) / 2, cy = (B0 + B1) / 2, k = 2 / span;
    function wx(a) { return (a * XSTRETCH - cx) * k; }
    function wy(b) { return (b - cy) * k; }
    function hAt(x, y) {   // bilinear lookup of the normalised height at world x, y (null outside the grid)
      var a = (x / k + cx) / XSTRETCH, b = y / k + cy;
      var fq = (a - A0) / (A1 - A0) * (N - 1), fp = (b - B0) / (B1 - B0) * (M - 1);
      if (fq < 0 || fp < 0 || fq > N - 1 || fp > M - 1) return null;
      var q0 = Math.min(Math.floor(fq), N - 2), p0 = Math.min(Math.floor(fp), M - 2), tq = fq - q0, tp = fp - p0;
      var h00 = Hn[p0 * N + q0], h01 = Hn[p0 * N + q0 + 1], h10 = Hn[(p0 + 1) * N + q0], h11 = Hn[(p0 + 1) * N + q0 + 1];
      return (h00 * (1 - tq) + h01 * tq) * (1 - tp) + (h10 * (1 - tq) + h11 * tq) * tp;
    }
    var pos = function (p, q) { return [wx(A0 + (A1 - A0) * q / (N - 1)), wy(B0 + (B1 - B0) * p / (M - 1)), ZS * Hn[p * N + q]]; };
    var data = new Float32Array(N * M * 7);
    for (p = 0; p < M; p++) for (var q = 0; q < N; q++) {
      var P = pos(p, q);
      var dx = sub(pos(p, Math.min(q + 1, N - 1)), pos(p, Math.max(q - 1, 0)));
      var dy = sub(pos(Math.min(p + 1, M - 1), q), pos(Math.max(p - 1, 0), q));
      var n = norm(cross(dx, dy));
      if (n[2] < 0) n = [-n[0], -n[1], -n[2]];
      var o = (p * N + q) * 7;
      data[o] = P[0]; data[o + 1] = P[1]; data[o + 2] = P[2];
      data[o + 3] = n[0]; data[o + 4] = n[1]; data[o + 5] = n[2]; data[o + 6] = Hn[p * N + q];
    }
    var vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    // training path: the snapshots projected onto the plane, laid on the smoothed surface
    var path = d.path.map(function (pt) {
      var x = wx(pt[0]), y = wy(pt[1]), h = hAt(x, y);
      return { x: x, y: y, z: ZS * (h == null ? (Math.log10(pt[4]) - lo) / (hi - lo) : h) + 0.014, step: pt[2], loss: pt[3], plane: pt[4] };
    });
    return { name: name, d: d, N: N, M: M, vbo: vbo, lo: lo, hi: hi, hAt: hAt, path: path, k: k, cx: cx, cy: cy };
  }

  // ---------------------------------------------------------------- shaders
  function shader(type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(vs, fs, attrs) {
    var p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fs));
    attrs.forEach(function (a, i) { gl.bindAttribLocation(p, i, a); });
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    var u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < n; i++) { var info = gl.getActiveUniform(p, i), nm = info.name.replace(/\[0\]$/, ""); u[nm] = gl.getUniformLocation(p, info.name); }
    return { p: p, u: u };
  }
  var SURF_VS = [
    "attribute vec3 aPosA; attribute vec3 aNorA; attribute float aHA;",
    "attribute vec3 aPosB; attribute vec3 aNorB; attribute float aHB;",
    "uniform mat4 uMVP; uniform float uMix;",
    "varying vec3 vN; varying float vH; varying vec3 vP;",
    "void main() {",
    "  vec3 p = mix(aPosA, aPosB, uMix);",
    "  vN = mix(aNorA, aNorB, uMix); vH = mix(aHA, aHB, uMix); vP = p;",
    "  gl_Position = uMVP * vec4(p, 1.0);",
    "}"].join("\n");
  var SURF_FS = [
    DERIV ? "#extension GL_OES_standard_derivatives : enable" : "",
    "precision highp float;",
    "varying vec3 vN; varying float vH; varying vec3 vP;",
    "uniform vec3 uEye; uniform vec3 uRamp[10]; uniform float uFade;",
    "vec3 viridis(float t) {",
    "  t = clamp(t, 0.0, 1.0) * 9.0; vec3 c = uRamp[0];",
    "  for (int k = 0; k < 9; k++) { if (t >= float(k)) c = mix(uRamp[k], uRamp[k + 1], clamp(t - float(k), 0.0, 1.0)); }",
    "  return c;",
    "}",
    "void main() {",
    "  vec3 n = normalize(vN); if (!gl_FrontFacing) n = -n;",
    "  vec3 V = normalize(uEye - vP);",
    "  vec3 L1 = normalize(vec3(-0.55, -0.45, 0.75));",   // warm key from the upper left
    "  vec3 L2 = normalize(vec3(0.7, 0.35, 0.45));",      // cool fill from the other side
    "  float d1 = max(dot(n, L1), 0.0), d2 = max(dot(n, L2), 0.0);",
    "  float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);",
    "  float sp = pow(max(dot(n, normalize(L1 + V)), 0.0), 48.0);",
    "  vec3 base = viridis(vH);",
    "  vec3 col = base * (0.30 + 0.82 * d1 * vec3(1.0, 0.96, 0.9) + 0.28 * d2 * vec3(0.81, 0.88, 1.0))",
    "           + rim * 0.16 * vec3(0.74, 0.83, 1.0) + sp * 0.14;",
    "  float t = vH * 24.0, f = fract(t);",
    DERIV ? "  float w = fwidth(t); float line = 1.0 - smoothstep(0.0, 1.3 * w, min(f, 1.0 - f));"
          : "  float line = step(f, 0.045);",
    "  line *= step(0.03, vH);",
    "  col = mix(col, vec3(0.93, 0.95, 1.0), line * 0.34);",
    "  gl_FragColor = vec4(col * uFade, uFade);",
    "}"].join("\n");
  var LINE_VS = [
    "attribute vec3 aP; attribute vec3 aQ; attribute float aSide;",
    "uniform mat4 uMVP; uniform vec2 uRes; uniform float uWidth;",
    "void main() {",
    "  vec4 a = uMVP * vec4(aP, 1.0), b = uMVP * vec4(aQ, 1.0);",
    "  vec2 sa = a.xy / a.w * uRes, sb = b.xy / b.w * uRes;",
    "  vec2 d = normalize(sb - sa + vec2(1e-6, 0.0)); vec2 nrm = vec2(-d.y, d.x);",
    "  a.xy += nrm * aSide * uWidth / uRes * a.w;",
    "  gl_Position = a;",
    "}"].join("\n");
  var FLAT_FS = "precision mediump float; uniform vec4 uColor; void main() { gl_FragColor = vec4(uColor.rgb * uColor.a, uColor.a); }";
  var DOT_VS = [
    "attribute vec3 aP; attribute float aSize; attribute vec3 aC;",
    "uniform mat4 uMVP; uniform float uDpr; varying vec3 vC;",
    "void main() { gl_Position = uMVP * vec4(aP, 1.0); gl_PointSize = aSize * uDpr; vC = aC; }"].join("\n");
  var DOT_FS = [
    "precision mediump float; varying vec3 vC; uniform float uAlpha;",
    "void main() {",
    "  vec2 c = gl_PointCoord * 2.0 - 1.0; float r = dot(c, c); if (r > 1.0) discard;",
    "  float edge = smoothstep(1.0, 0.7, r); vec3 col = mix(vec3(0.08), vC, smoothstep(0.98, 0.62, r));",
    "  gl_FragColor = vec4(col * edge * uAlpha, edge * uAlpha);",
    "}"].join("\n");

  var surf, line, dots;
  try {
    surf = program(SURF_VS, SURF_FS, ["aPosA", "aNorA", "aHA", "aPosB", "aNorB", "aHB"]);
    line = program(LINE_VS, FLAT_FS, ["aP", "aQ", "aSide"]);
    dots = program(DOT_VS, DOT_FS, ["aP", "aSize", "aC"]);
  } catch (e) { return; }

  // ---------------------------------------------------------------- state
  var phases = {}, cur = null, from = null, mix = 1, morphT0 = 0, MORPH_MS = 1100;
  var ibo = null, nIdx = 0, gridN = 0, gridM = 0;
  var cam = { az: DEF.az, el: DEF.el, dist: DEF.dist, baseAz: DEF.az, baseEl: DEF.el };
  var showPath = true, pathAlpha = 1, t0 = performance.now(), lastInput = -1e9, swayT = 0;
  var vel = { az: 0, el: 0 }, dragging = false, pointers = {}, pinch0 = 0, dist0 = 0, hover = null;
  var running = false, visible = true, raf = 0, dpr = 1, W = 1, H = 1, mvp = null, eye = [0, 0, 0], fovy = 0.5;
  var lineBuf = gl.createBuffer(), dotBuf = gl.createBuffer(), lineCount = 0, dotCount = 0;

  function indices(N, M) {
    var idx = new Uint16Array((N - 1) * (M - 1) * 6), o = 0;
    for (var p = 0; p < M - 1; p++) for (var q = 0; q < N - 1; q++) {
      var a = p * N + q, b = a + 1, c = a + N, d = c + 1;
      idx[o++] = a; idx[o++] = b; idx[o++] = c; idx[o++] = b; idx[o++] = d; idx[o++] = c;
    }
    ibo = ibo || gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    nIdx = idx.length; gridN = N; gridM = M;
  }

  function pathBuffers(ph) {
    var P = ph.path, L = [], D = [];
    for (var i = 0; i < P.length - 1; i++) {
      var a = [P[i].x, P[i].y, P[i].z], b = [P[i + 1].x, P[i + 1].y, P[i + 1].z];
      [[a, b, 1], [a, b, -1], [b, a, -1], [a, b, -1], [b, a, 1], [b, a, -1]].forEach(function (v) {
        L.push(v[0][0], v[0][1], v[0][2], v[1][0], v[1][1], v[1][2], v[2]);
      });
    }
    P.forEach(function (pt, i) {
      var first = i === 0, last = i === P.length - 1;
      var c = first ? [1, 1, 1] : last ? [1, 0.37, 0.12] : [1, 0.55, 0.3];
      D.push(pt.x, pt.y, pt.z, first || last ? 11 : 6, c[0], c[1], c[2]);
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(L), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, dotBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(D), gl.STATIC_DRAW);
    lineCount = L.length / 7; dotCount = D.length / 7;
  }

  // ---------------------------------------------------------------- UI
  var ui = document.createElement("div");
  ui.className = "heroUI";
  ui.innerHTML =
    '<div class="heroRead"><b class="heroPhaseTitle"></b><span class="heroHover"></span></div>' +
    '<div class="heroScale"><span class="lo"></span><i></i><span class="hi"></span><small>next-token loss, log scale</small></div>' +
    '<div class="heroCtl" role="group" aria-label="Loss landscape controls">' +
    PHASES.map(function (p) { return '<button type="button" data-phase="' + p + '">' + p + "</button>"; }).join("") +
    '<button type="button" class="heroPathBtn" aria-pressed="true">Path</button>' +
    '<button type="button" class="heroResetBtn" aria-label="Reset the view">↺</button></div>';
  hero.appendChild(ui);
  var titleEl = ui.querySelector(".heroPhaseTitle"), hoverEl = ui.querySelector(".heroHover");
  var HINT = window.matchMedia("(pointer: coarse)").matches
    ? "Swipe sideways to turn · pinch to zoom"
    : "Drag to turn · ⌘ or Ctrl + scroll to zoom · double-click to reset";

  function setHover(text) { hoverEl.textContent = text || defaultLine(); }
  function defaultLine() {
    if (!cur) return HINT;
    return "Plane of the two directions the weights moved most: " + Math.round(cur.d.plane_share * 100) + "% of the movement · " + HINT;
  }
  function updateLegend() {
    var title = cur.d.title.split(": ");
    titleEl.textContent = cur.name + " · " + (title[1] || title[0]);
    ui.querySelector(".heroScale .lo").textContent = fmtLoss(Math.pow(10, cur.lo));
    ui.querySelector(".heroScale .hi").textContent = fmtLoss(Math.pow(10, cur.hi));
    ui.querySelectorAll("[data-phase]").forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-phase") === cur.name ? "true" : "false"); });
    setHover();
  }
  ui.querySelectorAll("[data-phase]").forEach(function (b) {
    b.addEventListener("click", function () { select(b.getAttribute("data-phase")); });
  });
  ui.querySelector(".heroPathBtn").addEventListener("click", function (e) {
    showPath = !showPath;
    e.currentTarget.setAttribute("aria-pressed", showPath ? "true" : "false");
    kick();
  });
  ui.querySelector(".heroResetBtn").addEventListener("click", reset);

  function select(name) {
    var ph = phases[name];
    if (!ph || ph === cur) return;
    from = cur || ph;
    cur = ph;
    mix = from === cur ? 1 : 0;
    morphT0 = performance.now();
    pathAlpha = 0;
    pathBuffers(cur);
    updateLegend();
    hover = null;
    kick();
  }
  function reset() {
    cam.baseAz = DEF.az; cam.baseEl = DEF.el; cam.dist = DEF.dist; vel.az = vel.el = 0;
    swayT = 0; lastInput = -1e9;
    kick();
  }

  // ---------------------------------------------------------------- camera and input
  function updateCamera(now) {
    var idle = now - lastInput > 5000 && !dragging && !reduce;
    if (!dragging) {
      cam.baseAz += vel.az; cam.baseEl += vel.el;
      vel.az *= 0.9; vel.el *= 0.9;
      if (Math.abs(vel.az) < 0.01) vel.az = 0;
      if (Math.abs(vel.el) < 0.01) vel.el = 0;
    }
    cam.baseEl = Math.max(12, Math.min(86, cam.baseEl));
    if (idle) swayT += 1 / 60;
    cam.az = cam.baseAz + 9 * Math.sin(swayT * 0.22);
    cam.el = Math.max(12, Math.min(86, cam.baseEl + 2.5 * Math.sin(swayT * 0.15)));
    var az = cam.az * Math.PI / 180, el = cam.el * Math.PI / 180;
    var tgt = [0, 0, ZS * 0.42];
    eye = [tgt[0] + cam.dist * Math.cos(el) * Math.cos(az), tgt[1] + cam.dist * Math.cos(el) * Math.sin(az), tgt[2] + cam.dist * Math.sin(el)];
    var aspect = W / H;
    var vNeed = 28.4 * Math.PI / 180, hNeed = 48.5 * Math.PI / 180;
    fovy = Math.max(vNeed, 2 * Math.atan(Math.tan(hNeed / 2) / aspect));
    mvp = mul(perspective(fovy, aspect, 0.05, 50), lookAt(eye, tgt, [0, 0, 1]));
    return idle || vel.az !== 0 || vel.el !== 0;
  }
  function input() { lastInput = performance.now(); swayT = 0; }

  canvas.addEventListener("pointerdown", function (e) {
    pointers[e.pointerId] = { x: e.clientX, y: e.clientY, t: performance.now() };
    var ids = Object.keys(pointers);
    if (ids.length === 2) {
      var p = ids.map(function (id) { return pointers[id]; });
      pinch0 = Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y); dist0 = cam.dist;
    }
    dragging = true; vel.az = vel.el = 0; input();
    canvas.setPointerCapture(e.pointerId);
    hero.classList.add("grabbing");
    kick();
  });
  canvas.addEventListener("pointermove", function (e) {
    var pt = pointers[e.pointerId];
    if (!pt) { pick(e); return; }
    var ids = Object.keys(pointers);
    if (ids.length === 2) {
      pt.x = e.clientX; pt.y = e.clientY;
      var p = ids.map(function (id) { return pointers[id]; });
      var d = Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y);
      if (pinch0 > 0) cam.dist = Math.max(1.4, Math.min(6, dist0 * pinch0 / d));
    } else {
      var dx = e.clientX - pt.x, dy = e.clientY - pt.y, now = performance.now(), dt = Math.max(8, now - (pt.t || now - 16));
      pt.x = e.clientX; pt.y = e.clientY; pt.t = now;
      cam.baseAz -= dx * 0.28; cam.baseEl += dy * 0.22;
      // release velocity in degrees per frame, capped so that a flick turns the surface, not spins it
      vel.az = Math.max(-2.5, Math.min(2.5, -dx * 0.28 * 16 / dt));
      vel.el = Math.max(-1.5, Math.min(1.5, dy * 0.22 * 16 / dt));
    }
    input(); kick();
  });
  function up(e) {
    delete pointers[e.pointerId];
    if (Object.keys(pointers).length === 0) { dragging = false; hero.classList.remove("grabbing"); }
    pinch0 = 0; input(); kick();
  }
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", function () { if (!dragging && hover) { hover = null; setHover(); kick(); } });
  canvas.addEventListener("dblclick", reset);
  canvas.addEventListener("wheel", function (e) {
    if (!(e.ctrlKey || e.metaKey)) return;     // plain scrolling keeps scrolling the page
    e.preventDefault();
    cam.dist = Math.max(1.4, Math.min(6, cam.dist * Math.exp(e.deltaY * 0.01)));
    input(); kick();
  }, { passive: false });
  canvas.addEventListener("keydown", function (e) {
    var k = e.key, used = true;
    if (k === "ArrowLeft") cam.baseAz += 6;
    else if (k === "ArrowRight") cam.baseAz -= 6;
    else if (k === "ArrowUp") cam.baseEl += 4;
    else if (k === "ArrowDown") cam.baseEl -= 4;
    else if (k === "+" || k === "=") cam.dist = Math.max(1.4, cam.dist * 0.9);
    else if (k === "-") cam.dist = Math.min(6, cam.dist * 1.1);
    else if (k === "0" || k === "Home") reset();
    else used = false;
    if (used) { e.preventDefault(); input(); kick(); }
  });

  // hover: nearest snapshot on screen, else the surface under the cursor (ray marched against the height field)
  function project(p) {
    var m = mvp, x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    var w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    return [(x / w * 0.5 + 0.5) * W, (1 - (y / w * 0.5 + 0.5)) * H, w];
  }
  function pick(e) {
    if (!cur || mix < 1 || !mvp) return;
    var r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    var best = null, bd = 14;
    if (showPath) cur.path.forEach(function (pt) {
      var s = project([pt.x, pt.y, pt.z]);
      var d = Math.hypot(s[0] - mx, s[1] - my);
      if (s[2] > 0 && d < bd) { bd = d; best = pt; }
    });
    if (best) {
      hover = best;
      setHover("Snapshot at step " + fmtInt(best.step) + ": its own loss " + fmtLoss(best.loss) +
        ", the plane's loss where it projects " + fmtLoss(best.plane));
      kick();
      return;
    }
    hover = null;
    var tgt = [0, 0, ZS * 0.42], f = norm(sub(tgt, eye)), rt = norm(cross(f, [0, 0, 1])), u = cross(rt, f);
    var aspect = W / H, th = Math.tan(fovy / 2), nx = (mx / W) * 2 - 1, ny = 1 - (my / H) * 2;
    var dir = norm([f[0] + rt[0] * nx * th * aspect + u[0] * ny * th, f[1] + rt[1] * nx * th * aspect + u[1] * ny * th, f[2] + rt[2] * nx * th * aspect + u[2] * ny * th]);
    var prevAbove = true, hit = null;
    for (var t = 0.2; t < 12; t += 0.01) {
      var x = eye[0] + dir[0] * t, y = eye[1] + dir[1] * t, z = eye[2] + dir[2] * t;
      var h = cur.hAt(x, y);
      if (h == null) { prevAbove = true; continue; }
      if (z <= ZS * h) { hit = [x, y, h]; break; }
      prevAbove = true;
    }
    if (!hit || !prevAbove) { setHover(); return; }
    var a = (hit[0] / cur.k + cur.cx) / XSTRETCH, b = hit[1] / cur.k + cur.cy;
    var loss = Math.pow(10, cur.lo + hit[2] * (cur.hi - cur.lo));
    setHover("Loss " + fmtLoss(loss) + " at " + fmtInt(a) + " along direction 1, " + fmtInt(b) +
      " along direction 2 (L2 distance from the phase's start; smoothed between the 25 × 25 measured points)");
  }

  // ---------------------------------------------------------------- draw
  var RAMP = [].concat.apply([], VIRIDIS.map(rgb));
  function bindSurface(ph, slot) {
    var base = slot * 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, ph.vbo);
    gl.enableVertexAttribArray(base); gl.vertexAttribPointer(base, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(base + 1); gl.vertexAttribPointer(base + 1, 3, gl.FLOAT, false, 28, 12);
    gl.enableVertexAttribArray(base + 2); gl.vertexAttribPointer(base + 2, 1, gl.FLOAT, false, 28, 24);
  }
  function disableAll() { for (var i = 0; i < 6; i++) gl.disableVertexAttribArray(i); }
  function draw(now) {
    var moving = updateCamera(now);
    if (mix < 1) { mix = Math.min(1, (now - morphT0) / MORPH_MS); if (mix >= 1) from = cur; }
    var e = ease(mix);
    var wantPath = showPath && mix >= 1 ? 1 : 0;
    pathAlpha += (wantPath - pathAlpha) * 0.14;
    if (Math.abs(wantPath - pathAlpha) < 0.01) pathAlpha = wantPath;

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.BLEND);

    disableAll();
    gl.useProgram(surf.p);
    bindSurface(from, 0);
    bindSurface(cur, 1);
    gl.uniformMatrix4fv(surf.u.uMVP, false, mvp);
    gl.uniform1f(surf.u.uMix, e);
    gl.uniform3fv(surf.u.uEye, eye);
    gl.uniform3fv(surf.u.uRamp, RAMP);
    gl.uniform1f(surf.u.uFade, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.drawElements(gl.TRIANGLES, nIdx, gl.UNSIGNED_SHORT, 0);

    if (pathAlpha > 0.01) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      disableAll();
      gl.useProgram(line.p);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
      gl.uniformMatrix4fv(line.u.uMVP, false, mvp);
      gl.uniform2f(line.u.uRes, canvas.width, canvas.height);
      gl.uniform1f(line.u.uWidth, 2.6 * dpr);
      // hidden parts of the path, faint, then the visible parts
      gl.depthFunc(gl.GREATER);
      gl.uniform4f(line.u.uColor, 1, 0.37, 0.12, 0.22 * pathAlpha);
      gl.drawArrays(gl.TRIANGLES, 0, lineCount);
      gl.depthFunc(gl.LEQUAL);
      gl.uniform4f(line.u.uColor, 1, 0.37, 0.12, 0.95 * pathAlpha);
      gl.drawArrays(gl.TRIANGLES, 0, lineCount);

      disableAll();
      gl.useProgram(dots.p);
      gl.bindBuffer(gl.ARRAY_BUFFER, dotBuf);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 28, 16);
      gl.uniformMatrix4fv(dots.u.uMVP, false, mvp);
      gl.uniform1f(dots.u.uDpr, dpr * (hover ? 1 : 1));
      gl.depthFunc(gl.GREATER);
      gl.uniform1f(dots.u.uAlpha, 0.25 * pathAlpha);
      gl.drawArrays(gl.POINTS, 0, dotCount);
      gl.depthFunc(gl.LEQUAL);
      gl.uniform1f(dots.u.uAlpha, pathAlpha);
      gl.drawArrays(gl.POINTS, 0, dotCount);
      gl.depthMask(true);
    }
    return moving || mix < 1 || dragging || Math.abs(wantPath - pathAlpha) > 0;
  }

  function frame(now) {
    raf = 0;
    var again = draw(now);
    if (again && running) raf = requestAnimationFrame(frame);
  }
  function kick() { if (running && !raf) raf = requestAnimationFrame(frame); }
  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    var r = canvas.getBoundingClientRect();
    W = Math.max(1, r.width); H = Math.max(1, r.height);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    kick();
  }
  function setRunning() {
    var r = visible && !document.hidden;
    if (r === running) return;
    running = r;
    if (r) kick(); else if (raf) { cancelAnimationFrame(raf); raf = 0; }
  }

  // ---------------------------------------------------------------- boot
  fetch("assets/data/landscapes.json").then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (all) {
    PHASES.forEach(function (name) { if (all[name]) phases[name] = build(name, all[name]); });
    if (!phases.Base) return;
    indices(phases.Base.N, phases.Base.M);
    if (PHASES.some(function (n) { return phases[n] && (phases[n].N !== gridN || phases[n].M !== gridM); })) return;
    cur = from = phases.Base;
    pathBuffers(cur);
    updateLegend();
    canvas.tabIndex = 0;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Interactive 3D loss landscape of the Base phase; arrow keys turn it, plus and minus zoom, 0 resets.");
    resize();
    if ("ResizeObserver" in window) new ResizeObserver(resize).observe(canvas); else window.addEventListener("resize", resize);
    if ("IntersectionObserver" in window) new IntersectionObserver(function (es) { visible = es[0].isIntersecting; setRunning(); }).observe(hero);
    document.addEventListener("visibilitychange", setRunning);
    running = true;
    requestAnimationFrame(function (now) { draw(now); hero.classList.add("is3d"); kick(); });
  }).catch(function () { /* keep the static render */ });
})();
