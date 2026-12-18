"use strict";
// Visual effects layer: pixel-dissolve page transition, fade-in on page change and on scroll, number count-up, title
// decode, a reticle cursor over a pixel field that lights up under it, tilting tool cards and a soft light that follows the pointer on cards. Purely decorative: the site works the same
// without GSAP or with prefers-reduced-motion. Exposes window.FX = { wipe, enter, reduced }.
(function () {
  const RM = matchMedia("(prefers-reduced-motion: reduce)");
  const reduced = () => RM.matches;
  const G = window.gsap || null;
  if (G && window.ScrambleTextPlugin) G.registerPlugin(window.ScrambleTextPlugin);

  // pixel logo (lungs with one pink lesion pixel) + favicon
  const LOGO = [
    ".......++.......", ".......++.......", ".......++.......", "...##..++..##...", "..####+..+####..",
    ".####+....+####.", ".###+##..##+###.", "####+##..##+####", "#o##+##..##+####", "####+##..##+####",
    "#####+#..#+#####", "######....######", ".#####....#####.", "..###......###..",
  ];
  const COLORS = { "#": "#b4ff6b", "+": "#efffe0", o: "#ff4d7a" };
  let rects = "";
  LOGO.forEach((row, y) => [...row].forEach((ch, x) => { if (COLORS[ch]) rects += `<rect x="${x}" y="${y + 1}" width="1" height="1" fill="${COLORS[ch]}"${ch === "o" ? ' class="les"' : ""}/>`; }));
  document.querySelectorAll("svg.logo").forEach((el) => (el.innerHTML = rects));
  const fav = document.querySelector('link[rel="icon"]');
  if (fav) fav.href = "data:image/svg+xml," + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges"><rect width="16" height="16" fill="#080a07"/>${rects}</svg>`);

  // header height -> CSS (sticky offsets)
  const head = document.querySelector("header.top");
  const setHead = () => head && document.documentElement.style.setProperty("--head-h", head.offsetHeight + "px");
  setHead(); addEventListener("resize", setHead);
  if (head && "ResizeObserver" in window) new ResizeObserver(setHead).observe(head);

  // pixel dissolve between pages
  const wipeEl = document.getElementById("wipe");
  const wctx = wipeEl && wipeEl.getContext("2d");
  function wipe(swap) {
    if (!wctx || reduced()) { swap(); return Promise.resolve(); }
    return new Promise((resolve) => {
      const S = 40, w = innerWidth, h = innerHeight;
      wipeEl.width = w; wipeEl.height = h; wipeEl.style.display = "block";
      const c = Math.ceil(w / S), r = Math.ceil(h / S), n = c * r;
      const order = Array.from({ length: n }, (_, k) => [k, ((k % c) + ((k / c) | 0) * 0.6) / (c + r * 0.6) + Math.random() * 0.4])
        .sort((a, b) => a[1] - b[1]).map((a) => a[0]);
      let phase = 0, drawn = 0, t0 = performance.now();
      const step = (now) => {
        const p = Math.min(1, (now - t0) / (phase ? 300 : 220)), target = Math.floor(p * n);
        for (; drawn < target; drawn++) {
          const k = order[drawn], x = (k % c) * S, y = ((k / c) | 0) * S;
          if (phase) wctx.clearRect(x, y, S, S);
          else { wctx.fillStyle = Math.random() < 0.05 ? "#b4ff6b" : "#080a07"; wctx.fillRect(x, y, S, S); }
        }
        if (p < 1) return requestAnimationFrame(step);
        if (!phase) { try { swap(); } catch (e) { console.error(e); } phase = 1; drawn = 0; t0 = performance.now(); requestAnimationFrame(step); }
        else { wipeEl.style.display = "none"; resolve(); }
      };
      requestAnimationFrame(step);
    });
  }

  // fade-in of new content, count-up numbers, bar fills, title decode
  const ENTER = ".page-head > *, .toc, .kpis > *, .duo > *, .mods > *, .block, .split > *, .docs-layout > *, main section > .card, main section > div > .card, .limeband, .hero-copy";
  const FORMATS = { int: (v) => Math.round(v).toLocaleString("en-US"), pct2: (v) => (100 * v).toFixed(2) + "%", f3: (v) => v.toFixed(3), f2: (v) => v.toFixed(2) };
  function count(el) {
    const end = Number(el.dataset.count), f = FORMATS[el.dataset.fmt] || FORMATS.f3;
    if (!G || reduced() || !Number.isFinite(end)) { el.textContent = f(end); return; }
    const o = { v: 0 };
    G.to(o, { v: end, duration: 1.4, ease: "power2.out", onUpdate: () => (el.textContent = f(o.v)), onComplete: () => (el.textContent = f(end)) });
  }
  const seen = new Map();  // element -> callback, run once when it scrolls into view
  const io = "IntersectionObserver" in window ? new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    const fn = seen.get(e.target); seen.delete(e.target); io.unobserve(e.target); if (fn) fn();
  }), { rootMargin: "0px 0px -8% 0px" }) : null;
  const onSeen = (el, fn) => { if (!io) return fn(); seen.set(el, fn); io.observe(el); };
  function enter(section) {
    if (!section) return;
    const all = [...section.querySelectorAll(ENTER)].filter((el) => !el.dataset.fxIn);
    const top = all.filter((el) => !all.some((o) => o !== el && o.contains(el)));  // animate outermost only
    all.forEach((el) => (el.dataset.fxIn = "1"));
    section.querySelectorAll("[data-count]:not([data-counted])").forEach((el) => { el.dataset.counted = "1"; onSeen(el, () => count(el)); });
    section.querySelectorAll(".fill[data-w]:not([data-filled])").forEach((el) => { el.dataset.filled = "1"; onSeen(el, () => requestAnimationFrame(() => (el.style.width = el.dataset.w))); });
    if (!G || reduced()) return;
    section.querySelectorAll(".ph-k .word:not([data-scrambled])").forEach((el) => {
      el.dataset.scrambled = "1";
      if (window.ScrambleTextPlugin) G.to(el, { duration: 0.9, scrambleText: { text: el.textContent, chars: "█▓▒░/01", speed: 0.7 } });
    });
    section.querySelectorAll(".waffle:not([data-popped])").forEach((w) => {
      w.dataset.popped = "1"; const cells = w.querySelectorAll("i"); G.set(cells, { scale: 0 });
      onSeen(w, () => G.to(cells, { scale: 1, duration: 0.35, ease: "back.out(3)", stagger: { each: 0.012, from: "random" } }));
    });
    const vh = innerHeight, now = [], later = [];
    top.forEach((el) => (el.getBoundingClientRect().top < vh * 0.92 ? now : later).push(el));
    if (now.length) G.fromTo(now.slice(0, 40), { y: 14, autoAlpha: 0 }, { y: 0, autoAlpha: 1, duration: 0.55, ease: "power3.out", stagger: 0.04, clearProps: "transform,opacity,visibility" });
    later.forEach((el) => { G.set(el, { y: 26, autoAlpha: 0 }); onSeen(el, () => G.to(el, { y: 0, autoAlpha: 1, duration: 0.7, ease: "power3.out", clearProps: "transform,opacity,visibility" })); });
  }

  // soft light following the pointer on cards; tool cards tilt toward it
  document.addEventListener("pointermove", (e) => {
    const card = e.target.closest && e.target.closest(".card");
    if (card) { const r = card.getBoundingClientRect(); card.style.setProperty("--mx", `${e.clientX - r.left}px`); card.style.setProperty("--my", `${e.clientY - r.top}px`); }
    const mod = e.target.closest && e.target.closest(".mod");
    if (mod && !reduced()) {
      const r = mod.getBoundingClientRect(), px = (e.clientX - r.left) / r.width - 0.5, py = (e.clientY - r.top) / r.height - 0.5;
      mod.style.transform = `translateY(-4px) rotateX(${(-py * 10).toFixed(2)}deg) rotateY(${(px * 12).toFixed(2)}deg)`;
    }
  }, { passive: true });
  document.addEventListener("pointerout", (e) => { const mod = e.target.closest && e.target.closest(".mod"); if (mod && !mod.contains(e.relatedTarget)) mod.style.transform = ""; });

  const fine = matchMedia("(pointer: fine)").matches;
  // reticle cursor: a lagging square that grows over anything clickable
  const ret = document.getElementById("reticle");
  if (ret && fine && !reduced()) {
    ret.style.display = "block";
    let x = -100, y = -100, rx = -100, ry = -100;
    addEventListener("pointermove", (e) => {
      x = e.clientX; y = e.clientY;
      const t = e.target.closest && e.target.closest("a, button, select, input, label, summary, canvas, img.fig, .chip");
      ret.classList.toggle("big", !!t);
      ret.classList.toggle("soft", !t && !!(e.target.closest && e.target.closest(".card")));
    }, { passive: true });
    document.addEventListener("pointerdown", () => ret.classList.add("down"));
    document.addEventListener("pointerup", () => ret.classList.remove("down"));
    document.addEventListener("pointerleave", () => { x = y = -100; });
    (function loop() { rx += (x - rx) * 0.25; ry += (y - ry) * 0.25; ret.style.transform = `translate(${rx}px, ${ry}px)`; requestAnimationFrame(loop); })();
  }

  // pixel field (the original version): faint static tiles like a pixel-art sky, cells that light up in a 3x3 patch
  // under the cursor and fade slowly, and an occasional random twinkle. ~30 fps, paused when the tab is hidden.
  const field = document.getElementById("trail"), fctx = field && field.getContext("2d");
  if (fctx && !reduced()) {
    const CELL = 22, LIME = "180,255,107", active = new Set();
    let cols = 0, rows = 0, heat = null, base = null, dpr = 1, lastFrame = 0;
    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = innerWidth, H = innerHeight;
      field.width = W * dpr; field.height = H * dpr;
      cols = Math.ceil(W / CELL) + 1; rows = Math.ceil(H / CELL) + 1;
      heat = new Float32Array(cols * rows); active.clear();
      base = document.createElement("canvas"); base.width = field.width; base.height = field.height;
      const b = base.getContext("2d"); b.scale(dpr, dpr);
      for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
        const r = Math.random();
        if (r < 0.06) { b.fillStyle = `rgba(255,255,255,${0.012 + Math.random() * 0.03})`; b.fillRect(x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2); }
        else if (r < 0.068) { b.fillStyle = `rgba(${LIME},${0.03 + Math.random() * 0.05})`; b.fillRect(x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2); }
      }
      draw();
    };
    const draw = () => {
      fctx.setTransform(1, 0, 0, 1, 0, 0); fctx.clearRect(0, 0, field.width, field.height); fctx.drawImage(base, 0, 0);
      fctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      for (const i of active) { fctx.fillStyle = `rgba(${LIME},${Math.min(0.5, heat[i] * 0.42)})`; fctx.fillRect((i % cols) * CELL + 1, ((i / cols) | 0) * CELL + 1, CELL - 2, CELL - 2); }
    };
    const warm = (cx, cy, amount, radius) => {
      const gx = Math.floor(cx / CELL), gy = Math.floor(cy / CELL);
      for (let y = gy - radius; y <= gy + radius; y++) for (let x = gx - radius; x <= gx + radius; x++) {
        if (x < 0 || y < 0 || x >= cols || y >= rows) continue;
        const d = Math.hypot(x - gx, y - gy); if (d > radius) continue;
        const i = y * cols + x; heat[i] = Math.min(1, heat[i] + amount * (1 - d / (radius + 1)) * (0.6 + Math.random() * 0.4)); active.add(i);
      }
    };
    const loop = (now) => {
      requestAnimationFrame(loop);
      if (document.hidden || now - lastFrame < 33) return;
      lastFrame = now;
      if (Math.random() < 0.5) warm(Math.random() * innerWidth, Math.random() * innerHeight, 0.5, 0);
      for (const i of active) { heat[i] *= 0.93; if (heat[i] < 0.02) { heat[i] = 0; active.delete(i); } }
      draw();
    };
    resize();
    addEventListener("resize", () => { clearTimeout(resize.t); resize.t = setTimeout(resize, 150); });
    addEventListener("pointermove", (e) => { if (e.pointerType === "mouse") warm(e.clientX, e.clientY, 0.35, 1); }, { passive: true });
    requestAnimationFrame(loop);
  }

  // Pixel corruption on the visible page title: every 1-3 s a few letters break into glyph noise and
  // solid pixel cells (lime, sometimes the lesion pink), then snap back. Styles: .gx-* in style.css.
  const GLYPHS = "#%&@$*+=/<>?01";
  function chars(h1) {
    if (!h1._ch) {
      h1.setAttribute("aria-label", h1.innerText.replace(/\s+/g, " ").trim());
      const walk = document.createTreeWalker(h1, NodeFilter.SHOW_TEXT), nodes = [];
      while (walk.nextNode()) nodes.push(walk.currentNode);
      nodes.forEach((n) => {
        const f = document.createDocumentFragment();
        for (const c of n.textContent) {
          if (/\s/.test(c)) { f.append(c); continue; }
          const sp = document.createElement("span"); sp.className = "gx"; sp.textContent = c;
          sp.setAttribute("aria-hidden", "true"); sp.dataset.c = c; f.append(sp);
        }
        n.replaceWith(f);
      });
      h1._ch = [...h1.querySelectorAll(".gx")];
    }
    return h1._ch;
  }
  function corrupt(sp, hot) {
    const steps = 2 + (Math.random() * 3 | 0);
    let k = 0;
    (function tick() {
      sp.classList.remove("gx-g", "gx-b", "gx-h");
      if (k++ >= steps) { sp.textContent = sp.dataset.c; return; }
      if (Math.random() < .5) { sp.textContent = GLYPHS[Math.random() * GLYPHS.length | 0]; sp.classList.add("gx-g"); }
      else { sp.textContent = sp.dataset.c; sp.classList.add(hot ? "gx-h" : "gx-b"); }
      setTimeout(tick, 55 + Math.random() * 45);
    })();
  }
  (function glitch() {
    if (!reduced() && !document.hidden) document.querySelectorAll("h1").forEach((h1) => {
      if (!h1.offsetParent) return;  // title of a hidden page
      const cs = chars(h1); if (!cs.length) return;
      const n = Math.min(cs.length, 2 + (Math.random() * 3 | 0)), at = Math.random() * cs.length | 0;
      for (let i = 0; i < n; i++) {  // mostly a small cluster, occasionally a stray far away
        const j = Math.random() < .75 ? (at + i) % cs.length : Math.random() * cs.length | 0;
        setTimeout(() => corrupt(cs[j], Math.random() < .18), i * 30);
      }
    });
    setTimeout(glitch, 1200 + Math.random() * 1800);
  })();

  window.FX = { wipe, enter, reduced };
})();
