"use strict";
// Deck controller: pixel-dissolve between slides (FX.wipe from ../fx.js), staggered entrances, count-ups, the
// pipeline track built step by step, and the 3D lung on the title slide (../lung.js).
// Keys: → / space / PageDown / Enter / click = next · ← / PageUp = back · F = fullscreen · H = hide frame · Home / End.
(function () {
  const G = window.gsap, FX = window.FX || { wipe: (f) => { f(); return Promise.resolve(); }, reduced: () => false };
  const reduced = () => FX.reduced();
  const slides = [...document.querySelectorAll(".slide")];
  const N = slides.length, pad = (n) => String(n).padStart(2, "0");
  const progress = document.getElementById("progress"), countEl = document.getElementById("count"), secWord = document.getElementById("sec-word");
  slides.forEach(() => progress.append(document.createElement("i")));

  // ------------------------------------------------------------------ one-time builds
  const waffle = document.getElementById("waffle");
  for (let k = 0; k < 245; k++) { const i = document.createElement("i"); if (k === 157) i.className = "hot"; waffle.append(i); }
  const stations = [...document.querySelectorAll("#track .stn")];
  stations.forEach((s, k) => (s.style.left = `${3 + (k * 94) / (stations.length - 1)}%`));
  const STEPS = { 3: stations.length - 1 };  // slide index -> number of extra "next" presses it consumes

  // ------------------------------------------------------------------ helpers
  const FMT = { int: (v) => Math.round(v).toLocaleString("en-US"), f3: (v) => v.toFixed(3), f2: (v) => v.toFixed(2) };
  function counters(slide) {
    slide.querySelectorAll("[data-count]").forEach((el) => {
      const end = Number(el.dataset.count), f = FMT[el.dataset.fmt] || FMT.f3;
      if (!G || reduced()) { el.textContent = f(end); return; }
      const o = { v: 0 };
      G.to(o, { v: end, duration: 1.5, delay: 0.25, ease: "power2.out", onUpdate: () => (el.textContent = f(o.v)), onComplete: () => (el.textContent = f(end)) });
    });
  }
  function setTrack(step) {
    const rail = document.querySelector("#track .trk-line"), frac = step / (stations.length - 1);
    rail.querySelector(".trk-fill").style.width = `${frac * 100}%`;
    rail.querySelector(".trk-pk").style.left = `${frac * 100}%`;
    stations.forEach((s, k) => { s.classList.toggle("lit", k <= step); s.classList.toggle("cur", k === step); });
    const lbl = stations[step] && stations[step].querySelector(".lbl b");
    if (G && lbl && !reduced() && window.ScrambleTextPlugin) G.to(lbl, { duration: 0.6, scrambleText: { text: lbl.textContent, chars: "█▓▒░/01", speed: 0.8 } });
  }

  let archTween = null;
  function enter(slide, k, fromEnd) {
    const items = slide.querySelectorAll("[data-in]");
    if (G && !reduced()) G.fromTo(items, { y: 22, autoAlpha: 0 }, { y: 0, autoAlpha: 1, duration: 0.7, ease: "power3.out", stagger: 0.08, delay: 0.05, clearProps: "transform" });
    counters(slide);
    if (k === 1 && G && !reduced()) { const cells = waffle.querySelectorAll("i"); G.fromTo(cells, { scale: 0 }, { scale: 1, duration: 0.3, ease: "back.out(3)", stagger: { each: 0.004, from: "random" }, delay: 0.3 }); }
    if (k === 3) setTrack(fromEnd ? stations.length - 1 : 0);
    if (k === 4 && G && !reduced()) {
      G.fromTo("#chips span", { scale: 0.6, autoAlpha: 0 }, { scale: 1, autoAlpha: 1, duration: 0.4, ease: "back.out(2.5)", stagger: 0.05, delay: 0.35 });
      G.fromTo(".flow li", { x: -14, autoAlpha: 0 }, { x: 0, autoAlpha: 1, duration: 0.45, ease: "power3.out", stagger: 0.12, delay: 0.5 });
    }
    if (k === 5) {
      const bars = slide.querySelectorAll("#hbars i");
      bars.forEach((b) => (b.style.width = "0"));
      setTimeout(() => bars.forEach((b, j) => setTimeout(() => (b.style.width = b.dataset.w), j * 180)), 450);
    }
    if (k === 6 && G && !reduced()) {
      if (archTween) archTween.kill();
      const pk = slide.querySelector(".layers .pk"), h = slide.querySelector(".layers").offsetHeight;
      archTween = G.fromTo(pk, { y: 0 }, { y: h - 36, duration: 1.8, ease: "power1.inOut", repeat: -1, yoyo: true, repeatDelay: 0.25 });
    }
    if (k === 7 && G && !reduced()) G.fromTo("#code .ln", { x: -12, autoAlpha: 0 }, { x: 0, autoAlpha: 1, duration: 0.35, ease: "power2.out", stagger: 0.07, delay: 0.35 });
  }

  // ------------------------------------------------------------------ lung (title slide only)
  let lung = null;
  import("../lung.js").then((m) => {
    lung = m.mountLung(document.getElementById("lung-stage"), { reduced: reduced() });
    lung.setActive(idx === 0);
  }).catch((e) => console.warn("3D lung unavailable:", e));

  // ------------------------------------------------------------------ navigation
  let idx = -1, step = 0, busy = false, queued = 0, introPending = false;
  function show(n, fromEnd) {
    const prev = slides[idx];
    if (prev) prev.classList.remove("on");
    idx = n; step = fromEnd ? STEPS[n] || 0 : 0;
    const s = slides[n];
    s.classList.add("on");
    [...progress.children].forEach((el, k) => { el.className = k < n ? "done" : k === n ? "cur" : ""; });
    countEl.textContent = `${pad(n + 1)} / ${pad(N)}`;
    const sec = s.dataset.sec.split("·")[1].trim().toUpperCase();
    if (secWord.textContent !== sec) {
      if (G && window.ScrambleTextPlugin && !reduced()) G.to(secWord, { duration: 0.7, scrambleText: { text: sec, chars: "█▓▒░/01" } });
      else secWord.textContent = sec;
    }
    if (lung) lung.setActive(n === 0);
    history.replaceState(null, "", `#${n + 1}`);
    if (introPending && n === 0) { introPending = false; intro(); } else enter(s, n, fromEnd);
  }
  function go(n, fromEnd) {
    n = Math.max(0, Math.min(N - 1, n));
    if (n === idx) return;
    if (busy) { queued = n > idx ? 1 : -1; return; }
    busy = true;
    FX.wipe(() => show(n, fromEnd)).then(() => {
      busy = false;
      if (queued) { const q = queued; queued = 0; q > 0 ? next() : back(); }
    });
  }
  function next() {
    if (busy) { queued = 1; return; }
    if (STEPS[idx] && step < STEPS[idx]) { step++; if (idx === 3) setTrack(step); return; }
    go(idx + 1);
  }
  function back() {
    if (busy) { queued = -1; return; }
    if (STEPS[idx] && step > 0) { step--; if (idx === 3) setTrack(step); return; }
    go(idx - 1, true);
  }

  addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const k = e.key;
    if (["ArrowRight", " ", "PageDown", "Enter", "ArrowDown"].includes(k)) { e.preventDefault(); next(); }
    else if (["ArrowLeft", "PageUp", "Backspace", "ArrowUp"].includes(k)) { e.preventDefault(); back(); }
    else if (k === "Home") go(0);
    else if (k === "End") go(N - 1);
    else if (k === "f" || k === "F") { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {}); }
    else if (k === "h" || k === "H") document.body.classList.toggle("hide-chrome");
  });
  // click anywhere advances, except on the lung (drag / click-to-pulse)
  document.addEventListener("click", (e) => { if (!e.target.closest(".lung-stage")) next(); });

  // ------------------------------------------------------------------ opening animation (video mode: ?video)
  // boot text with the dataset facts -> 245 pixels, one pink -> the pixels burst and the lung forms -> the title
  // materialises letter by letter as pixel blocks. About 8.6 s, then the normal title slide.
  function intro() {
    const s1 = slides[0], deck = document.getElementById("deck"), Wd = deck.clientWidth;
    const stage = document.getElementById("lung-stage"), h1 = s1.querySelector("h1");
    const kicker = s1.querySelector(".kicker"), sub = s1.querySelector(".sub"), tags = s1.querySelectorAll(".tags span"), fine = s1.querySelector(".fine");
    const chrome = document.querySelector(".chrome"), boot = document.getElementById("boot");
    if (!G || reduced()) return enter(s1, 0);
    document.body.classList.add("video-intro");
    [...h1.childNodes].forEach((n) => {
      if (n.nodeType === 3) {
        const f = document.createDocumentFragment();
        for (const c of n.textContent) { if (/\s/.test(c)) f.append(c); else { const sp = document.createElement("span"); sp.className = "ch"; sp.textContent = c; f.append(sp); } }
        n.replaceWith(f);
      } else if (n.nodeName === "I") n.classList.add("ch");
    });
    const letters = [...h1.querySelectorAll(".ch")];
    G.set([kicker, sub, tags, fine, chrome], { autoAlpha: 0 }); G.set(letters, { opacity: 0 }); G.set(stage, { autoAlpha: 0 });
    const LINES = [["load NHIS 2019–2023", "5 annual files"], ["adults interviewed", "139,527"], ["report a lung-cancer history", "570", "hot"], ["model lr_reduced@final_v1", "frozen · sha-256 ok"]];
    boot.innerHTML = LINES.map((l) => `<div><span class="dim">&gt; </span><span class="t"></span><span class="dim d"></span><span class="v ${l[2] || ""}"></span></div>`).join("") + '<div><span class="dim">&gt; </span><i class="cur"></i></div>';
    const field = document.getElementById("pfield"), cap = document.getElementById("pf-cap"), flash = document.getElementById("flash");
    for (let k = 0; k < 245; k++) { const i = document.createElement("i"); if (k === 157) i.className = "hot"; field.append(i); }
    const cells = [...field.children], hot = cells[157];
    G.set(cells, { scale: 0 }); G.set(cap, { autoAlpha: 0 });
    const tl = G.timeline();
    tl.to(boot.querySelector(".cur"), { opacity: 0, duration: 0.01, repeat: 9, yoyo: true, repeatDelay: 0.32 }, 0);
    [...boot.children].slice(0, LINES.length).forEach((row, k) => {
      const [label, value] = LINES[k], t = row.querySelector(".t"), d = row.querySelector(".d"), v = row.querySelector(".v"), at = 0.35 + k * 0.68;
      const o = { n: 0 };
      tl.to(o, { n: label.length, duration: 0.42, ease: "none", onUpdate: () => (t.textContent = label.slice(0, Math.round(o.n))) }, at);
      tl.call(() => (d.textContent = " " + ".".repeat(Math.max(3, 31 - label.length)) + " "), null, at + 0.44);
      tl.to(v, { duration: 0.3, scrambleText: { text: value, chars: "01#%/", speed: 1 } }, at + 0.46);
    });
    tl.to(boot, { autoAlpha: 0, y: -30, duration: 0.45, ease: "power2.in" }, 3.35);
    tl.to(cells, { scale: 1, duration: 0.32, ease: "back.out(3)", stagger: { each: 0.0034, from: "random" } }, 3.45);
    tl.to(cap, { autoAlpha: 1, duration: 0.4 }, 4.25);
    tl.to(hot, { scale: 1.9, duration: 0.18, yoyo: true, repeat: 3, ease: "power2.out" }, 4.35);
    tl.to(cap, { autoAlpha: 0, duration: 0.25 }, 5.25);
    tl.to(cells, { x: () => (Math.random() - 0.5) * Wd * 1.3, y: () => (Math.random() - 0.5) * Wd * 0.75, rotation: () => (Math.random() - 0.5) * 360,
      scale: () => 0.3 + Math.random() * 1.6, autoAlpha: 0, duration: 1.05, ease: "power3.out", stagger: { each: 0.0012, from: "center" } }, 5.4);
    tl.fromTo(flash, { opacity: 0 }, { opacity: 0.85, duration: 0.12, ease: "power1.in" }, 5.45).to(flash, { opacity: 0, duration: 0.7 }, 5.57);
    tl.fromTo(stage, { autoAlpha: 0, scale: 1.22 }, { autoAlpha: 1, scale: 1, duration: 1.6, ease: "power3.out" }, 5.45);
    letters.forEach((el) => {
      const at = 6.5 + Math.random() * 0.95, hb = Math.random() < 0.12;
      tl.call(() => { el.style.opacity = 1; el.classList.add("blk"); if (hb) el.classList.add("hb"); }, null, at);
      tl.call(() => el.classList.remove("blk", "hb"), null, at + 0.07 + Math.random() * 0.08);
    });
    const kText = kicker.textContent;
    tl.call(() => { kicker.textContent = ""; G.set(kicker, { autoAlpha: 1 }); }, null, 6.7);
    tl.to(kicker, { duration: 0.8, scrambleText: { text: kText, chars: "█▓▒░/01", speed: 0.9 } }, 6.7);
    tl.fromTo(sub, { autoAlpha: 0, y: 18 }, { autoAlpha: 1, y: 0, duration: 0.7, ease: "power3.out" }, 7.6);
    tl.fromTo(tags, { autoAlpha: 0, scale: 0.7 }, { autoAlpha: 1, scale: 1, duration: 0.4, ease: "back.out(2.5)", stagger: 0.08 }, 7.95);
    tl.to([fine, chrome], { autoAlpha: 1, duration: 0.6 }, 8.3);
    tl.call(() => document.body.classList.remove("video-intro"), null, 8.7);
  }

  const VIDEO = /[?&]video\b/.test(location.search);
  if (VIDEO) document.body.classList.add("video");
  const start = Math.max(1, Math.min(N, parseInt(location.hash.slice(1), 10) || 1)) - 1;
  introPending = VIDEO && start === 0;
  show(start);
})();
