"use strict";
// Website for the research model. Every value shown comes from the API (saved run files or live model output);
// nothing is computed from summary metrics except where labelled (MCC/accuracy from recorded confusion counts).

const $ = (s) => document.querySelector(s);
// replaceChildren(null) would insert the text "null": every page passes optional parts as `cond ? node : null`, so
// drop null/false once here instead of at each call site
const _replace = Element.prototype.replaceChildren;
Element.prototype.replaceChildren = function (...kids) { return _replace.apply(this, kids.filter((k) => k != null && k !== false)); };
const S = { schema: null, info: null, metrics: null, loaded: {} };

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return el;
}
const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
const pct = (x, d = 1) => (x == null || Number.isNaN(x) ? "–" : (100 * x).toFixed(d) + "%");
const int = (x) => (x == null ? "–" : Number(x).toLocaleString("en-US"));
const ci = (lo, hi, f = fmt) => (lo == null ? "" : ` (95% ${f(lo)}–${f(hi)})`);
const tag = (kind, text) => h("span", { class: `tag ${kind}`, text });
const spinner = (t = "working…") => h("span", {}, h("span", { class: "spinner" }), " ", t);

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) {
    const e = new Error((body && body.detail) || `${r.status} ${r.statusText}`);
    e.status = r.status; e.body = body; throw e;
  }
  return body;
}
const errorBox = (e) => h("div", { class: "card err", role: "alert" }, "Error: ", e.message || String(e));

function table(cols, rows, opts = {}) {
  // cols: [{k, label, f?, n?}]
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.n ? "n" : null, text: c.label })))),
    h("tbody", {}, rows.map((r) => h("tr", { class: opts.hl && opts.hl(r) ? "hl" : null },
      cols.map((c) => { const v = c.f ? c.f(r[c.k], r) : r[c.k]; return h("td", { class: c.n ? "n" : null }, v instanceof Node ? v : (v ?? "–")); }))))));
}

// ------------------------------------------------------------------------------------------- small SVG charts
const NS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}) { const el = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v); return el; }
function tipLayer(wrap) { const t = h("div", { class: "tip" }); wrap.append(t); return t; }

function lineChart({ series, xLog = false, xLabel = "", yLabel = "", yMax = 1, marker = null, fmtX = (x) => x, fmtY = (y) => y }) {
  const W = 640, H = 300, m = { l: 48, r: 16, t: 12, b: 40 };
  const xs = series.flatMap((s_) => s_.points.map((p) => p.x));
  const tx = (x) => (xLog ? Math.log10(x) : x);
  const x0 = Math.min(...xs.map(tx)), x1 = Math.max(...xs.map(tx));
  const X = (x) => m.l + ((tx(x) - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (y) => H - m.b - (y / yMax) * (H - m.t - m.b);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${yLabel} by ${xLabel}` });
  for (let i = 0; i <= 4; i++) {
    const y = (yMax * i) / 4;
    svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y), stroke: "var(--grid)" }));
    const t = s("text", { x: m.l - 6, y: Y(y) + 4, "text-anchor": "end", "font-size": 11, fill: "var(--ink-2)" }); t.textContent = fmtY(y); svg.append(t);
  }
  const ticks = [...new Set(xs)].sort((a, b) => a - b).filter((_, i, a) => a.length < 9 || i % 2 === 0);
  for (const x of ticks) { const t = s("text", { x: X(x), y: H - m.b + 16, "text-anchor": "middle", "font-size": 10, fill: "var(--ink-2)" }); t.textContent = fmtX(x); svg.append(t); }
  const xl = s("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", "font-size": 11, fill: "var(--ink-2)" }); xl.textContent = xLabel; svg.append(xl);
  if (marker != null) svg.append(s("line", { x1: X(marker), x2: X(marker), y1: m.t, y2: H - m.b, stroke: "var(--ink-2)", "stroke-dasharray": "4 3" }));
  for (const se of series) {
    svg.append(s("path", { d: se.points.map((p, i) => `${i ? "L" : "M"}${X(p.x)},${Y(Math.min(p.y, yMax))}`).join(""), fill: "none", stroke: se.color, "stroke-width": 2 }));
    for (const p of se.points) svg.append(s("circle", { cx: X(p.x), cy: Y(Math.min(p.y, yMax)), r: 4, fill: se.color, stroke: "var(--surface)", "stroke-width": 2 }));
  }
  const wrap = h("div", { class: "chart" }, h("div", { class: "legend" }, series.map((se) => h("span", {}, h("i", { style: `background:${se.color}` }), se.name))));
  wrap.append(svg);
  const tip = tipLayer(wrap), cross = s("line", { y1: m.t, y2: H - m.b, stroke: "var(--ink-2)", opacity: 0 }); svg.append(cross);
  svg.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect(), px = ((ev.clientX - r.left) / r.width) * W;
    const pts = series[0].points; let best = pts[0];
    for (const p of pts) if (Math.abs(X(p.x) - px) < Math.abs(X(best.x) - px)) best = p;
    cross.setAttribute("x1", X(best.x)); cross.setAttribute("x2", X(best.x)); cross.setAttribute("opacity", 0.5);
    tip.replaceChildren(h("strong", {}, `${xLabel} ${fmtX(best.x)}`), ...series.map((se) => { const p = se.points.find((q) => q.x === best.x); return h("div", {}, `${se.name}: ${fmtY(p.y)}`); }));
    tip.style.display = "block"; tip.style.left = `${Math.min((X(best.x) / W) * r.width + 12, r.width - 160)}px`; tip.style.top = "30px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("opacity", 0); });
  return wrap;
}

function hbarChart({ items, xLabel = "", color = "var(--s1)", fmtV = (v) => fmt(v, 4), diverging = false }) {
  // items: [{label, value, err?, color?}]
  const W = 640, rowH = 24, m = { l: 150, r: 60, t: 6, b: 30 }, H = m.t + m.b + rowH * items.length;
  const vals = items.flatMap((i) => [i.value + (i.err || 0), i.value - (i.err || 0), 0]);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const X = (v) => m.l + ((v - lo) / (hi - lo || 1)) * (W - m.l - m.r);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": xLabel });
  svg.append(s("line", { x1: X(0), x2: X(0), y1: m.t, y2: H - m.b, stroke: "var(--ink-2)" }));
  const wrap = h("div", { class: "chart" }); const tip = tipLayer(wrap);
  items.forEach((it, i) => {
    const y = m.t + i * rowH;
    const t = s("text", { x: m.l - 8, y: y + 16, "text-anchor": "end", "font-size": 11, fill: "var(--ink)" }); t.textContent = it.label; svg.append(t);
    const x = Math.min(X(0), X(it.value)), w = Math.max(1, Math.abs(X(it.value) - X(0)));
    const c = it.color || (diverging ? (it.value >= 0 ? "var(--s2)" : "var(--s1)") : color);
    const bar = s("rect", { x, y: y + 5, width: w, height: rowH - 10, rx: 3, fill: c }); svg.append(bar);
    if (it.err) svg.append(s("line", { x1: X(it.value - it.err), x2: X(it.value + it.err), y1: y + rowH / 2, y2: y + rowH / 2, stroke: "var(--ink)", "stroke-width": 1.5 }));
    const hit = s("rect", { x: m.l, y, width: W - m.l, height: rowH, fill: "transparent" });
    hit.addEventListener("mousemove", (ev) => { const r = svg.getBoundingClientRect(); tip.replaceChildren(h("strong", {}, it.label), h("div", {}, fmtV(it.value) + (it.err ? ` ± ${fmtV(it.err)} (SD)` : ""))); tip.style.display = "block"; tip.style.left = `${ev.clientX - r.left + 12}px`; tip.style.top = `${ev.clientY - r.top + 8}px`; });
    hit.addEventListener("mouseleave", () => (tip.style.display = "none"));
    svg.append(hit);
  });
  const xl = s("text", { x: (m.l + W - m.r) / 2, y: H - 8, "text-anchor": "middle", "font-size": 11, fill: "var(--ink-2)" }); xl.textContent = xLabel; svg.append(xl);
  wrap.prepend(svg);
  return wrap;
}

// ------------------------------------------------------------------------------------------- overview
async function overview() {
  const p = await api("/api/project");
  const c = p.cohort;
  const alwaysNo = 1 - c.all.prevalence;
  return [
    h("p", { class: "lead" }, p.question),
    h("div", { class: "grid" },
      h("div", { class: "card tile" }, h("div", { class: "v", text: int(c.all.adults) }), h("div", { class: "k" }, `adults in the corrected cohort, ${int(c.all.cases)} reported cases`)),
      h("div", { class: "card tile" }, h("div", { class: "v", text: pct(c.all.prevalence, 2) }), h("div", { class: "k", text: "positive-class prevalence (= no-skill average precision)" })),
      h("div", { class: "card tile" }, h("div", { class: "v", text: `${int(c.train.adults)} / ${int(c.train.cases)}` }), h("div", { class: "k", text: "training adults / cases (all model decisions)" })),
      h("div", { class: "card tile" }, h("div", { class: "v", text: `${int(c.test.adults)} / ${int(c.test.cases)}` }), h("div", { class: "k", text: "held-out test adults / cases (evaluated once)" }))),
    h("div", { class: "card" }, h("h3", { text: "Why accuracy is not used" }),
      h("p", {}, `A rule that says “no” to everybody is ${pct(alwaysNo, 2)} accurate and finds 0 of ${int(c.all.cases)} cases. Models are therefore compared on average precision (no-skill = ${pct(c.all.prevalence, 2)}), recall and precision at a training-chosen threshold, and calibration. Accuracy is shown only as a secondary figure.`)),
    h("div", { class: "grid2" },
      h("div", { class: "card" }, h("h3", { text: "Target" }), h("p", {}, h("strong", { text: p.target.definition })), h("p", { class: "muted", text: p.target.type }),
        h("p", {}, "It is not:"), h("ul", {}, p.target.is_not.map((x) => h("li", { text: x })))),
      h("div", { class: "card" }, h("h3", { text: "Study population" }), h("p", { text: c.note }),
        h("p", { class: "muted" }, `Midterm project: “${p.midterm_title}”. ${p.midterm_feature_count_note}`))),
    h("h2", { text: "Data sources" }),
    table([{ k: "name", label: "Source" }, { k: "use", label: "Use" }], p.data_sources),
    h("h2", { text: "Feature sets" }),
    table([{ k: "name", label: "Set" }, { k: "columns", label: "Model columns", f: (v) => v.join(", ") }, { k: "note", label: "Role" }],
      Object.entries(p.feature_sets).map(([name, v]) => ({ name, ...v })), { hl: (r) => r.name === "reduced" }),
    h("p", { class: "muted" }, `Excluded from modelling: ${p.regional_excluded.join(", ")} (regional context, midterm EDA only; see the regional ablation under Performance).`),
    h("h2", { text: "Methodology" }), h("ol", {}, p.methodology.map((x) => h("li", { text: x }))),
    h("h2", { text: "Limitations" }), h("ul", {}, p.limitations.map((x) => h("li", { text: x }))),
    h("p", { class: "muted", text: "Found after the model was frozen (training rows only):" }),
    h("ul", {}, (p.limitations_post_freeze || []).map((x) => h("li", { text: x }))),
    h("p", { class: "muted", text: p.disclaimer }),
  ];
}

// ------------------------------------------------------------------------------------------- performance
function confusionGrid(o) {
  return h("div", { class: "cm", role: "table", "aria-label": "confusion matrix" },
    h("div", {}), h("div", { class: "h", text: "flagged" }), h("div", { class: "h", text: "not flagged" }),
    h("div", { class: "h", text: "case" }), h("div", { class: "c", text: `TP ${int(o.tp)}` }), h("div", { class: "c", text: `FN ${int(o.fn)}` }),
    h("div", { class: "h", text: "non-case" }), h("div", { class: "c", text: `FP ${int(o.fp)}` }), h("div", { class: "c", text: `TN ${int(o.tn)}` }));
}
function derived(o) {
  const { tp, fp, fn, tn } = o; const den = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  return { mcc: den ? (tp * tn - fp * fn) / den : 0, bal: (tp / (tp + fn) + tn / (tn + fp)) / 2, acc: (tp + tn) / (tp + fp + fn + tn) };
}

function thresholdExplorer(sweep) {
  const rows = sweep.filter((r) => r.threshold <= 0.1);
  const frozen = rows.findIndex((r) => r.frozen_operating_point === "recall_0.60");
  const out = h("div");
  const chartBox = h("div");
  const slider = h("input", { type: "range", min: 0, max: rows.length - 1, value: frozen, "aria-label": "threshold" });
  const render = () => {
    const r = rows[+slider.value];
    out.replaceChildren(
      h("p", {}, h("strong", {}, `threshold ${fmt(r.threshold, 4)}`), r.frozen_operating_point ? ` (frozen operating point “${r.frozen_operating_point}”)` : ""),
      table([{ k: "k", label: "" }, { k: "v", label: "value", n: true }], [
        { k: "recall (sensitivity)", v: fmt(r.recall) }, { k: "precision (PPV)", v: fmt(r.precision) }, { k: "specificity", v: fmt(r.specificity) },
        { k: "F1", v: fmt(r.f1) }, { k: "false-positive rate", v: fmt(r.fpr) }, { k: "false-negative rate", v: fmt(r.fnr) },
        { k: "adults flagged", v: `${int(Math.round(r.n_flagged))} (${fmt(r.flagged_pct, 1)}%)` },
        { k: "TP / FP / FN / TN (mean of 5 repetitions)", v: `${fmt(r.tp, 0)} / ${fmt(r.fp, 0)} / ${fmt(r.fn, 0)} / ${fmt(r.tn, 0)}` },
        { k: "MCC / balanced accuracy", v: `${fmt(r.mcc)} / ${fmt(r.balanced_accuracy)}` }, { k: "accuracy (secondary)", v: fmt(r.accuracy) }]));
    chartBox.replaceChildren(lineChart({
      series: [
        { name: "recall", color: "var(--s1)", points: rows.map((q) => ({ x: q.threshold, y: q.recall })) },
        { name: "precision", color: "var(--s2)", points: rows.map((q) => ({ x: q.threshold, y: q.precision ?? 0 })) },
        { name: "share flagged", color: "var(--s3)", points: rows.map((q) => ({ x: q.threshold, y: q.flagged_pct / 100 })) }],
      xLog: true, xLabel: "threshold", yMax: 1, marker: r.threshold, fmtX: (x) => fmt(x, 4), fmtY: (y) => fmt(y, 2) }));
  };
  slider.addEventListener("input", render); render();
  return h("div", { class: "grid2" }, h("div", {}, h("label", {}, "Move the threshold", slider), out), chartBox);
}

async function performance() {
  const [info, M] = await Promise.all([api("/api/model/info"), api("/api/model/metrics")]);
  const cvRow = (a) => (M.cv_summary || []).find((r) => r.analysis === a) || {};
  const cv = cvRow("logreg_reduced");
  const te = (M.test_metrics || []).find((r) => r.model === "lr_reduced" && r.subset === "all") || {};
  const op = (m, o) => (M.test_operating || []).find((r) => r.model === m && r.operating_point === o) || {};
  const cvop = (a, o) => (M.cv_operating || []).find((r) => r.analysis === a && r.operating_point === o) || {};
  const tOp = op("lr_reduced", "recall_0.60"), d = derived(tOp);
  const fig = (name, cap) => h("figure", { class: "card" }, h("img", { class: "fig", src: `/api/figures/${name}`, alt: cap }), h("figcaption", { class: "muted", text: cap }));
  const rare = M.rare_event || {};
  const out = [
    h("div", { class: "card" }, h("h3", { text: "Approved, deployed model" }),
      table([{ k: "k", label: "" }, { k: "v", label: "" }], [
        { k: "model version", v: M.model_version }, { k: "type", v: `${info.model.type}, C = ${info.model.C}` },
        { k: "feature set", v: `${info.feature_set.name}: ${info.feature_set.model_columns.join(", ")}` },
        { k: "dataset", v: `NHIS 2019–2023 corrected cohort, training split: ${int(info.training_data.rows)} adults, ${int(info.training_data.cases)} cases (cohort SHA-256 ${String(info.training_data.cohort_sha256 || "").slice(0, 12)}…)` },
        { k: "trained (UTC)", v: info.created_utc }, { k: "status", v: info.status },
        { k: "operating point", v: `${info.operating_point} → threshold ${fmt(info.thresholds[info.operating_point], 5)}` },
        { k: "threshold policy", v: info.threshold_policy }]),
      h("p", { class: "muted" }, "Serving now: ", h("code", { text: S.info.model_version }), S.info.model_version !== M.model_version ? " (a candidate has been deployed; the evidence below is for final_v1)" : "")),
    h("h2", {}, "Discrimination and calibration of the primary model"),
    table([{ k: "m", label: "metric" }, { k: "cv", label: "CV, mean ± SD (25 folds)" }, { k: "t", label: "internal test (once)" }], [
      { m: "average precision (PR-AUC)", cv: `${fmt(cv.ap_mean)} ± ${fmt(cv.ap_sd)}`, t: fmt(te.ap) + ci(te.ap_row_lo, te.ap_row_hi) },
      { m: "no-skill AP = prevalence", cv: fmt(cv.prevalence_mean, 4), t: fmt(te.prevalence, 4) },
      { m: "ROC-AUC (secondary)", cv: `${fmt(cv.roc_auc_mean)} ± ${fmt(cv.roc_auc_sd)}`, t: fmt(te.roc_auc) + ci(te.roc_auc_row_lo, te.roc_auc_row_hi) },
      { m: "calibration slope (1 ideal)", cv: fmt(cv.cal_slope_mean, 2), t: fmt(te.cal_slope, 2) },
      { m: "calibration intercept (0 ideal)", cv: fmt(cv.cal_intercept_mean, 3), t: fmt(te.cal_intercept, 3) },
      { m: "observed / expected", cv: fmt(cv.oe_ratio_mean, 2), t: fmt(te.oe_ratio, 2) },
      { m: "Brier score", cv: fmt(cv.brier_mean, 5), t: fmt(te.brier, 5) }]),
    h("p", { class: "muted" }, tag("cv", "CV"), M.provenance.cv, h("br"), tag("test", "internal test"), M.provenance.test, h("br"), M.provenance.external),
    h("h2", { text: "Decisions at the frozen threshold" }),
    table([{ k: "src", label: "source" }, { k: "who", label: "" }, { k: "recall", label: "recall", n: true }, { k: "precision", label: "precision", n: true },
      { k: "specificity", label: "specificity", n: true }, { k: "f1", label: "F1", n: true }, { k: "flagged", label: "flagged", n: true }], [
      { src: tag("cv", "CV"), who: "model, recall_0.60", recall: fmt(cvop("logreg_reduced", "recall_0.60").recall_mean), precision: fmt(cvop("logreg_reduced", "recall_0.60").precision_mean), specificity: fmt(cvop("logreg_reduced", "recall_0.60").specificity_mean), f1: fmt(cvop("logreg_reduced", "recall_0.60").f1_mean), flagged: fmt(cvop("logreg_reduced", "recall_0.60").flagged_pct_mean, 1) + "%" },
      { src: tag("test", "test"), who: "model, recall_0.60", recall: fmt(tOp.recall) + ci(tOp.recall_row_lo, tOp.recall_row_hi, (x) => fmt(x, 2)), precision: fmt(tOp.precision) + ci(tOp.precision_row_lo, tOp.precision_row_hi), specificity: fmt(tOp.specificity), f1: fmt(tOp.f1), flagged: fmt(tOp.flagged_pct, 1) + "%" },
      { src: tag("test", "test"), who: "model, max F1", recall: fmt(op("lr_reduced", "max_f1").recall), precision: fmt(op("lr_reduced", "max_f1").precision), specificity: fmt(op("lr_reduced", "max_f1").specificity), f1: fmt(op("lr_reduced", "max_f1").f1), flagged: fmt(op("lr_reduced", "max_f1").flagged_pct, 1) + "%" },
      { src: tag("test", "test"), who: "model, fixed 0.5", recall: fmt(op("lr_reduced", "fixed_0.5").recall), precision: fmt(op("lr_reduced", "fixed_0.5").precision), specificity: fmt(op("lr_reduced", "fixed_0.5").specificity), f1: fmt(op("lr_reduced", "fixed_0.5").f1), flagged: fmt(op("lr_reduced", "fixed_0.5").flagged_pct, 1) + "%" },
      { src: tag("test", "test"), who: "age 50–80 & ever smoked (proxy rule)", recall: fmt(op("uspstf_proxy", "rule").recall), precision: fmt(op("uspstf_proxy", "rule").precision), specificity: fmt(op("uspstf_proxy", "rule").specificity), f1: fmt(op("uspstf_proxy", "rule").f1), flagged: fmt(op("uspstf_proxy", "rule").flagged_pct, 1) + "%" }]),
    h("div", { class: "grid2" },
      h("div", { class: "card" }, h("h3", {}, "Confusion matrix ", tag("test", "internal test"), " at recall_0.60"), confusionGrid(tOp),
        h("p", { class: "muted" }, `MCC ${fmt(d.mcc)} · balanced accuracy ${fmt(d.bal)} · accuracy ${fmt(d.acc)} (secondary). Computed from the recorded counts.`)),
      h("div", { class: "card" }, h("h3", { text: "Reading the trade-off" }),
        h("p", {}, "The threshold was chosen on training out-of-fold predictions to find about 60% of reported cases (the proxy rule's recall). At that point roughly 1 in 50 flagged adults is a case; the rest are false alarms. A threshold of 0.5 flags almost nobody. There is no threshold at which both recall and precision are high: the signal is weak."))),
    h("div", { class: "grid2" }, fig("test_pr_roc", "Precision-recall and ROC curves, internal test (saved figure)"), fig("test_calibration", "Calibration, internal test (saved figure)"),
      fig("cv_pr_roc", "Precision-recall and ROC curves, cross-validation (saved figure)"), fig("cv_calibration", "Calibration, cross-validation (saved figure)")),
  ];
  if (rare.threshold_sweep) out.push(h("h2", {}, "Threshold comparison ", tag("train", "training OOF")), h("p", { class: "muted", text: "final_v1 primary model; mean over the 5 CV repetitions. The test set was not used." }), h("div", { class: "card" }, thresholdExplorer(rare.threshold_sweep)));
  out.push(h("h2", {}, "Feature-set ablation ", tag("cv", "CV")),
    table([{ k: "analysis", label: "analysis" }, { k: "ap_mean", label: "AP", f: (v, r) => `${fmt(v)} ± ${fmt(r.ap_sd)}`, n: true }, { k: "roc_auc_mean", label: "ROC-AUC", f: (v) => fmt(v), n: true },
      { k: "cal_slope_mean", label: "cal. slope", f: (v) => fmt(v, 2), n: true }], M.cv_summary || [], { hl: (r) => r.analysis === "logreg_reduced" }),
    h("p", { class: "muted" }, "The full set adds COPD, self-rated health, BMI and current-vs-former smoking. Its higher AP is an upper bound: those answers may be consequences of the diagnosis (reverse causation), so it is a sensitivity analysis, not the primary model."));
  if (rare.strategies) {
    const st = rare.strategies.filter((r) => r.strategy !== "uspstf_proxy_rule");
    out.push(h("h2", {}, "Rare-event strategies ", tag("cv", "CV, training rows only")),
      h("p", { class: "muted", text: "Same 25 folds as final_v1. Thresholds chosen inside each training part. Paired column: folds (of 25) where the strategy beats unweighted logistic regression." }),
      h("div", { class: "card" }, hbarChart({ items: [...st].sort((a, b) => b.ap_mean - a.ap_mean).map((r) => ({ label: r.strategy, value: r.ap_mean, err: r.ap_sd })), xLabel: "average precision, mean ± SD over folds" })),
      table([{ k: "strategy", label: "strategy" }, { k: "description", label: "what changes" }, { k: "ap_mean", label: "AP", f: (v, r) => v == null ? "–" : `${fmt(v)} ± ${fmt(r.ap_sd)}`, n: true },
        { k: "roc_auc_mean", label: "ROC", f: (v) => fmt(v), n: true }, { k: "log_loss_mean", label: "log loss", f: (v) => fmt(v, 4), n: true },
        { k: "cal_slope_mean", label: "slope", f: (v) => fmt(v, 2), n: true }, { k: "oe_ratio_mean", label: "O/E", f: (v) => fmt(v, 2), n: true },
        { k: "recall_0.60_recall_mean", label: "recall", f: (v) => fmt(v, 2), n: true }, { k: "recall_0.60_precision_mean", label: "precision", f: (v) => fmt(v, 3), n: true },
        { k: "recall_0.60_flagged_pct_mean", label: "flagged %", f: (v) => fmt(v, 1), n: true }, { k: "fixed_0.5_accuracy_mean", label: "acc. @0.5", f: (v) => fmt(v, 4), n: true },
        { k: "ap_folds_higher_than_lr_unweighted", label: "AP > LR", n: true }],
        // a constant score (majority class) has no meaningful threshold: its decision columns are blanked, not shown
        rare.strategies.map((r) => (r.strategy === "majority" ? { ...r, "recall_0.60_recall_mean": null, "recall_0.60_precision_mean": null, "recall_0.60_flagged_pct_mean": null } : r)),
        { hl: (r) => r.strategy === "lr_unweighted" }),
      h("p", { class: "muted", text: "Fold wins are not independent (25 folds = 5 repetitions of the same data). With the Nadeau–Bengio correction for repeated cross-validation, no AP difference from unweighted LR is statistically distinguishable from zero; weighting and resampling clearly worsen log-loss. See the rare-event report." }),
      h("div", { class: "grid2" }, fig("calibration_strategies", "Calibration by strategy, training OOF (saved figure)"), fig("strategies_ap_calibration", "AP and calibration slope by strategy (saved figure)")));
  }
  if (rare.permutation_importance) {
    const pi = rare.permutation_importance;
    out.push(h("h2", {}, "Feature importance ", tag("cv", "CV validation folds")),
      h("div", { class: "grid2" },
        h("div", { class: "card" }, h("h3", { text: "Permutation importance (drop in AP)" }), hbarChart({ items: pi.map((r) => ({ label: r.field, value: r.ap_drop_mean, err: r.ap_drop_sd })), xLabel: "drop in AP when shuffled (mean ± SD)" })),
        h("div", { class: "card" }, h("h3", { text: "Coefficients (odds ratio per SD of the column)" }),
          table([{ k: "column", label: "column" }, { k: "odds_ratio_per_sd", label: "OR / SD", f: (v) => fmt(v, 2), n: true }],
            [...(M.coefficients || [])].sort((a, b) => Math.abs(b.coef_per_sd) - Math.abs(a.coef_per_sd)).slice(0, 12)))),
      h("p", { class: "muted" }, "Importance describes how much the model relies on an answer, not whether it causes lung cancer. Coefficients are adjusted associations in a cross-sectional survey of survivors; correlated answers share credit."));
  }
  if (rare.subgroups) {
    out.push(h("h2", {}, "Subgroup performance ", tag("train", "training OOF, repetition 0")),
      h("p", { class: "muted", text: "At the frozen threshold, 95% Wilson intervals. Groups with fewer than 20 cases support no conclusion. Equal-looking numbers are not evidence of fairness; race/ethnicity and income are social, not biological, categories." }),
      table([{ k: "variable", label: "variable" }, { k: "level", label: "group" }, { k: "n", label: "n", f: int, n: true }, { k: "cases", label: "cases", n: true },
        { k: "recall", label: "recall (95% CI)", f: (v, r) => v == null ? "–" : `${fmt(v, 2)} (${fmt(r.recall_lo, 2)}–${fmt(r.recall_hi, 2)})`, n: true },
        { k: "precision", label: "precision", f: (v, r) => v == null ? "–" : `${fmt(v, 3)} (${fmt(r.precision_lo, 3)}–${fmt(r.precision_hi, 3)})`, n: true },
        { k: "specificity", label: "specificity", f: (v) => fmt(v, 3), n: true }, { k: "flagged_pct", label: "flagged %", f: (v) => fmt(v, 1), n: true },
        { k: "oe_ratio", label: "O/E", f: (v) => fmt(v, 2), n: true }, { k: "reliability", label: "reliability" }], rare.subgroups));
  }
  const reg = await api("/api/results").catch(() => null);  // results registry; absent if not built
  if (reg && reg.experiments) {
    out.push(h("h2", {}, "Experiment history ", tag("cv", "from the results registry")),
      h("p", { class: "muted", text: "Every modelling experiment, read from saved outputs (results/registry/). E1–E3 used a different 37-column feature set, so their AP compares with the full-set model, not with the approved one. Exploratory rows were never release candidates." }),
      table([{ k: "id", label: "experiment" }, { k: "objective", label: "objective" }, { k: "feature_set", label: "features" },
        { k: "validation", label: "validation" }, { k: "ap", label: "AP" }, { k: "calibration", label: "calibration" },
        { k: "decision", label: "decision" }, { k: "reason", label: "reason" }], reg.experiments));
  }
  return out;
}

// ------------------------------------------------------------------------------------------- forms
function fieldControl(f, value) {
  const sc = S.schema;
  if (f === "age") return h("input", { type: "number", name: f, min: sc.age_range[0], max: sc.age_range[1], step: "1", value: value ?? "", placeholder: "empty = unknown" });
  const sel = h("select", { name: f, required: true }, h("option", { value: "", text: "— choose —" }), sc.categories[f].map((v) => h("option", { value: v, text: v })));
  sel.value = value ?? "";
  return sel;
}
function readRecord(form) {
  const rec = {};
  for (const f of S.schema.fields) {
    const el = form.elements[f]; const v = el.value;
    if (f === "age") rec.age = v === "" ? null : Number(v);
    else rec[f] = v;
  }
  return rec;
}
function buildForm(form, values = {}, extra = {}) {
  form.replaceChildren(...Object.entries(S.schema.groups).map(([g, fields]) => h("fieldset", {}, h("legend", { text: g }),
    h("div", { class: "fields" }, fields.map((f) => h("label", {}, f.replace(/_/g, " "), extra[f] || null, h("span", { class: "help", text: S.schema.help[f] }), fieldControl(f, values[f])))))));
}

function resultCard(r) {
  const ex = r.explanation;
  return h("div", { class: "card result", "aria-live": "polite" },
    h("div", { class: "row" }, h("div", {}, h("div", { class: "muted", text: "Model score (probability on the training-sample scale)" }), h("div", { class: "big", text: pct(r.probability, 2) })),
      h("div", {}, h("div", { class: "muted", text: "Relative to training prevalence" }), h("div", { class: "big", text: `${fmt(r.ratio_to_training_prevalence, 1)}×` })),
      h("div", {}, h("div", { class: "muted", text: `Decision at threshold ${fmt(r.threshold, 5)} (${r.operating_point})` }), h("div", { class: "big", text: r.above_threshold ? "above" : "below" }))),
    h("p", { text: r.interpretation }),
    r.limitations ? h("ul", { class: "muted" }, r.limitations.map((x) => h("li", { text: x }))) : null,
    ex ? h("div", {}, h("h3", { text: "How the answers moved the score (log-odds vs the average training adult)" }),
      h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:var(--s2)" }), "raises the score"), h("span", {}, h("i", { style: "background:var(--s1)" }), "lowers the score")),
      hbarChart({ items: ex.contributions.map((c) => ({ label: c.field, value: c.log_odds })), diverging: true, xLabel: "contribution to log-odds", fmtV: (v) => fmt(v, 3) }),
      h("p", { class: "muted", text: ex.note })) : null,
    h("p", { class: "muted" }, `Model ${r.model_version}. Missing values: ${r.missing_handling || "see schema"}. ${r.disclaimer}`));
}

async function scoreRecord(rec, outEl) {
  outEl.replaceChildren(spinner("scoring…"));
  try {
    outEl.replaceChildren(resultCard(await api("/api/predict", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(rec) })));
  } catch (e) {
    outEl.replaceChildren(errorBox(e), e.body && e.body.errors ? h("ul", {}, e.body.errors.map((x) => h("li", { text: `${x.field || ""} ${x.problem}` }))) : null);
  }
}

function predictPage() {
  const form = $("#predict-form");
  buildForm(form, { age: 62, sex: "Female", race_ethnicity: "White", education: "Some college", income_group: "Middle", smoking_status: "Former", ever_ecigarette: "No", asthma: "No", hypertension: "Yes", heart_disease: "No", diabetes: "No" });
  form.append(h("div", { class: "row" }, h("button", { type: "submit", text: "Compute score" }), h("span", { class: "muted", text: "Example answers are pre-filled (synthetic)." })));
  form.onsubmit = (e) => { e.preventDefault(); if (form.reportValidity()) scoreRecord(readRecord(form), $("#predict-out")); };
}

// ------------------------------------------------------------------------------------------- document
function documentPage() {
  $("#doc-go").onclick = async () => {
    const file = $("#doc-file").files[0]; const out = $("#doc-out");
    if (!file) return out.replaceChildren(errorBox(new Error("choose a file first")));
    out.replaceChildren(spinner("uploading and extracting…"));
    const fd = new FormData(); fd.append("file", file);
    let r;
    try { r = await api("/api/documents/extract", { method: "POST", body: fd }); } catch (e) { return out.replaceChildren(errorBox(e)); }
    const values = Object.fromEntries(Object.entries(r.fields).map(([f, v]) => [f, v.value]));
    const badges = Object.fromEntries(Object.entries(r.fields).map(([f, v]) => [f, h("span", {}, " ", h("span", { class: `st ${v.status}`, text: v.status }), v.note ? h("span", { class: "help", text: v.note }) : null)]));
    const form = h("form", { class: "card" }); buildForm(form, values, badges);
    const confirm = h("input", { type: "checkbox", id: "doc-confirm" });
    const go = h("button", { type: "submit", disabled: true, text: "Score the confirmed values" });
    const check = () => { go.disabled = !(confirm.checked && S.schema.fields.every((f) => f === "age" || form.elements[f].value)); };
    form.addEventListener("change", check); confirm.addEventListener("change", check);
    form.append(h("p", {}, h("label", { class: "row", for: "doc-confirm" }, confirm, "I have reviewed every value above; empty age means “unknown”.")), go);
    const scoreOut = h("div");
    form.onsubmit = (e) => { e.preventDefault(); if (!go.disabled) scoreRecord(readRecord(form), scoreOut); };
    out.replaceChildren(
      h("div", { class: "card" }, h("h3", { text: `Extraction from ${r.file_type.toUpperCase()}` }),
        h("p", {}, ["explicit", "inferred", "ambiguous", "invalid", "missing"].map((k) => h("span", { style: "margin-right:10px" }, h("span", { class: `st ${k}`, text: k }), ` ${r.counts[k]}`))),
        h("p", { class: "muted" }, "explicit = label and value match the schema; inferred = mapped from a synonym (check it); ambiguous/invalid = found but unusable; missing = not in the document. ", r.note),
        r.unused_labels.length ? h("div", {}, h("strong", { text: "In the document but not used by this model:" }), h("ul", {}, r.unused_labels.map((u) => h("li", { text: `${u.label}: ${u.note}` })))) : null,
        r.complete ? null : h("p", { class: "err", text: "Not every field could be read. Fill in the missing or ambiguous ones below, or the document cannot be scored." })),
      form, scoreOut);
  };
}

// ------------------------------------------------------------------------------------------- datasets
function reportView(rep) {
  const c = rep.columns || {};
  const items = [
    h("p", {}, h("strong", {}, rep.valid ? h("span", { class: "ok", text: "All rows valid" }) : h("span", { class: "err", text: "Not all rows are valid" })),
      ` · ${int(rep.rows)} rows · ${int(rep.usable_rows)} usable · ${int(rep.excluded_rows ?? rep.rows)} excluded · schema of ${rep.schema_version}`),
    h("p", {}, "Suitable for: ", h("span", { class: `st ${rep.suitable_for.inference ? "explicit" : "invalid"}`, text: `inference ${rep.suitable_for.inference ? "yes" : "no"}` }), " ",
      h("span", { class: `st ${rep.suitable_for.training ? "explicit" : "missing"}`, text: `training ${rep.suitable_for.training ? "yes" : "no"}` })),
    rep.reasons && rep.reasons.length ? h("ul", {}, rep.reasons.map((x) => h("li", { text: x }))) : null,
    table([{ k: "k", label: "columns" }, { k: "v", label: "" }], [
      { k: "missing (required)", v: (c.missing || []).join(", ") || "none" },
      { k: "identifier-like (ignored, not returned or stored)", v: (c.identifier_like_ignored || []).join(", ") || "none" },
      { k: "outcome-derived / leakage (ignored)", v: (c.outcome_derived_ignored || []).join(", ") || "none" },
      { k: "unexpected (ignored)", v: (c.unexpected_ignored || []).join(", ") || "none" },
      { k: "rename hints", v: Object.entries(c.rename_hints || {}).map(([a, b]) => `${a} → ${b}`).join(", ") || "none" },
      { k: `target column '${S.schema.target_column}'`, v: c.target_present ? "present" : "absent" }]),
  ];
  if (rep.excluded_by_problem && Object.keys(rep.excluded_by_problem).length) items.push(h("p", {}, "Invalid values by field: ", Object.entries(rep.excluded_by_problem).map(([k, v]) => `${k} ${v}`).join(", ")));
  if (rep.row_errors_first_200 && rep.row_errors_first_200.length) items.push(h("details", {}, h("summary", { text: `Row errors (first ${rep.row_errors_first_200.length})` }), table([{ k: "row", label: "file line", n: true }, { k: "problem", label: "problem" }], rep.row_errors_first_200)));
  if (rep.usable_rows != null && rep.age_missing_rows != null) items.push(h("p", { class: "muted", text: `Empty age in ${rep.age_missing_rows} usable row(s): imputed with the training median inside the model. Identical answer patterns: ${rep.duplicate_answer_patterns} (${rep.duplicate_note}). Duplicate identifiers: ${rep.duplicate_identifiers ?? 0}.` }));
  if (rep.target) items.push(h("p", {}, `Labels: ${int(rep.target.positives)} cases, ${int(rep.target.negatives)} non-cases (prevalence ${pct(rep.target.prevalence, 2)})${rep.target.severe_imbalance ? " — severe class imbalance" : ""}; ${rep.target.invalid_or_missing_labels} invalid/missing. Definition: ${rep.target.definition}`));
  return h("div", { class: "card" }, h("h3", { text: "Validation report" }), items);
}

function batchPage() {
  $("#batch-schema").textContent = `Required columns: ${S.schema.fields.join(", ")}. Optional: ${S.schema.target_column} (0/1, ignored for scoring). Limits: ${S.schema.limits.max_mb} MB, ${int(S.schema.limits.max_rows)} rows. Example: examples/demo/batch_unlabelled.csv`;
  const run = async (score) => {
    const file = $("#batch-file").files[0]; const out = $("#batch-out");
    if (!file) return out.replaceChildren(errorBox(new Error("choose a file first")));
    out.replaceChildren(spinner(score ? "validating and scoring…" : "validating…"));
    const fd = new FormData(); fd.append("file", file);
    try {
      const r = await api(score ? "/api/predict/batch" : "/api/datasets/validate", { method: "POST", body: fd });
      if (!score) return out.replaceChildren(reportView(r.report), h("div", { class: "card" }, h("h3", { text: "Preview of usable rows (first 10)" }), table(S.schema.fields.map((k) => ({ k, label: k })), r.preview)));
      const ps = r.predictions.map((p) => p.probability);
      const edges = [0, 0.001, 0.002, 0.005, r.threshold, 0.02, 0.05, 0.1, 1].sort((a, b) => a - b);
      const bins = edges.slice(0, -1).map((lo, i) => ({ label: `${fmt(lo * 100, 2)}–${fmt(edges[i + 1] * 100, 2)}%`, value: ps.filter((p) => p >= lo && (p < edges[i + 1] || (i === edges.length - 2 && p <= 1))).length, color: lo >= r.threshold ? "var(--s2)" : "var(--s1)" }));
      const csv = ["file_line,probability,above_threshold,model_version,threshold", ...r.predictions.map((p) => `${p.row},${p.probability},${p.above_threshold},${r.model_version},${r.threshold}`)].join("\n");
      const dl = h("a", { href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), download: "scores.csv" }, h("button", { type: "button", text: "Download scores (CSV)" }));
      out.replaceChildren(reportView(r.report),
        h("div", { class: "card result" }, h("h3", { text: "Scores (model output, not outcomes)" }),
          h("div", { class: "grid" }, h("div", { class: "tile" }, h("div", { class: "v", text: int(r.summary.scored) }), h("div", { class: "k", text: "rows scored" })),
            h("div", { class: "tile" }, h("div", { class: "v", text: `${int(r.summary.above_threshold)} (${fmt(r.summary.above_threshold_pct, 1)}%)` }), h("div", { class: "k", text: `above threshold ${fmt(r.threshold, 5)}` })),
            h("div", { class: "tile" }, h("div", { class: "v", text: pct(ps.reduce((a, b) => a + b, 0) / ps.length, 2) }), h("div", { class: "k", text: "mean score" }))),
          h("div", { class: "legend" }, h("span", {}, h("i", { style: "background:var(--s1)" }), "below threshold"), h("span", {}, h("i", { style: "background:var(--s2)" }), "at or above threshold")),
          hbarChart({ items: bins, xLabel: "rows per score band", fmtV: (v) => int(v) }),
          h("p", { class: "muted" }, `Model ${r.model_version}. ${r.note}`), dl,
          table([{ k: "row", label: "file line", n: true }, { k: "probability", label: "score", f: (v) => pct(v, 3), n: true }, { k: "above_threshold", label: "above threshold", f: (v) => (v ? "yes" : "no") }], r.predictions.slice(0, 50)),
          r.predictions.length > 50 ? h("p", { class: "muted", text: `Showing 50 of ${r.predictions.length}; download for all.` }) : null));
    } catch (e) { out.replaceChildren(errorBox(e), e.body && e.body.report ? reportView(e.body.report) : null); }
  };
  $("#batch-validate").onclick = () => run(false);
  $("#batch-go").onclick = () => run(true);
}

function contributePage() {
  const form = $("#contrib-form");
  form.onsubmit = async (e) => {
    e.preventDefault(); const out = $("#contrib-out");
    out.replaceChildren(spinner("validating…"));
    const fd = new FormData(form); fd.set("deidentified", form.elements.deidentified.checked ? "true" : "false");
    try {
      const r = await api("/api/contributions", { method: "POST", body: fd });
      out.replaceChildren(h("div", { class: "card result" }, h("p", {}, h("strong", { class: "ok", text: "Stored for review" }), ` · id ${r.id} · status ${r.status}. No model has changed.`)), reportView(r.report));
    } catch (err) { out.replaceChildren(errorBox(err), err.body && err.body.report ? reportView(err.body.report) : null); }
  };
}

// ------------------------------------------------------------------------------------------- admin
const token = () => sessionStorage.getItem("lcp-admin") || "";
const adminApi = (path, opts = {}) => api(path, { ...opts, headers: { ...(opts.headers || {}), authorization: `Bearer ${token()}`, ...(opts.body ? { "content-type": "application/json" } : {}) } });
function twoClick(label, confirmLabel, action) {
  const b = h("button", { type: "button", class: "secondary", text: label });
  b.onclick = async () => { if (b.dataset.armed) { b.disabled = true; await action(); } else { b.dataset.armed = 1; b.textContent = confirmLabel; } };
  return b;
}
let poll = null;
async function adminPage() {
  const out = $("#admin-out");
  $("#admin-token").value = token();
  $("#admin-load").onclick = () => { sessionStorage.setItem("lcp-admin", $("#admin-token").value.trim()); adminPage(); };
  if (!token()) return out.replaceChildren(h("p", { class: "muted", text: "Enter the administrator token configured on the server (LCP_ADMIN_TOKEN)." }));
  out.replaceChildren(spinner("loading…"));
  let contribs, jobs, models;
  try { [contribs, jobs, models] = await Promise.all([adminApi("/api/contributions"), adminApi("/api/training/jobs"), api("/api/models")]); }
  catch (e) { return out.replaceChildren(errorBox(e)); }
  const act = (fn) => async () => { try { await fn(); } catch (e) { out.prepend(errorBox(e)); return; } await refreshInfo(); adminPage(); };
  clearTimeout(poll);
  if (jobs.some((j) => j.status === "running")) poll = setTimeout(adminPage, 2000);
  const latest = jobs.find((j) => j.status === "succeeded");
  out.replaceChildren(
    h("h2", { text: "1. Data contributions" }),
    contribs.length ? table([{ k: "id", label: "id" }, { k: "uploaded_utc", label: "uploaded" }, { k: "source", label: "source" }, { k: "rows", label: "rows", n: true }, { k: "positives", label: "cases", n: true },
      { k: "status", label: "status" }, { k: "x", label: "action", f: (_, r) => r.status === "pending" ? h("span", { class: "row" },
        twoClick("Approve → snapshot", "Confirm approve", act(() => adminApi(`/api/contributions/${r.id}/approve`, { method: "POST", body: JSON.stringify({ note: "approved in admin UI" }) }))),
        twoClick("Reject", "Confirm reject (deletes data)", act(() => adminApi(`/api/contributions/${r.id}/reject`, { method: "POST", body: JSON.stringify({ note: "rejected in admin UI" }) }))))
        : r.status === "approved" ? h("button", { type: "button", text: "Train candidate", onclick: act(() => adminApi("/api/training/jobs", { method: "POST", body: JSON.stringify({ contribution: r.id }) })) }) : "–" }], contribs)
      : h("p", { class: "muted", text: "No contributions yet. Submit one under “Contribute data” (e.g. examples/demo/training_labelled.csv)." }),
    h("h2", { text: "2. Training jobs" }),
    jobs.length ? table([{ k: "id", label: "job" }, { k: "contribution", label: "contribution" }, { k: "status", label: "status", f: (v) => v === "running" ? spinner("running") : v },
      { k: "model_version", label: "candidate" }, { k: "created_utc", label: "started" }, { k: "finished_utc", label: "finished" }, { k: "log", label: "log", f: (v, r) => h("details", {}, h("summary", { text: `${v.length} steps` }), h("pre", { text: v.join("\n") + (r.error ? `\nERROR: ${r.error}` : "") })) }], jobs)
      : h("p", { class: "muted", text: "No training jobs. Only one can run at a time." }),
    latest ? h("div", { class: "card" }, h("h3", { text: `Experiment report: ${latest.model_version}` }),
      h("p", { class: "muted", text: `Snapshot-internal test part: ${latest.report.test_rows} rows, ${latest.report.test_cases} cases. C = ${latest.report.C}; threshold ${fmt(latest.report.threshold, 5)} chosen on the training part's OOF predictions.` }),
      table([{ k: "m", label: "metric" }, { k: "c", label: "candidate", n: true }, { k: "d", label: "deployed model, same rows", n: true }], [
        { m: "average precision (95% bootstrap CI)", c: fmt(latest.report.candidate_on_snapshot_test.ap) + ci(...(latest.report.candidate_on_snapshot_test.ap_ci95 || [])), d: fmt(latest.report.deployed_on_snapshot_test.ap) },
        { m: "AP difference, candidate − deployed (95% CI)", c: fmt(latest.report.candidate_on_snapshot_test.ap - latest.report.deployed_on_snapshot_test.ap) + ((ival) => (ival ? ` (95% ${fmt(ival[0])} to ${fmt(ival[1])})` : ""))(latest.report.candidate_on_snapshot_test.ap_minus_deployed_ci95), d: "" },
        { m: "no-skill (prevalence)", c: fmt(latest.report.candidate_on_snapshot_test.prevalence, 4), d: fmt(latest.report.deployed_on_snapshot_test.prevalence, 4) },
        { m: "ROC-AUC", c: fmt(latest.report.candidate_on_snapshot_test.roc_auc), d: fmt(latest.report.deployed_on_snapshot_test.roc_auc) },
        { m: "log loss", c: fmt(latest.report.candidate_on_snapshot_test.log_loss, 4), d: fmt(latest.report.deployed_on_snapshot_test.log_loss, 4) },
        { m: "calibration slope", c: fmt(latest.report.candidate_on_snapshot_test.cal_slope, 2), d: "–" },
        { m: "recall / precision at candidate threshold", c: `${fmt(latest.report.candidate_on_snapshot_test.at_threshold_recall, 2)} / ${fmt(latest.report.candidate_on_snapshot_test.at_threshold_precision, 3)}`, d: "–" },
        { m: "CV AP (5 folds, training part)", c: `${fmt(latest.report.cv.ap_mean)} ± ${fmt(latest.report.cv.ap_sd)}`, d: "–" }]),
      h("p", { class: "muted", text: "Exploratory evaluation only. A candidate trained on uploaded data describes that dataset's population; its score on a split of the same upload says nothing about NHIS adults. Intervals are row-bootstrap, conditional on this test part (no survey weights or design), and do not account for repeated uploads: re-submitting variants of the same data and keeping the best result overfits the test part. Approving and deploying here demonstrates a governed lifecycle, not a validated improvement; that would need a fixed, independently governed benchmark scored once for both models. Evidence for the approved model is under Performance." })) : null,
    h("h2", { text: "3. Model registry and version history" }),
    table([{ k: "model_version", label: "version" }, { k: "kind", label: "kind" }, { k: "status", label: "status", f: (v, r) => h("strong", { text: r.model_version === models.deployed ? `${v} (serving)` : v }) },
      { k: "training_rows", label: "train rows", f: int, n: true }, { k: "training_cases", label: "cases", f: int, n: true }, { k: "test_ap", label: "snapshot test AP", f: (v, r) => (v == null ? "–" : `${fmt(v)} (deployed ${fmt(r.deployed_test_ap)})`) },
      { k: "history", label: "history", f: (v) => h("details", {}, h("summary", { text: `${v.length} event${v.length === 1 ? "" : "s"}` }), h("ul", {}, v.map((x) => h("li", { text: `${x.at} ${x.status}${x.note ? " — " + x.note : ""}` })))) },
      { k: "x", label: "action", f: (_, r) => r.status === "evaluated" ? twoClick("Approve", "Confirm approve", act(() => adminApi(`/api/models/${encodeURIComponent(r.model_version)}/approve`, { method: "POST", body: JSON.stringify({ note: "approved in admin UI" }) })))
        : r.status === "approved" ? twoClick(r.kind === "baseline" ? "Roll back to this" : "Deploy", "Confirm: serve this model", act(() => adminApi(`/api/models/${encodeURIComponent(r.model_version)}/deploy`, { method: "POST", body: JSON.stringify({ note: "deployed in admin UI" }) }))) : "–" }],
    models.models, { hl: (r) => r.model_version === models.deployed }));
}

// ------------------------------------------------------------------------------------------- docs
function markdown(src) {
  const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (t) => esc(t).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/\[([^\]]+)\]\((https?:[^)]+)\)/g, '<a href="$2" rel="noopener">$1</a>').replace(/\[([^\]]+)\]\(([^)]+)\)/g, "$1");
  const lines = src.split(/\r?\n/); const out = []; let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (l.startsWith("```")) { const buf = []; i++; while (i < lines.length && !lines[i].startsWith("```")) buf.push(esc(lines[i++])); i++; out.push(`<pre>${buf.join("\n")}</pre>`); continue; }
    const hm = l.match(/^(#{1,4})\s+(.*)/); if (hm) { out.push(`<h${hm[1].length}>${inline(hm[2])}</h${hm[1].length}>`); i++; continue; }
    if (l.trim().startsWith("|")) { const rows = []; while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(lines[i++]); const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      const body = rows.filter((r, k) => !(k === 1 && /^[\s|:-]+$/.test(r))); out.push(`<div class="scroll"><table><thead><tr>${cells(body[0]).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${body.slice(1).map((r) => `<tr>${cells(r).map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`); continue; }
    if (/^\s*([-*]|\d+\.)\s+/.test(l)) { const items = []; while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) { let it = lines[i++].replace(/^\s*([-*]|\d+\.)\s+/, ""); while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*([-*]|\d+\.)\s+/.test(lines[i])) it += " " + lines[i++].trim(); items.push(`<li>${inline(it)}</li>`); } out.push(`<ul>${items.join("")}</ul>`); continue; }
    if (!l.trim()) { i++; continue; }
    const para = []; while (i < lines.length && lines[i].trim() && !/^(#|```|\s*\||\s*([-*]|\d+\.)\s)/.test(lines[i])) para.push(lines[i++]); out.push(`<p>${inline(para.join(" "))}</p>`);
  }
  return out.join("\n");
}
function docsPage() {
  const docs = { PLATFORM_GUIDE: "Website, API, upload and training guide", RARE_EVENT_REPORT: "Rare-event, threshold, calibration, ablation and fairness report", model_card: "Model card", methodology: "Methodology",
    REPRODUCIBILITY: "Reproducibility", TEMPORAL_VALIDATION_PROTOCOL: "Temporal validation protocol (not run)", REPORTING_CHECKLIST: "TRIPOD+AI checklist", FINAL_IMPLEMENTATION_AUDIT: "Implementation audit", PRE_SUBMISSION_AUDIT: "Pre-submission audit" };
  const out = $("#docs-out");
  const show = async (name) => {
    out.replaceChildren(spinner("loading…"));
    try {
      if (name === "dictionary") { const rows = await api("/api/data-dictionary"); return out.replaceChildren(h("h2", { text: "Data dictionary (midterm clean dataset)" }), table([{ k: "column", label: "column" }, { k: "meaning", label: "meaning" }, { k: "built_from", label: "NHIS source" }], rows)); }
      const r = await fetch(`/api/docs/${name}`); if (!r.ok) throw new Error("document not available in this deployment");
      out.innerHTML = markdown(await r.text());
    } catch (e) { out.replaceChildren(errorBox(e)); }
  };
  $("#docs-buttons").replaceChildren(...Object.entries(docs).map(([k, v]) => h("button", { type: "button", class: "secondary", text: v, onclick: () => show(k) })), h("button", { type: "button", class: "secondary", text: "Data dictionary", onclick: () => show("dictionary") }));
  show("PLATFORM_GUIDE");
}

// ------------------------------------------------------------------------------------------- routing
async function refreshInfo() {
  S.info = await api("/health");
  $("#model-pill").textContent = `serving ${S.info.model_version} · threshold ${fmt(S.info.threshold, 5)}`;
}
const PAGES = {
  overview: async () => $("#overview-body").replaceChildren(...(await overview())),
  performance: async () => $("#performance-body").replaceChildren(...(await performance())),
  predict: predictPage, document: documentPage, batch: batchPage, contribute: contributePage, admin: adminPage, docs: docsPage,
};
async function route() {
  const page = (location.hash || "#overview").slice(1);
  const name = PAGES[page] ? page : "overview";
  document.querySelectorAll("main > section").forEach((sec) => (sec.hidden = sec.id !== name));
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${name}`));
  if (!S.loaded[name] || name === "admin") {
    S.loaded[name] = true;
    try { await PAGES[name](); } catch (e) { document.getElementById(name).append(errorBox(e)); S.loaded[name] = false; }
  }
}
(async () => {
  try { [S.schema] = await Promise.all([api("/api/schema"), refreshInfo()]); }
  catch (e) { document.querySelector("main").prepend(errorBox(new Error("the API is not reachable: " + e.message))); return; }
  window.addEventListener("hashchange", route); route();
})();
