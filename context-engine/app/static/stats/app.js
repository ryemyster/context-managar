"use strict";
// Dashboard page. Reads /api/overview, /api/series and /api/requests; draws with
// plain DOM and SVG. No outside code, so the page works under a strict CSP.

const RANGES = [["24h", "24 hours"], ["7d", "7 days"], ["30d", "30 days"], ["90d", "90 days"], ["all", "All"]];
const PERIOD_S = { "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400, "90d": 90 * 86400 };   // "all" has no start
const TABS = [["overview", "Overview"], ["savings", "Savings"], ["requests", "Requests"], ["agent", "Agent"], ["notes", "Notes"], ["quality", "Quality"], ["speed", "Speed"], ["system", "System"]];
const REFRESH_MS = 30000;
const GIVE_UP_MS = 60000;   // a request that hangs, such as after the Mac slept, must not stop the page for good
const DASH = "–";

const TOOL_NAMES = {
  investigate_codebase: "Code question", audit_issue: "Issue audit", review_diff: "Diff review", load_context: "Context bundle",
  find_in_code: "Code search", vector_search: "Meaning search", scan_directory: "Folder scan", summarize_file: "File summary",
  dependency_analysis: "Import graph", route_analysis: "Route list", draft_file: "Draft a file", scaffold_files: "Draft several files",
  store_context_note: "Save a note", read_file: "Read a file",
};
const HANDLERS = { script: "Script", agent: "Agent", model: "Model", search: "Search", older: "Not recorded" };
const OUTCOMES = {
  verified: ["Verified", "good"], completed: ["Completed", "good"], rejected: ["Rejected", "warning"],
  incomplete: ["Incomplete", "warning"], failed: ["Failed", "critical"],
};
const VERDICTS = { keep: "Useful, kept", done: "Done, forgotten", wrong: "Wrong" };
const REASONS = {
  verification_failed: "Failed the check", verification_unavailable: "Check didn't run", max_iterations: "Ran out of steps",
  timeout: "Ran out of time", model_error: "Model error", coverage_incomplete: "Skipped a required file", needs_detail: "Question too vague",
  final_answer: "No clear verdict", error: "Engine error", unknown: "Not recorded",
};
const COMPONENTS = {
  ollama_generation: "Ollama, answers", ollama_reasoning: "Ollama, reviews", ollama_embedding: "Ollama, search",
  supabase: "Supabase", vector_store: "Supabase vector search", artifact_store: "Saved results folder", repo_root: "Code folder",
};
const INDEXING = {
  supabase_upsert_chunk: "Save one chunk", supabase_already_indexed: "Check for a duplicate", supabase_upsert_batch: "Save chunks",
  supabase_path_hashes: "Look up saved chunks", supabase_delete_stale: "Remove old chunks", supabase_search: "Search",
  embed: "Convert one text", embed_batch: "Convert texts",
};

const $ = (id) => document.getElementById(id);
const PAGE = 50;
const PROBLEMS = "incomplete+failed";
const TOOL_STEPS = { read_file: "Read a file", grep: "Search for exact text", find_in_code: "Search the code", scan_directory: "List a folder", search_memory: "Look up past runs", compare_names: "Compare names with files", find_name: "Find every use", update_plan: "Plan", health_check: "Health check" };
// drill: what a chart click narrowed the request list to {from, to, agent, reason, label}
const state = { shown: PAGE, drill: null, range: pref("range", "7d"), tab: "overview", overview: null, series: null, requests: null, agent: null, node: "agent", loading: false };

function pref(key, fallback) { try { return localStorage.getItem("ce-stats-" + key) || fallback; } catch { return fallback; } }
function savePref(key, value) { try { localStorage.setItem("ce-stats-" + key, value); } catch { /* storage is off */ } }

// ── formatting ────────────────────────────────────────────────────────────────
const missing = (v) => v === null || v === undefined || Number.isNaN(v);
function compact(n) {
  if (missing(n)) return DASH;
  const abs = Math.abs(n), sign = n < 0 ? "−" : "";
  for (const [size, unit] of [[1e9, "B"], [1e6, "M"], [1e4, "K"]]) {
    if (abs >= size) return sign + (abs / (unit === "K" ? 1e3 : size)).toFixed(1).replace(/\.0$/, "") + unit;
  }
  return sign + Math.round(abs).toLocaleString();
}
function time(ms) {
  if (missing(ms)) return DASH;
  if (ms < 1000) return Math.round(ms) + " ms";
  const s = ms / 1000;
  if (s < 60) return (s < 10 ? s.toFixed(1).replace(/\.0$/, "") : Math.round(s)) + " s";
  const min = Math.floor(s / 60), rest = Math.round(s % 60);
  if (min >= 60) return (s / 3600).toFixed(1).replace(/\.0$/, "") + " h";
  return rest === 0 ? min + " min" : rest === 60 ? min + 1 + " min" : `${min} min ${rest} s`;
}
function bytes(v) {
  if (missing(v)) return DASH;
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return (v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)) + " " + units[i];
}
const percent = (v, digits = 0) => (missing(v) ? DASH : (v * 100).toFixed(digits) + "%");
// "every minute", "every 15 minutes"
const every = (seconds) => { const min = Math.round(seconds / 60); return min <= 1 ? "every minute" : min === 60 ? "every hour" : `every ${min} minutes`; };
const plural = (n, word) => `${compact(n)} ${word}${n === 1 ? "" : "s"}`;
function ago(ts) {
  if (!ts) return "never";
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 90) return "just now";
  if (s < 5400) return Math.round(s / 60) + " min ago";
  if (s < 172800) return Math.round(s / 3600) + " hours ago";
  return Math.round(s / 86400) + " days ago";
}
function date(ts, withTime) {
  const options = { month: "short", day: "numeric", ...(withTime ? { hour: "numeric", minute: "2-digit" } : {}) };
  return new Date(ts * 1000).toLocaleString(undefined, options);
}
const bucketDate = (ts) => date(ts, state.series.bucket_s < 86400);
const toolName = (name) => TOOL_NAMES[name] || name;

// ── DOM ───────────────────────────────────────────────────────────────────────
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "width") node.style.width = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.flat(Infinity).filter((child) => child !== null && child !== undefined));
  return node;
}
function svg(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
const fill = (id, ...nodes) => $(id).replaceChildren(...nodes.flat(Infinity).filter(Boolean));
const empty = (text) => el("div", { class: "empty", text });

// Status is always an icon shape plus a word, never color alone.
function icon(level) {
  const color = { good: "var(--good)", warning: "var(--warning)", critical: "var(--critical)" }[level] || "var(--neutral)";
  const mark = { good: "M4 7.2l2 2 4-4.4", warning: "M7 3.4v4.4M7 10.3v.1", critical: "M4.7 4.7l4.6 4.6M9.3 4.7l-4.6 4.6" }[level] || "M4.4 7h5.2";
  const node = svg("svg", { width: 14, height: 14, viewBox: "0 0 14 14", "aria-hidden": "true" });
  node.append(svg("circle", { cx: 7, cy: 7, r: 7, fill: color }),
    svg("path", { d: mark, fill: "none", stroke: level === "warning" ? "#191919" : "#ffffff", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round" }));
  return node;
}
const status = (level, text) => el("span", { class: "status" }, icon(level), el("span", { text }));

function table(headers, rows, none) {
  if (!rows.length) return empty(none || "Nothing recorded in this period.");
  const cell = (tag, value, i) => {
    const numeric = headers[i].startsWith("#");
    const node = el(tag, { class: numeric ? "num" : headers[i].startsWith("~") ? "wide" : null });
    node.append(value instanceof Node ? value : String(value));
    return node;
  };
  return el("table", {},
    el("thead", {}, el("tr", {}, headers.map((h, i) => cell("th", h.replace(/^[#~]/, ""), i)))),
    el("tbody", {}, rows.map((row) => el("tr", {}, row.map((value, i) => cell("td", value, i))))));
}
const tableView = (headers, rows) => el("details", {}, el("summary", { text: "Show as table" }), el("div", { class: "table-wrap" }, table(headers, rows)));

// better: "up" or "down", the direction that is good; omitted when neither is.
function delta(now, before, better, format = "ratio") {
  if (missing(now) || missing(before) || (format === "ratio" && !before)) return null;
  const change = format === "points" ? (now - before) * 100 : (now / before - 1) * 100;
  const size = Math.abs(change) >= 1000 ? "over 10×" : Math.round(Math.abs(change)) + (format !== "points" ? "%" : Math.round(Math.abs(change)) === 1 ? " point" : " points");
  const direction = Math.round(change) === 0 ? "same" : change > 0 ? "up" : "down";
  const tone = direction === "same" || !better ? "" : direction === better ? " up" : " down";
  const period = Object.fromEntries(RANGES)[state.range];
  return el("div", { class: "delta" + tone, text: direction === "same" ? `Same as the previous ${period}` : `${change > 0 ? "▲" : "▼"} ${size} vs previous ${period}` });
}
function tile(label, value, meta, { hero, change, span } = {}) {
  const shown = value instanceof Node ? el("div", { class: "value text" }, value) : el("div", { class: "value", text: value });
  return el("div", { class: `card tile ${span || "span-3"}${hero ? " hero" : ""}` },
    el("div", { class: "label", text: label }), shown, change, meta ? el("div", { class: "meta", text: meta }) : null);
}

// ── tooltip ───────────────────────────────────────────────────────────────────
function showTip(anchor, x, head, rows) {
  const tip = $("tooltip");
  tip.replaceChildren(el("div", { class: "tip-head", text: head }),
    ...rows.map((row) => el("div", { class: "tip-row" }, row.color ? el("span", { class: "key " + row.color }) : null, el("span", { text: row.name }), el("strong", { text: row.value }))));
  tip.style.display = "block";
  const box = anchor.getBoundingClientRect();
  let left = box.left + window.scrollX + x + 14;
  if (left + tip.offsetWidth > window.scrollX + document.documentElement.clientWidth - 8) left = box.left + window.scrollX + x - tip.offsetWidth - 14;
  tip.style.left = Math.max(8, left) + "px";
  tip.style.top = box.top + window.scrollY + 24 + "px";
}
const hideTip = () => { $("tooltip").style.display = "none"; };

// ── charts ────────────────────────────────────────────────────────────────────
const M = { top: 10, right: 12, bottom: 24, left: 56 };
function niceStep(value) {
  const size = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 2.5, 5, 10].map((n) => n * size).find((n) => n >= value);
}
function countStep(value) { return Math.max(1, Math.ceil(niceStep(Math.max(value, 1)))); }
function timeStep(value) {
  const steps = [50, 100, 250, 500, 1e3, 2e3, 5e3, 1e4, 15e3, 3e4, 6e4, 12e4, 3e5, 6e5, 9e5, 18e5, 36e5];
  return steps.find((n) => n >= value) || niceStep(value);
}
function plot(container, points, min, max, step, format, height = 220) {
  const width = Math.max(300, container.clientWidth || 600);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
  const w = width - M.left - M.right, h = height - M.top - M.bottom;
  const lowest = Math.floor(min / step) * step, highest = Math.max(Math.ceil(max / step) * step, lowest + step);
  const y = (v) => M.top + h - (h * (v - lowest)) / (highest - lowest);
  const axis = svg("g", { class: "axis" });
  for (let v = lowest; v <= highest + step / 2; v += step) {
    axis.append(svg("line", { x1: M.left, x2: width - M.right, y1: y(v), y2: y(v), class: Math.abs(v) < step / 2 ? "baseline" : "gridline" }));
    const text = svg("text", { x: M.left - 8, y: y(v) + 4, "text-anchor": "end" });
    text.textContent = Math.abs(v) < step / 2 ? "0" : format(v);
    axis.append(text);
  }
  const slot = w / points.length, x = (i) => M.left + slot * (i + 0.5);
  const every = Math.max(1, Math.ceil(points.length / Math.max(2, Math.floor(w / 96))));
  points.forEach((point, i) => {
    if ((points.length - 1 - i) % every) return;   // always label the latest period
    const text = svg("text", { x: x(i), y: height - 5, "text-anchor": "middle" });
    text.textContent = state.series.bucket_s < 86400 ? new Date(point.t * 1000).toLocaleTimeString(undefined, { hour: "numeric" }) : date(point.t);
    axis.append(text);
  });
  root.append(axis);
  const valueAt = (py) => lowest + ((M.top + h - py) / h) * (highest - lowest);
  return { root, width, height, h, slot, x, y, valueAt };
}
// One hover and keyboard target per period, over the full height of the plot.
// onPick(i, value) gets the clicked height as a value on the axis, or null from the keyboard.
function hits(p, container, points, describe, onPick) {
  points.forEach((point, i) => {
    const hit = svg("rect", { x: p.x(i) - p.slot / 2, y: M.top, width: p.slot, height: p.h, class: onPick ? "hit link" : "hit" });
    if (onPick) {
      hit.setAttribute("tabindex", "0");
      hit.setAttribute("role", "button");
      hit.setAttribute("aria-label", `Requests on ${bucketDate(point.t)}`);
      hit.addEventListener("click", (event) => {
        const box = p.root.getBoundingClientRect();
        onPick(i, p.valueAt(((event.clientY - box.top) * p.height) / box.height));
      });
      hit.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onPick(i, null); } });
    }
    const show = () => showTip(container, (p.x(i) * p.root.getBoundingClientRect().width) / p.width, bucketDate(point.t), describe(i));
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("pointerleave", hideTip);
    p.root.append(hit);
  });
}
const legend = (items, thin, onPick) => el("div", { class: "legend" }, items.map((s) => {
  const node = el(onPick ? "button" : "span", onPick ? { type: "button" } : {}, el("span", { class: `key ${s.color}${thin ? " thin" : ""}` }), s.name);
  if (onPick) node.addEventListener("click", () => onPick(s));
  return node;
}));

// series: [{name, color, values}]. Values may be below zero when there is one series.
// onPick(series or null, point or null) runs when a segment, a period or a legend entry is chosen.
function columns(id, points, series, { label, none, format = compact, step = countStep, onPick }) {
  const container = $(id);
  const totals = points.map((_, i) => series.reduce((sum, s) => sum + (s.values[i] || 0), 0));
  if (!totals.some(Boolean)) return fill(id, empty(none));
  const min = Math.min(0, ...totals), max = Math.max(0, ...totals);
  const p = plot(container, points, min, max, step((max - min) / 4), format);
  const width = Math.max(2, Math.min(24, p.slot - 2));
  points.forEach((_, i) => {
    const shown = series.filter((s) => s.values[i]);
    let base = 0;
    shown.forEach((s, n) => {
      const value = s.values[i], x = p.x(i) - width / 2, last = n === shown.length - 1;
      const from = p.y(base) - (n ? 2 : 0), to = p.y(base + value), up = value > 0 ? 1 : -1;
      const size = Math.max(0, (from - to) * up), r = last ? Math.min(4, width / 2, size) : 0;
      p.root.append(svg("path", {
        class: "fill-" + (value < 0 ? "orange" : s.color),
        d: `M${x},${from}V${to + r * up}Q${x},${to} ${x + r},${to}H${x + width - r}Q${x + width},${to} ${x + width},${to + r * up}V${from}Z`,
      }));
      base += value;
    });
  });
  hits(p, container, points, (i) => [
    ...series.map((s) => ({ name: s.name, color: s.color, value: format(s.values[i]) })),
    ...(series.length > 1 ? [{ name: "Total", value: format(totals[i]) }] : []),
  ], onPick && ((i, value) => {
    let top = 0;
    const picked = value === null ? null : series.find((s) => s.values[i] && value <= (top += s.values[i]));
    if (totals[i]) onPick(picked || null, points[i]);
  }));
  p.root.setAttribute("aria-label", label);
  fill(id, series.length > 1 ? legend(series, false, onPick && ((s) => onPick(s, null))) : null, p.root,
    tableView(["Period", ...series.map((s) => "#" + s.name)], points.map((point, i) => [bucketDate(point.t), ...series.map((s) => format(s.values[i]))])));
}

function lines(id, points, series, { label, none, format, step, wash }) {
  const container = $(id);
  const values = series.flatMap((s) => s.values).filter((v) => !missing(v));
  if (!values.length) return fill(id, empty(none));
  const max = Math.max(...values);
  const p = plot(container, points, 0, max, step(max / 4), format);
  series.forEach((s) => {
    // A period without data breaks the line: a line drawn across it would claim a value.
    const runs = [];
    s.values.forEach((v, i) => {
      if (missing(v)) return;
      if (i && !missing(s.values[i - 1])) runs[runs.length - 1].push(i);
      else runs.push([i]);
    });
    for (const run of runs) {
      const path = run.map((i, n) => `${n ? "L" : "M"}${p.x(i)},${p.y(s.values[i])}`).join("");
      if (wash && run.length > 1) p.root.append(svg("path", { class: "wash", d: `${path}L${p.x(run[run.length - 1])},${p.y(0)}L${p.x(run[0])},${p.y(0)}Z` }));
      p.root.append(svg("path", { class: `line line-${s.color}`, d: path }));
      if (run.length === 1) p.root.append(svg("circle", { class: `dot fill-${s.color}`, cx: p.x(run[0]), cy: p.y(s.values[run[0]]), r: 5 }));
    }
  });
  hits(p, container, points, (i) => series.map((s) => ({ name: s.name, color: s.color, value: format(s.values[i]) })));
  p.root.setAttribute("aria-label", label);
  fill(id, series.length > 1 ? legend(series, true) : null, p.root,
    tableView(["Period", ...series.map((s) => "#" + s.name)], points.map((point, i) => [bucketDate(point.t), ...series.map((s) => format(s.values[i]))])));
}

function bars(id, rows, none) {
  if (!rows.length) return fill(id, empty(none));
  const max = Math.max(...rows.map((row) => Math.abs(row.value || 0))) || 1;
  fill(id, rows.map((row) => {
    const node = el(row.onPick ? "button" : "div", { class: "bar-row", type: row.onPick ? "button" : null },
      el("div", { class: "bar-label", text: row.name, title: row.name }),
      el("div", { class: "bar-track" }, row.value ? el("div", { class: "bar-fill" + (row.value < 0 ? " negative" : ""), width: (100 * Math.abs(row.value)) / max + "%" }) : null),
      el("div", { class: "bar-value", text: compact(row.value) }));
    if (row.onPick) node.addEventListener("click", row.onPick);
    return node;
  }));
}

// ── tabs ──────────────────────────────────────────────────────────────────────
const recording = () => {
  const start = state.series.log_start;
  // Recording started before this period, so an empty figure means there was nothing to count.
  if (start && !state.series.summary.logged_questions && start < state.series.generated_at - (PERIOD_S[state.series.range] || Infinity)) return "No code questions in this period";
  return start ? `Recorded since ${date(start, true)}` : "Recording starts with the next request";
};

function renderOverview() {
  const { summary: s, previous: p, trend, attention, uptime } = state.series;
  const rates = ["rest", "mcp"].map((t) => uptime[t].uptime_pct).filter((v) => !missing(v));
  fill("overview-tiles",
    tile("Tokens saved for calling agents (estimate)", missing(s.saved_tokens) ? DASH : compact(s.saved_tokens),
      missing(s.saved_tokens) ? recording() : `${missing(s.saved_usd) ? "" : `About $${s.saved_usd.toFixed(2)}. `}From ${plural(s.saved_from, "request")}. ${recording()}.`,
      { hero: true, span: "span-6", change: delta(s.saved_tokens, p && p.saved_tokens, "up") }),
    tile("Requests", compact(s.requests), `${plural(s.questions, "code question")}`, { change: delta(s.requests, p && p.requests) }),
    tile("Agent answers verified", percent(s.verified_rate), `${s.agent_answers ? plural(s.agent_answers, "answer") : "No agent answers"}`, { change: delta(s.verified_rate, p && p.verified_rate, "up", "points") }),
    tile("Typical time to answer", time(s.question_p50_ms), "Code questions", { change: delta(s.question_p50_ms, p && p.question_p50_ms, "down") }),
    tile("Answered by script", percent(s.script_rate), s.logged_questions ? `${s.script_answers} of ${plural(s.logged_questions, "code question")}, no model needed` : recording(), { change: delta(s.script_rate, p && p.script_rate, "up", "points") }),
    tile("Requests that failed", percent(s.failed_rate, 1), plural(s.outcomes.failed, "request"), { change: delta(s.failed_rate, p && p.failed_rate, "down", "points") }),
    tile("Uptime", rates.length ? Math.min(...rates).toFixed(2) + "%" : DASH, `The lower of the two services, checked ${every(state.overview.poll.interval_s)}`));
  const sum = (names) => trend.map((b) => names.reduce((n, name) => n + b.outcomes[name], 0));
  columns("chart-requests", trend, [
    { name: "Answered", color: "blue", outcome: "verified+completed", values: sum(["verified", "completed"]) },
    { name: "Rejected or incomplete", color: "orange", outcome: "rejected+incomplete", values: sum(["rejected", "incomplete"]) },
    { name: "Failed", color: "violet", outcome: "failed", values: sum(["failed"]) },
  ], { label: "Requests over time by result", none: "No requests in this period.", onPick: (s, point) => drill({ outcome: s && s.outcome, point }) });
  fill("attention", attention.length ? attention.map((item) => {
    const button = el("button", { class: "alert", type: "button" }, icon(item.level), el("div", {}, el("strong", { text: item.title }), el("span", { text: item.detail.split(", ").map((part) => COMPONENTS[part] || part).join(", ") })));
    button.addEventListener("click", () => selectTab(item.tab));
    return button;
  }) : el("div", { class: "row" }, status("good", "Nothing needs attention")));
  bars("overview-tools", state.series.tools.slice(0, 8).map((t) => ({ name: toolName(t.name), value: t.requests, onPick: () => drill({ tool: t.name }) })), "No requests in this period.");
  const known = state.series.repos.filter((r) => r.name !== "unknown");
  const unknown = state.series.repos.find((r) => r.name === "unknown");
  $("repos-desc").textContent = unknown ? `${plural(unknown.requests, "request")} did not name a project.` : "Projects named in the requests.";
  bars("overview-repos", known.slice(0, 8).map((r) => ({ name: r.name, value: r.requests, onPick: () => drill({ search: r.name }) })), "No request named a project in this period.");
}

function renderSavings() {
  const { summary: s, previous: p, trend, tools } = state.series;
  const measured = !missing(s.saved_tokens);
  const local = missing(s.tokens_in) ? null : s.tokens_in + s.tokens_out;
  fill("savings-tiles",
    tile("Tokens saved (estimate)", compact(s.saved_tokens), missing(s.saved_usd) ? recording() : `About $${s.saved_usd.toFixed(2)} of input tokens`, { change: delta(s.saved_tokens, p && p.saved_tokens, "up") }),
    tile("Read for callers", measured ? compact(s.source_tokens) : DASH, "Tokens of code behind answers that held up"),
    tile("Sent back to callers", measured ? compact(s.returned_tokens) : DASH, "Tokens of answers, useful or not"),
    tile("Used by the local model", compact(local), missing(local) ? recording() : `${compact(s.tokens_in)} read, ${compact(s.tokens_out)} written, measured`));
  columns("chart-saved", trend, [{ name: "Tokens saved", color: "blue", values: trend.map((b) => b.saved_tokens) }],
    { label: "Estimated tokens saved over time", none: "No savings recorded in this period. " + recording() + "." });
  bars("saved-tools", tools.filter((t) => !missing(t.saved_tokens)).concat(tools.filter((t) => missing(t.saved_tokens))).slice(0, 8)
    .map((t) => ({ name: toolName(t.name), value: t.saved_tokens })), "No requests in this period.");
  columns("chart-local", trend, [
    { name: "Read", color: "blue", values: trend.map((b) => b.tokens_in) },
    { name: "Written", color: "orange", values: trend.map((b) => b.tokens_out) },
  ], { label: "Local model tokens over time", none: "No token counts in this period. " + recording() + "." });
}

// Open the request list, narrowed to what was clicked in a chart.
function drill({ outcome, point, agent, reason, tool, search, handler, source, client, step }) {
  handler = agent ? "agent" : handler;
  const label = [point && bucketDate(point.t), reason && (REASONS[reason] || reason), agent ? "agent answers" : handler && "answered by " + HANDLERS[handler].toLowerCase(),
    client !== undefined && "from " + clientName(client, source), client === undefined && source && "through " + source.toUpperCase(), step && "used: " + stepName(step)].filter(Boolean).join(", ");
  state.drill = label ? { from: point && point.t, to: point && point.t + state.series.bucket_s, handler, reason, source, client, step, label } : null;
  state.shown = PAGE;
  $("request-outcome").value = outcome || "";
  $("request-search").value = search || "";
  state.tool = tool || "";
  selectTab("requests");
}
function inDrill(r) {
  const d = state.drill;
  return !d || ((!d.from || (r.ts >= d.from && r.ts < d.to)) && (!d.handler || (r.handled_by || "older") === d.handler)
    && (!d.source || r.source === d.source) && (d.client === undefined || (r.client || null) === d.client) && (!d.step || r.steps_used.includes(d.step))
    && (!d.reason || ((r.reason || "unknown") === d.reason && !["verified", "completed"].includes(r.outcome))));
}

function renderRequests() {
  if (!state.requests) return;
  const { requests, total } = state.requests;
  const search = $("request-search").value.trim().toLowerCase(), outcome = $("request-outcome").value, tool = state.tool || "";
  const tools = [...new Set(requests.map((r) => r.tool))];
  if ($("request-tool").options.length !== tools.length + 1) {
    fill("request-tool", el("option", { value: "", text: "All types" }), tools.map((t) => el("option", { value: t, text: toolName(t) })));
  }
  $("request-tool").value = tools.includes(tool) ? tool : "";
  $("request-chip").hidden = !state.drill;
  $("request-chip").textContent = state.drill ? state.drill.label : "";
  const rows = requests.filter((r) => inDrill(r) && (!outcome || (outcome === "wrong" ? r.verdict === "wrong" : outcome.split("+").includes(r.outcome))) && (!$("request-tool").value || r.tool === $("request-tool").value)
    && (!search || [r.task, r.repo, toolName(r.tool), r.client].some((v) => v && v.toLowerCase().includes(search))));
  const more = rows.length > state.shown ? el("button", { class: "btn", type: "button", text: `Show ${Math.min(PAGE, rows.length - state.shown)} more` }) : null;
  if (more) more.addEventListener("click", () => { state.shown += PAGE; renderRequests(); });
  $("request-count").textContent = `${plural(rows.length, "request")}` + (total > requests.length ? `, from the latest ${requests.length} of ${compact(total)}` : "");
  const list = table(["When", "~Request", "Project", "Asked by", "Answered by", "Result", "#Time", "#Tokens saved"], rows.slice(0, state.shown).map((r) => {
    const [name, level] = OUTCOMES[r.outcome] || [r.outcome, "neutral"];
    const result = status(level, name);
    if (REASONS[r.reason] && !["verified", "completed"].includes(r.outcome)) result.title = REASONS[r.reason];
    const outcomeCell = r.verdict ? el("div", {}, result, el("div", { class: "sub", text: VERDICTS[r.verdict] })) : result;
    return [date(r.ts, true), el("div", {}, el("button", { class: "request-text", type: "button", text: r.task || toolName(r.tool) }), r.task ? el("div", { class: "sub", text: toolName(r.tool) }) : null),
      r.repo || DASH, r.client || (r.source ? r.source.toUpperCase() : DASH), HANDLERS[r.handled_by] || DASH, outcomeCell, time(r.duration_ms), compact(r.saved_tokens)];
  }), "No requests match. Try All results or a longer period.");
  list.querySelectorAll("tbody tr").forEach((row, i) => {
    row.className = "link-row";
    row.addEventListener("click", () => { if (!String(getSelection())) openTrace(rows[i].id); });
  });
  fill("request-table", list, more);
}

// ── agent map ─────────────────────────────────────────────────────────────────
const stepName = (name) => TOOL_STEPS[name] || name;
const clientName = (client, source) => client || (source === "mcp" ? "Unnamed MCP client" : "Scripts (REST)");
const ABOUT = {
  router: "Reads each request and sends it to the cheapest part that can answer it. List and exact-name questions go to a script; open questions go to the agent.",
  script: "Plain code that compares lists and finds exact names. No model, so its answers are exact.",
  agent: "The local model in a loop: choose a step, run a tool, repeat, then write an answer and check it.",
  model: "One set job for the local model, such as reviewing a diff. It does not choose its own steps.",
  search: "Lookups and saved notes that need no answer from a model.",
  older: "Requests from before the dashboard recorded who answered.",
  read_file: "Reads part of a file.", grep: "Finds exact text or a pattern.", find_in_code: "Finds lines that match a few words.",
  scan_directory: "Lists the files in a folder.", search_memory: "Looks for answers from past runs.", health_check: "Off unless a caller asks for it.",
  update_plan: "Off unless a caller asks for it.", "Choose the next step": "The model picks a tool, or decides it has enough.",
  compare_names: "Checks every name in a document against the files in a folder.", find_name: "Lists every line that uses one exact name.",
  "Write the answer": "The model writes the answer from what it read.", "Check the answer": "A second pass that compares the answer with what was read. It can be wrong.",
};
// Nodes by id: {id, column, name, count, parent, level, ...}. Children follow their parent's order.
function agentNodes() {
  const a = state.agent, health = state.overview.health, nodes = [];
  const add = (node) => { nodes.push(node); return node; };
  const probe = (key) => (health[key] ? (health[key].ok ? "good" : "critical") : null);
  const trouble = (failed, total) => (total >= 5 && failed / total > 0.2 ? "warning" : null);
  const total = a.sources.reduce((n, s) => n + s.requests, 0);
  for (const source of ["mcp", "rest"]) {
    const found = a.sources.find((s) => s.name === source);
    add({ id: source, column: 1, name: source === "mcp" ? "MCP" : "REST", count: found ? found.requests : 0, parent: "router", level: probe(source), stats: found, filter: { source } });
    const clients = a.clients.filter((c) => c.source === source);
    for (const c of clients.slice(0, 4)) {
      const client = c.name === "unknown" ? null : c.name;
      add({ id: `client:${source}:${c.name}`, column: 0, name: clientName(client, source), count: c.requests, parent: source, stats: c, filter: { client, source } });
    }
    if (!clients.length) add({ id: `client:${source}:none`, column: 0, name: "No callers yet", count: 0, parent: source });
  }
  add({ id: "router", column: 2, name: "Router", count: total, level: probe("rest") });
  for (const key of ["script", "agent", "model", "search"]) {
    const h = a.handlers[key];
    add({ id: key, column: 3, name: { script: "Script", agent: "Agent", model: "One-step model jobs", search: "Search and notes" }[key], count: h.requests || 0, parent: "router",
      level: trouble(h.problems, h.requests), stats: h.requests ? h : null, filter: { handler: key } });
    const steps = { agent: [...a.agent_steps, ...a.agent_tools], script: a.script_tools }[key];
    if (steps) {
      for (const s of steps) {
        add({ id: `step:${s.name}`, column: 4, name: stepName(s.name), count: s.calls, unit: "call", parent: key, level: trouble(s.failures, s.calls), step: s, about: s.name, filter: { handler: key, step: s.name } });
      }
    } else {
      for (const t of h.tools.slice(0, 5)) {
        add({ id: `tool:${key}:${t.name}`, column: 4, name: toolName(t.name), count: t.requests, parent: key, level: trouble(t.problems, t.requests), stats: t, filter: { handler: key, tool: t.name } });
      }
    }
  }
  return nodes;
}
function drawTree(nodes) {
  const W = 1160, BOX = 34, GAP = 8, widths = [190, 110, 120, 204, 214], lefts = [0, 246, 412, 590, 946], byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const top = 26;
  // Leaves get a row each; a parent sits in the middle of its children.
  let y = top;
  for (const parent of ["script", "agent", "model", "search"]) {
    const children = nodes.filter((n) => n.column === 4 && n.parent === parent);
    const start = y;
    for (const child of children) { child.y = y; y += BOX + GAP; }
    byId[parent].y = children.length ? (start + y - BOX - GAP) / 2 : y;
    if (!children.length) y += BOX + GAP;
    y += 12;
  }
  const height = y;
  const callers = nodes.filter((n) => n.column === 0);
  let c = (height - callers.length * (BOX + GAP)) / 2;
  for (const caller of callers) { caller.y = c; c += BOX + GAP; }
  for (const source of ["mcp", "rest"]) {
    const own = callers.filter((n) => n.parent === source);
    byId[source].y = own.reduce((sum, n) => sum + n.y, 0) / own.length;
  }
  byId.router.y = (byId.mcp.y + byId.rest.y) / 2;
  const root = svg("svg", { viewBox: `0 0 ${W} ${height}`, role: "group", "aria-label": "How requests travel through the engine" });
  ["Asked by", "Comes in through", "", "Answered by", "Steps and tools"].forEach((text, i) => {
    const node = svg("text", { x: lefts[i], y: 12, class: "column-name" });
    node.textContent = text;
    root.append(node);
  });
  const most = Math.max(1, ...nodes.map((n) => n.count));
  for (const n of nodes) {
    if (!n.parent) continue;
    const p = byId[n.parent], forward = n.column < p.column, [a, b] = forward ? [n, p] : [p, n];
    const x1 = lefts[a.column] + widths[a.column], x2 = lefts[b.column], y1 = a.y + BOX / 2, y2 = b.y + BOX / 2, mid = (x1 + x2) / 2;
    root.append(svg("path", { d: `M${x1},${y1}C${mid},${y1} ${mid},${y2} ${x2},${y2}`, class: `edge${n.count ? "" : " idle"}${n.id === state.node ? " on" : ""}`, "stroke-width": n.count ? 1.5 + 6 * Math.sqrt(n.count / most) : 1 }));
  }
  for (const n of nodes) {
    const g = svg("g", { class: `node${n.id === state.node ? " selected" : ""}${n.count ? "" : " idle"}`, transform: `translate(${lefts[n.column]},${n.y})`, tabindex: 0, role: "button",
      "aria-label": `${n.name}, ${plural(n.count, n.unit || "request")}${n.level && n.level !== "good" ? ", needs a look" : ""}` });
    const w = widths[n.column];
    g.append(svg("rect", { width: w, height: BOX, rx: 8 }));
    const name = svg("text", { x: n.level ? 30 : 12, y: 21.5, class: "name" }), count = svg("text", { x: w - 12, y: 21.5, "text-anchor": "end", class: "count" });
    const room = Math.floor((w - (n.level ? 30 : 12) - 24 - 7 * compact(n.count).length) / 6.8);
    name.textContent = n.name.length > room ? n.name.slice(0, room - 1) + "…" : n.name;
    count.textContent = compact(n.count);
    g.append(name, count);
    if (n.level) { const mark = icon(n.level); mark.setAttribute("x", 10); mark.setAttribute("y", 10); g.append(mark); }
    const pick = () => { state.node = n.id; renderAgent(); $("node-title").closest(".card").scrollIntoView({ block: "nearest", behavior: "smooth" }); };
    g.addEventListener("click", pick);
    g.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      pick();
      document.querySelector("#tree .selected").focus({ preventScroll: true });
    });
    root.append(g);
  }
  fill("tree", root);
}
function facts(rows) { return el("div", {}, rows.filter(([, value]) => value !== null && value !== undefined).map(([label, value]) => el("div", { class: "row" }, el("span", { text: label }), el("span", { class: "right" }, value)))); }
function nodeDetail(n) {
  const h = state.agent.harness, rows = [], s = n.stats, step = n.step;
  if (n.id === "mcp" || n.id === "rest") {
    const probe = state.overview.health[n.id];
    rows.push(["State", status(...serviceLevel(probe))], ["Response time", probe ? time(probe.latency_ms) : DASH]);
  }
  if (n.id === "agent") {
    rows.push(["State", h.running ? `Working${h.waiting ? `, ${h.waiting} waiting` : ""}` : "Idle"], ["Limits", `${h.max_steps} steps, ${h.max_repair_steps} more to fix a rejected answer, ${time(h.time_limit_s * 1000)}`],
      ["Can hold", missing(h.context_tokens) ? null : `${compact(h.context_tokens)} tokens at once`], ["Tool calls per question", missing(h.tool_calls_per_run) ? null : String(h.tool_calls_per_run)],
      ["Used memory of past runs", missing(h.memory_rate) ? null : percent(h.memory_rate)], ["Ran out of steps or time", compact(h.ran_out)]);
  }
  if (s) rows.push(["Requests", compact(s.requests)], ["Rejected, incomplete or failed", compact(s.problems)], ["Typical time", time(s.p50_ms)], ["Slowest 1 in 20", time(s.p95_ms)],
    ["Typical wait in line", missing(s.queue_ms) ? null : time(s.queue_ms)], ["Local tokens", missing(s.tokens_in) ? null : `${compact(s.tokens_in)} read, ${compact(s.tokens_out)} written`],
    ["Tokens saved", missing(s.saved_tokens) ? null : compact(s.saved_tokens)], ["Last used", ago(s.last_ts)]);
  if (step) rows.push(["Calls", compact(step.calls)], ["In how many questions", compact(step.requests)], ["No result or error", step.kind === "tool" || step.failures ? compact(step.failures) : null], ["Typical time", step.timed ? time(step.p50_ms) : "Recorded from now on"],
    ["Slowest 1 in 20", step.timed ? time(step.p95_ms) : null], ["Tokens", missing(step.tokens_in) ? null : `${compact(step.tokens_in)} read, ${compact(step.tokens_out)} written`], ["Last used", step.last_ts ? ago(step.last_ts) : "Not in this period"]);
  if (!rows.length) rows.push(["Requests", compact(n.count)]);
  const show = n.filter && n.count ? el("button", { class: "btn", type: "button", text: "Show these requests" }) : null;
  if (show) show.addEventListener("click", () => drill(n.filter));
  $("node-title").textContent = n.name;
  const about = ABOUT[n.about || n.id];
  fill("node-detail", about ? el("p", { class: "desc", text: about }) : null, facts(rows), show ? el("p", {}, show) : null);
}
function renderAgent() {
  if (!state.agent) return;
  const { harness: h, agent_tools, flows, handlers } = state.agent, done = Object.values(h.outcomes).reduce((n, v) => n + v, 0);
  fill("agent-tiles",
    tile("Agent right now", status(h.running ? "neutral" : "good", h.running ? "Working" : "Idle"), h.waiting ? `${plural(h.waiting, "question")} waiting` : "Nothing waiting"),
    tile("Answers that held up", percent(done ? (h.outcomes.verified || 0) / done : null), plural(done, "agent answer")),
    tile("Tool calls per question", missing(h.tool_calls_per_run) ? DASH : String(h.tool_calls_per_run), `Limit is ${h.max_steps} steps`),
    tile("Ran out of steps or time", compact(h.ran_out), `Of ${plural(done, "agent answer")}`));
  const nodes = agentNodes();
  if (!nodes.some((n) => n.id === state.node)) state.node = "agent";
  drawTree(nodes);
  nodeDetail(nodes.find((n) => n.id === state.node));
  $("agent-tools-desc").textContent = "Calls made while answering code questions, including older runs. Click one to see its requests.";
  bars("agent-tools", agent_tools.filter((t) => t.calls).sort((x, y) => y.calls - x.calls).map((t) => ({ name: stepName(t.name), value: t.calls, onPick: () => drill({ agent: true, step: t.name }) })), "No tool calls in this period.");
  const unknownCaller = handlers.agent.requests - state.requests.requests.filter((r) => r.handled_by === "agent" && r.source).length;
  $("tree-note").textContent = unknownCaller > 0 ? `The agent also answered ${plural(unknownCaller, "older question")} whose caller was not recorded, so its count is higher than the router's.` : "";
  const older = (handlers.older && handlers.older.requests) || 0;
  $("flows-desc").textContent = "From the question to the answer." + (older ? ` ${plural(older, "older request")} left out, because who answered was not recorded.` : "");
  fill("flows", table(["~Path", "Result", "#Requests", "#Typical time"], flows.map((f) => {
    const [name, level] = OUTCOMES[f.outcome] || [f.outcome, "neutral"];
    const path = [f.source ? clientName(f.client, f.source) : "Caller not recorded", f.source === "mcp" ? "MCP" : null, toolName(f.tool), HANDLERS[f.handled_by], ...f.steps.map(stepName).filter((s) => f.handled_by === "agent")];
    const link = el("button", { class: "request-text", type: "button", text: path.filter(Boolean).join(" → ") });
    link.addEventListener("click", () => drill({ outcome: f.outcome, tool: f.tool, handler: f.handled_by, ...(f.source ? { source: f.source, client: f.client } : {}) }));
    return [link, status(level, name), compact(f.requests), time(f.p50_ms)];
  }), "No recorded flows in this period."));
}

// ── one request ───────────────────────────────────────────────────────────────
function stepNode(step, timed) {
  const name = step.kind === "tool" ? stepName(step.name) : step.name;
  const tokens = missing(step.tokens_in) ? "" : `${compact(step.tokens_in)} read, ${compact(step.tokens_out)} written, `;
  let input = step.input;
  try { input = Object.entries(JSON.parse(step.input)).map(([k, v]) => `${k}: ${v}`).join(", "); } catch { /* cut short or not JSON */ }
  const output = step.kind === "tool" && step.output ? el("details", {}, el("summary", { text: "Result" }), el("pre", { class: "text", text: step.output })) : null;
  return el("div", { class: "step" },
    el("div", { class: "step-head" }, el("span", { class: "kind", text: { model: "Model", tool: "Tool", note: "Note" }[step.kind] }),
      step.ok === false ? status("warning", name) : el("span", { text: name }),
      timed && step.kind !== "note" ? el("span", { class: "right", text: tokens + time(step.ms) }) : null),
    input ? el("div", { class: "sub text", text: input }) : null,
    step.kind === "note" && step.output ? el("div", { class: "sub text", text: step.output }) : null, output);
}
async function openTrace(id) {
  const box = $("trace");
  fill("trace-body", empty("Loading…"));
  if (!box.open) box.showModal();
  let r;
  try { r = await get("/api/requests/" + encodeURIComponent(id)); } catch (error) { return fill("trace-body", empty(`Could not load this request: ${error.message}`)); }
  const [name, level] = OUTCOMES[r.outcome] || [r.outcome, "neutral"], timed = r.steps.some((s) => !missing(s.ms));
  const heading = (text) => el("h3", { text });
  const fact = (label, value) => (value === DASH || !value ? null : el("span", { text: `${label}: ${value}` }));
  $("trace-title").textContent = toolName(r.tool);
  fill("trace-body",
    el("div", { class: "facts" }, status(level, name), ["verified", "completed"].includes(r.outcome) ? null : fact("Why", REASONS[r.reason] || r.reason),
      fact("When", date(r.ts, true)), fact("Took", time(r.duration_ms)), r.queue_ms > 1000 ? fact("Waited in line", time(r.queue_ms)) : null,
      fact("Answered by", HANDLERS[r.handled_by]), fact("Asked by", r.client), fact("Project", r.repo),
      missing(r.tokens_in) || !r.model_calls ? null : fact("Local tokens", `${compact(r.tokens_in)} read, ${compact(r.tokens_out)} written`), fact("Tokens saved", compact(r.saved_tokens))),
    r.task ? [heading("Question"), el("p", { class: "text", text: r.task })] : null,
    r.check ? [heading("Automatic check"), status(r.check.passed ? "good" : "warning", r.check.passed ? "Passed" : r.check.passed === false ? "Rejected" : "Did not run"),
      r.check.reason ? el("p", { class: "text", text: r.check.reason }) : null,
      r.check.unsupported.length ? el("ul", { class: "plain" }, r.check.unsupported.map((claim) => el("li", { text: claim }))) : null] : null,
    r.verdict ? [heading("What the caller said"), status(r.verdict === "wrong" ? "critical" : "good", VERDICTS[r.verdict]), r.verdict_note ? el("p", { class: "text", text: r.verdict_note }) : null] : null,
    r.answer ? [heading("Answer"), el("pre", { class: "text", text: r.answer })] : null,
    r.steps.length ? [heading("Steps"), timed ? null : el("p", { class: "desc", text: "Recorded before step timings were kept, so only the tool calls are known." }), ...r.steps.map((s) => stepNode(s, timed))] : null,
    r.warnings && r.warnings.length ? [heading("Warnings"), el("ul", { class: "plain" }, r.warnings.map((w) => el("li", { text: w })))] : null,
    r.text_off ? empty("Question and answer text is turned off (METRICS_STORE_TASK_TEXT).") : !r.answer && !r.steps.length ? empty("Only the timing and result of this request were saved.") : null);
  box.scrollTop = 0;
}

function renderQuality() {
  const { summary: s, previous: p, trend, stop_reasons } = state.series;
  const total = (name) => trend.reduce((n, b) => n + b.answers[name], 0);
  fill("quality-tiles",
    tile("Agent answers verified", percent(s.verified_rate), plural(s.agent_answers, "agent answer"), { change: delta(s.verified_rate, p && p.verified_rate, "up", "points") }),
    tile("Rejected by the check", compact(total("rejected")), "Sent back with a warning"),
    tile("Incomplete", compact(total("incomplete")), "Stopped before a final answer"),
    tile("Answered by script", percent(s.script_rate), s.logged_questions ? "Exact answers, no model or check needed" : recording()));
  const c = s.closed, closed = c.keep + c.done + c.wrong;
  const wrong = el("button", { class: "btn", type: "button", text: "Show them" });
  wrong.addEventListener("click", () => drill({ outcome: "wrong" }));
  fill("verdict-tiles",
    tile("Answers callers accepted", percent(closed ? (c.keep + c.done) / closed : null), closed ? `Of ${plural(closed, "answer")} an agent reported on` : "Agents report with close_runs"),
    tile("Reported wrong", compact(c.wrong), "By the agent that asked"),
    tile("Passed the check but wrong", compact(s.verified_but_wrong), "The number that says how far to trust the check"),
    c.wrong ? tile("Wrong answers", wrong, "Open their traces to see why") : null);
  columns("chart-answers", trend, [["Verified", "blue", "verified"], ["Rejected", "orange", "rejected"], ["Failed", "violet", "failed"], ["Incomplete", "aqua", "incomplete"]]
    .map(([name, color, key]) => ({ name, color, outcome: key, values: trend.map((b) => b.answers[key]) })),
    { label: "Agent answers over time by result", none: "No agent answers in this period.", onPick: (s, point) => drill({ outcome: s && s.outcome, point, agent: true }) });
  bars("stop-reasons", stop_reasons.map(([reason, count]) => ({ name: REASONS[reason] || reason, value: count, onPick: () => drill({ agent: true, reason }) })), "Every agent answer was verified.");
}

function renderSpeed() {
  const { summary: s, previous: p, trend, tools, models } = state.series;
  const question = tools.find((t) => t.name === "investigate_codebase");
  const speeds = models.filter((m) => m.tokens_per_s);
  fill("speed-tiles",
    tile("Typical time to answer", time(s.question_p50_ms), plural(s.questions, "code question"), { change: delta(s.question_p50_ms, p && p.question_p50_ms, "down") }),
    tile("Slowest 1 in 20", time(s.question_p95_ms), "Took at least this long", { change: delta(s.question_p95_ms, p && p.question_p95_ms, "down") }),
    tile("Typical wait in line", time(question && question.queue_ms), question && !missing(question.queue_ms) ? "The model does one job at a time" : recording()),
    tile("Writing speed", speeds.length ? speeds[0].tokens_per_s + " tokens/s" : DASH, speeds.length ? speeds[0].model : recording()));
  lines("chart-speed", trend, [
    { name: "Typical", color: "blue", values: trend.map((b) => b.p50_ms) }, { name: "Slow", color: "orange", values: trend.map((b) => b.p95_ms) },
  ], { label: "Time to answer a code question", none: "No code questions in this period.", format: time, step: timeStep });
  fill("speed-tools", table(["Type", "#Requests", "#Typical", "#Slowest 1 in 20", "#Problems"],
    tools.map((t) => [toolName(t.name), compact(t.requests), time(t.p50_ms), time(t.p95_ms), compact(t.problems)])));
  fill("speed-models", table(["Model", "#Calls", "#Typical call", "#Slowest 1 in 20", "#Tokens read", "#Tokens written", "#Tokens/s", "#Slow starts", "#Timeouts", "#Errors"],
    models.map((m) => [m.model, compact(m.calls), time(m.p50_ms), time(m.p95_ms), compact(m.tokens_in), compact(m.tokens_out), missing(m.tokens_per_s) ? DASH : m.tokens_per_s, compact(m.cold_loads), compact(m.timeouts), compact(m.errors)])));
}

function serviceLevel(probe) { return !probe ? ["neutral", "Not checked yet"] : probe.ok ? ["good", "Up"] : ["critical", "Down"]; }

function renderSystem() {
  const { health, storage, stuck_runs, poll } = state.overview, { uptime, indexing, vector_rows } = state.series;
  const service = (label, key) => tile(label, status(...serviceLevel(health[key])),
    (missing(uptime[key].uptime_pct) ? "" : uptime[key].uptime_pct.toFixed(2) + "% uptime. ") + `Checked ${every(poll.interval_s)}, last ${ago(health[key] && health[key].checked_at)}`);
  const limit = storage.artifacts_max_mb * 1048576;
  fill("system-tiles", service("REST service", "rest"), service("MCP service", "mcp"),
    tile("Unfinished runs", compact(stuck_runs.length), "Started over an hour ago, never ended"),
    tile("Disk free", bytes(storage.disk.free_bytes), storage.disk.total_bytes ? "of " + bytes(storage.disk.total_bytes) : ""));
  const deep = health.rest_deep, parts = Object.entries((deep && deep.detail && deep.detail.components) || {});
  $("components-desc").textContent = deep ? `Checked ${every(poll.deep_interval_s)}, last ${ago(deep.checked_at)}.` : "Waiting for the first full check.";
  fill("components", table(["Connection", "Status", "Model", "#Response"], parts.map(([name, part]) =>
    [COMPONENTS[name] || name, status(part.ok ? "good" : "critical", part.ok ? "Connected" : "Failing"), part.model || DASH, time(part.latency_ms)]), deep ? "The full check failed." : "No check yet."));
  fill("clients", table(["Agent", "Last request", "#Requests", "#Problems"], state.series.clients.map((c) =>
    [c.name === "unknown" ? "Scripts and tools without a name" : c.name, ago(c.last_ts), compact(c.requests), compact(c.problems)]), "No requests with a recorded sender in this period. " + recording() + "."));
  const database = deep && deep.detail && deep.detail.database;
  const newest = (t) => (t.newest ? ago(Date.parse(t.newest.replace(" ", "T") + (/[Z+]/.test(t.newest.slice(10)) ? "" : "Z")) / 1000) : DASH);
  $("database-desc").textContent = "Supabase, the cloud database used for search. " + (deep ? `Counted ${every(poll.deep_interval_s)}, last ${ago(deep.checked_at)}.` : "")
   ;
  fill("database", table(["Table", "~Holds", "#Rows", "#Data", "#Search index", "Newest row", "Status"], database ? [["code", "Code and curated notes, used by every search"], ["archive", "Past agent runs and reports, used as the agent's memory"]]
    .map(([key, holds]) => [database[key].table, holds, compact(database[key].rows), bytes(database[key].data_bytes), bytes(database[key].index_bytes), newest(database[key]), status("good", "Readable")]) : [],
    deep && deep.detail && deep.detail.components && deep.detail.components.vector_store && !deep.detail.components.vector_store.ok ? "The database could not be read." : "Table counts arrive with the next full check."));
  const room = state.series.database;
  if (room && !missing(room.used_bytes) && room.limit_bytes) {
    const level = room.used_rate >= 0.95 ? "critical" : room.used_rate >= 0.8 ? "warning" : "good";
    const spare = room.reusable_bytes > 10 * 1048576 ? ` About ${bytes(room.reusable_bytes)} of that is empty space left by deleted rows, which new rows will fill first.` : "";
    const left = missing(room.days_left) ? "" : room.days_left > 730 ? " At this rate it lasts more than two years." : ` At this rate it is full in about ${plural(room.days_left, "day")}.`;
    fill("database-meter", status(level, `${bytes(room.used_bytes)} of ${bytes(room.limit_bytes)} used, ${percent(room.used_rate)}`),
      el("div", { class: "meter " + level, role: "meter", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(room.used_rate * 100), "aria-label": "Database space used" }, el("div", { width: Math.min(100, room.used_rate * 100) + "%" })),
      el("div", { class: "sub", text: (missing(room.growth_bytes_per_day) ? "" : `Grows about ${bytes(room.growth_bytes_per_day)} on a typical day.${left}${spare} `) + "Warns at 80%. The limit is SUPABASE_DB_LIMIT_MB." }));
  } else fill("database-meter");
  const kinds = (room && room.throwaway) || [];
  $("purge-desc").textContent = "Throwaway rows can be cleared. Curated notes, issue audits, project files and runs an agent marked keep are always kept. Counted about once an hour.";
  fill("purge", table(["Kind", "#Rows", "#Over 30 days", "#Over 90 days", "#Space (estimate)"], [
    ...kinds.map((k) => [k.kind, compact(k.rows), compact(k.older["30"]), compact(k.older["90"]), bytes(k.bytes)]),
    ...(kinds.length ? [["Always kept", compact(room.kept_rows), DASH, DASH, DASH]] : [])], "Counts arrive with the next full check."),
    kinds.length ? el("p", { class: "sub" }, `Clearing what is over 30 days old frees about ${bytes(room.throwaway_old_bytes)}. To preview it: `, el("code", { text: "bash scripts/purge-archive.sh" })) : null);
  lines("chart-database", state.series.database_sizes, [{ name: "Size", color: "blue", values: state.series.database_sizes.map((r) => r.bytes) }],
    { label: "Database size over time", none: "No size recorded in this period.", format: bytes, step: (v) => 2 ** Math.ceil(Math.log2(Math.max(v, 1))), wash: true });
  const kept = Object.entries((deep && deep.detail && deep.detail.indexed_projects) || {});
  fill("freshness", kept.length ? table(["Kept up to date", "Last indexed", "Last checked", "Status"], kept.map(([name, p]) =>
    [name, ago(p.indexed_at), ago(p.checked_at), p.problem ? status("warning", p.problem) : status("good", "Up to date")]), "") : el("p", { class: "sub" }, "No project is kept up to date yet. Index one to start: ", el("code", { text: "bash scripts/index.sh owner/repo" })));
  bars("projects", ((database && database.projects) || []).map((p) => ({ name: p.name, value: p.rows })), "Counts arrive with the next full check.");
  const outages = ["rest", "mcp"].flatMap((t) => uptime[t].incidents.map((x) => ({ ...x, service: t.toUpperCase() }))).sort((a, b) => b.started_at - a.started_at);
  fill("outages", table(["Service", "Started", "#Lasted"], outages.slice(0, 10).map((x) => [x.service, date(x.started_at, true), x.ended_at ? time((x.ended_at - x.started_at) * 1000) : "Ongoing"]), "No outages in this period."),
    outages.length > 10 ? el("p", { class: "sub", text: `Latest 10 of ${outages.length}.` }) : null);
  lines("chart-vector-rows", vector_rows, [{ name: "Rows", color: "blue", values: vector_rows.map((r) => r.rows) }],
    { label: "Rows in the search table over time", none: "No full check in this period.", format: compact, step: countStep, wash: true });
  fill("indexing", table(["Step", "#Calls", "#Typical", "#Slowest 1 in 20", "#Failures"], indexing.map((x) => [INDEXING[x.key] || x.key, compact(x.calls), time(x.p50_ms), time(x.p95_ms), compact(x.failures)])));
  const logs = Object.values(storage.log_bytes).reduce((sum, v) => sum + (v || 0), 0);
  fill("storage", table(["What", "#Size", "~Notes"], [
    ["Saved results", bytes(storage.artifacts_total_bytes), limit ? `Limit ${storage.artifacts_max_mb} MB, oldest deleted first. ${plural(storage.records, "record")}, growing ${bytes(storage.record_bytes_per_day_30d)} a day.` : `${plural(storage.records, "record")}, no size limit.`],
    ["Metrics", bytes(storage.metrics_db_bytes), (storage.metrics_since ? `Since ${date(storage.metrics_since)}. ` : "") + (storage.metrics_dropped ? `${plural(storage.metrics_dropped, "sample")} lost.` : "Nothing lost.")],
    ["Logs", bytes(logs), "All three services"],
  ]));
}

// ── notes ─────────────────────────────────────────────────────────────────────
const NOTE_STATES = { active: ["In search", "good"], replaced: ["Replaced", "neutral"], archived: ["Archived", "neutral"], expired: ["Expired", "neutral"] };
const isoDate = (text) => (text ? date(Date.parse(text) / 1000) : DASH);
function renderNotes() {
  const { notes, counts } = state.notes, search = $("note-search").value.trim().toLowerCase(), wanted = $("note-state").value, repo = $("note-repo").value;
  const repos = [...new Set(notes.map((n) => n.repo))].sort();
  fill("note-repo", el("option", { value: "", text: "All projects" }), repos.map((name) => el("option", { value: name, text: name })));
  $("note-repo").value = repos.includes(repo) ? repo : "";
  fill("note-tiles", Object.entries(NOTE_STATES).map(([key, [name]]) => tile(name, compact(counts[key]), { active: "Found by every search", replaced: "A newer version took over", archived: "Set aside by an agent", expired: "Past their end date" }[key])));
  const rows = notes.filter((n) => (!wanted || n.state === wanted) && (!$("note-repo").value || n.repo === $("note-repo").value)
    && (!search || [n.title, n.repo, n.source, n.excerpt, ...n.tags].some((v) => v.toLowerCase().includes(search))));
  $("note-count").textContent = plural(rows.length, "note");
  const list = table(["Saved", "~Note", "Project", "Scope", "Ends", "Status"], rows.slice(0, 200).map((n) =>
    [isoDate(n.created_at), el("div", {}, el("button", { class: "request-text", type: "button", text: n.title }), n.tags.length ? el("div", { class: "sub", text: n.tags.join(", ") }) : null),
      n.repo, n.scope, isoDate(n.expires_at), status(NOTE_STATES[n.state][1], NOTE_STATES[n.state][0])]), "No notes match.");
  list.querySelectorAll("tbody tr").forEach((row, i) => {
    row.className = "link-row";
    row.addEventListener("click", () => { if (!String(getSelection())) openNote(rows[i].id); });
  });
  fill("note-table", list, rows.length > 200 ? el("p", { class: "sub", text: "Showing the newest 200. Search to narrow the list." }) : null);
}
async function openNote(id) {
  const box = $("trace");
  $("trace-title").textContent = "Note";
  fill("trace-body", empty("Loading…"));
  if (!box.open) box.showModal();
  let n;
  try { n = await get("/api/notes/" + encodeURIComponent(id)); } catch (error) { return fill("trace-body", empty(`Could not load this note: ${error.message}`)); }
  const fact = (label, value) => (value && value !== DASH ? el("span", { text: `${label}: ${value}` }) : null);
  const other = (label, to) => { const link = el("button", { class: "btn", type: "button", text: label }); link.addEventListener("click", () => openNote(to)); return link; };
  $("trace-title").textContent = n.title;
  fill("trace-body", el("div", { class: "facts" }, status(NOTE_STATES[n.state][1], NOTE_STATES[n.state][0]), fact("Project", n.repo), fact("Scope", n.scope), fact("Saved", isoDate(n.created_at)),
    fact("Ends", isoDate(n.expires_at)), fact("Source", n.source), fact("Tags", n.tags.join(", ")), fact("Reason", n.reason), fact("Id", n.id)),
    n.replaced_by ? other("Open the newer version", n.replaced_by) : null, n.replaces ? other("Open the version before it", n.replaces) : null,
    el("pre", { class: "text", text: n.content }));
  box.scrollTop = 0;
}

const RENDER = { overview: renderOverview, savings: renderSavings, requests: renderRequests, agent: renderAgent, notes: renderNotes, quality: renderQuality, speed: renderSpeed, system: renderSystem };
const NEEDS = { requests: "requests", agent: "agent", notes: "notes" };   // the other tabs use overview and series only
function render() {
  const waiting = !state.overview || !state.series || (NEEDS[state.tab] && !state[NEEDS[state.tab]]);
  $("waiting").hidden = !waiting;
  if (waiting) return;
  const { health } = state.overview;
  const down = ["rest", "mcp", "rest_deep"].filter((t) => health[t] && !health[t].ok);
  fill("service-status", !health.rest ? status("neutral", "Not checked yet") : down.length ? status("critical", down.includes("rest") || down.includes("mcp") ? "A service is down" : "A dependency is failing") : status("good", "All services up"));
  $("subtitle").textContent = "Updated " + new Date(state.series.generated_at * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" }) + `, refreshes every ${REFRESH_MS / 1000} seconds`;
  RENDER[state.tab]();   // charts measure their width, so only the visible tab is drawn
}

function selectTab(name, focus) {
  if (!RENDER[name]) name = "overview";
  state.tab = name;
  for (const [key] of TABS) {
    const on = key === name;
    $("panel-" + key).hidden = !on;
    $("tab-" + key).setAttribute("aria-selected", String(on));
    $("tab-" + key).tabIndex = on ? 0 : -1;
  }
  if (focus) $("tab-" + name).focus();
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  hideTip();
  render();
}

async function get(path) {
  const response = await fetch(path, { signal: AbortSignal.timeout(GIVE_UP_MS) });
  if (!response.ok) throw new Error("the server answered " + response.status);
  return response.json();
}
async function load() {
  // The page may have been asleep, with its timers stopped: a load that is too old no longer counts.
  if (state.loading && Date.now() - state.loading < GIVE_UP_MS + 5000) return;
  const started = state.loading = Date.now();
  $("app").classList.add("loading");
  const range = state.range;
  const query = "?range=" + encodeURIComponent(range), failed = [];
  if (!state.series) $("subtitle").textContent = "Loading…";
  // Each part is drawn when it arrives, and one that fails leaves the others alone.
  await Promise.all(Object.entries({
    overview: "/api/overview", series: `/api/series${query}&utc_offset_min=${-new Date().getTimezoneOffset()}`,
    requests: `/api/requests${query}&limit=1000`, agent: "/api/agent" + query, notes: "/api/notes",
  }).map(async ([part, path]) => {
    try {
      const data = await get(path);
      if (state.loading !== started) return;
      state[part] = data;
      render();
    } catch (error) {
      failed.push(`${part} (${error.name === "TimeoutError" ? "no answer" : error.message})`);
    }
  }));
  if (state.loading !== started) return;   // a newer load has taken over
  state.loading = 0;
  $("app").classList.remove("loading");
  if (failed.length) $("subtitle").textContent = `Could not load: ${failed.join(", ")}. Trying again every ${REFRESH_MS / 1000} seconds.`;
  if (range !== state.range) load();   // the period changed while this was loading
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme").textContent = theme === "dark" ? "Light" : "Dark";
}

if (!RANGES.some(([key]) => key === state.range)) state.range = "7d";
applyTheme(pref("theme", matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  savePref("theme", next);
  applyTheme(next);
});
fill("ranges", RANGES.map(([key, name]) => {
  const button = el("button", { type: "button", text: name, "aria-pressed": String(key === state.range) });
  button.addEventListener("click", () => {
    state.range = key;
    state.drill = null;   // the clicked day may be outside the new period
    savePref("range", key);
    for (const other of $("ranges").children) other.setAttribute("aria-pressed", String(other === button));
    load();
  });
  return button;
}));
fill("tabs", TABS.map(([key, name], i) => {
  const button = el("button", { type: "button", role: "tab", id: "tab-" + key, "aria-controls": "panel-" + key, text: name });
  button.addEventListener("click", () => selectTab(key));
  button.addEventListener("keydown", (event) => {
    const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (move) selectTab(TABS[(i + move + TABS.length) % TABS.length][0], true);
  });
  return button;
}));
fill("request-outcome", el("option", { value: PROBLEMS, text: "Incomplete and failed" }), el("option", { value: "", text: "All results" }),
  el("option", { value: "verified+completed", text: "Answered" }), el("option", { value: "rejected+incomplete", text: "Rejected or incomplete" }), el("option", { value: "wrong", text: "Reported wrong" }), Object.entries(OUTCOMES).map(([key, [name]]) => el("option", { value: key, text: name })));
for (const id of ["request-search", "request-outcome", "request-tool"]) $(id).addEventListener("input", () => { state.shown = PAGE; state.tool = $("request-tool").value; renderRequests(); });
fill("note-state", el("option", { value: "active", text: "In search" }), el("option", { value: "", text: "All notes" }), ["replaced", "archived", "expired"].map((key) => el("option", { value: key, text: NOTE_STATES[key][0] })));
for (const id of ["note-search", "note-state", "note-repo"]) $(id).addEventListener("input", renderNotes);
$("request-chip").addEventListener("click", () => { state.drill = null; state.shown = PAGE; renderRequests(); });
$("trace-close").addEventListener("click", () => $("trace").close());
$("trace").addEventListener("click", (event) => { if (event.target === $("trace")) $("trace").close(); });
window.addEventListener("hashchange", () => selectTab(location.hash.slice(1)));
let resizing;
window.addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(render, 150); });
selectTab(location.hash.slice(1));
load();
setInterval(load, REFRESH_MS);
document.addEventListener("visibilitychange", () => { if (!document.hidden) load(); });   // browsers slow down hidden tabs
