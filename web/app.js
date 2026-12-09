// DocSum: веб-форма. Данные из API выводятся только через textContent (без innerHTML) — защита от XSS.
"use strict";

const $ = (id) => document.getElementById(id);
const STATUS = {
  queued: ["в очереди", "b-run"], running: ["обрабатывается", "b-run"], ok: ["принят валидатором", "b-ok"],
  needs_manual_review: ["нужна ручная проверка", "b-warn"], rejected_input: ["файл отклонён", "b-bad"],
  api_unavailable: ["модель недоступна", "b-bad"],
};
const REVIEW = { pending: "ждёт проверки", approved: "подтверждено", edited: "исправлено проверяющим",
  rejected: "отклонено проверяющим", not_required: "проверка не обязательна", none: "" };
const FIELD = { parties: "Стороны", dates: "Даты", amounts: "Суммы", terms: "Сроки", obligations: "Обязательства" };

let token = sessionStorage.getItem("docsum-token") || "demo-alice";
let me = null, current = null, pages = {}, pollTimer = null;

function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of kids) if (c != null) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { ...(opts.headers || {}), Authorization: "Bearer " + token } });
  if (!r.ok) {
    let msg = r.status + "";
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return r;
}

function badge(status) {
  const [t, c] = STATUS[status] || [status, "b-run"];
  return el("span", { class: "badge " + c, text: t });
}

// --- пользователь и вкладки ---------------------------------------------------------------
async function init() {
  $("userSel").value = token;
  try {                                                  // выбранная модель переживает обновление страницы
    const m = sessionStorage.getItem("docsum-model");
    if (m && [...$("model").options].some((o) => o.value === m)) $("model").value = m;
  } catch (e) { /* хранилище недоступно — остаётся модель по умолчанию */ }
  $("model").addEventListener("change", () => {
    try { sessionStorage.setItem("docsum-model", $("model").value); } catch (e) { /* не критично */ }
  });
  $("userSel").addEventListener("change", () => {
    token = $("userSel").value; sessionStorage.setItem("docsum-token", token); current = null; boot();
  });
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  document.querySelectorAll("input[name=task]").forEach((r) => r.addEventListener("change", () => {
    $("question").hidden = taskValue() !== "qa"; $("question").required = taskValue() === "qa";
  }));
  $("file").addEventListener("change", () => { $("fileName").textContent = $("file").files[0]?.name || "Выберите файл"; });
  $("uploadForm").addEventListener("submit", submit);
  $("pageSel").addEventListener("change", () => showPage(+$("pageSel").value, null));
  $("btnApprove").addEventListener("click", () => decide("approve"));
  $("btnEdit").addEventListener("click", toggleEdit);
  $("btnReject").addEventListener("click", () => decide("reject"));
  $("btnJson").addEventListener("click", () => download("json"));
  $("btnDocx").addEventListener("click", () => download("docx"));
  const h = await (await fetch("/api/health")).json();
  $("versions").textContent = `v${h.versions.app} · промпт ${h.versions.prompt} · валидатор ${h.versions.validator}`;
  boot();
}

const taskValue = () => document.querySelector("input[name=task]:checked").value;

async function boot() {
  me = await (await api("/api/me")).json();
  const isRev = me.role === "reviewer";
  $("tabQueue").hidden = !isRev; $("tabMetrics").hidden = !isRev;
  showTab("work");
  $("detail").hidden = true; $("empty").hidden = false;
  await refreshJobs();
}

function showTab(name) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === name));
  if (name === "queue") refreshQueue();
  if (name === "metrics") refreshMetrics();
}

// --- задания ----------------------------------------------------------------------------------
function jobItem(j, onClick, withReasons) {
  const final = ["rejected_input", "api_unavailable"].includes(j.status);
  const li = el("li", { onclick: onClick },
    el("div", {}, el("div", { class: "name", text: j.filename || j.id }),
      el("div", { class: "sub", text: `${j.task === "qa" ? "вопрос" : "резюме"} · ${j.model} · ${j.owner}` +
        (REVIEW[j.review_state] && !final ? " · " + REVIEW[j.review_state] : "") }),
      withReasons && (j.reasons || []).length ? el("div", { class: "sub reasons", text: "Причины: " + j.reasons.join("; ") }) : null),
    badge(j.status));
  if (current && current.id === j.id) li.classList.add("sel");
  return li;
}

async function refreshJobs() {
  const list = await (await api("/api/jobs")).json();
  $("jobList").replaceChildren(...(list.length ? list.map((j) => jobItem(j, () => openJob(j.id)))
    : [el("li", { class: "muted small", text: "Пока нет заданий" })]));
  if (me.role === "reviewer") {
    const q = await (await api("/api/review/queue")).json();
    $("queueCount").textContent = q.length || "";
  }
}

async function refreshQueue() {
  const q = await (await api("/api/review/queue")).json();
  $("queueCount").textContent = q.length || "";
  $("queueList").replaceChildren(...(q.length ? q.map((j) => jobItem(j, () => { showTab("work"); openJob(j.id); }, true))
    : [el("li", { class: "muted small", text: "Очередь пуста" })]));
}

async function submit(ev) {
  ev.preventDefault();
  const f = $("file").files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f); fd.append("task", taskValue()); fd.append("question", $("question").value);
  fd.append("model", $("model").value);
  $("formMsg").className = "msg"; $("formMsg").textContent = "Отправка…";
  try {
    const r = await (await api("/api/jobs", { method: "POST", body: fd })).json();
    $("formMsg").className = "msg okm"; $("formMsg").textContent = "Задание принято, идёт обработка";
    await refreshJobs(); openJob(r.job_id);
  } catch (e) { $("formMsg").className = "msg err"; $("formMsg").textContent = e.message; }
}

async function openJob(id) {
  clearTimeout(pollTimer);
  const j = await (await api("/api/jobs/" + id)).json();
  current = j;
  render(j);
  refreshJobs();
  if (j.status === "queued" || j.status === "running") pollTimer = setTimeout(() => openJob(id), 1500);
}

// --- карточка результата -------------------------------------------------------------------
function render(j) {
  $("empty").hidden = true; $("detail").hidden = false;
  const o = j.outcome || {};
  if (!["queued", "running"].includes(j.status) && $("formMsg").className === "msg okm") $("formMsg").textContent = "";
  $("dTitle").textContent = j.filename || j.id;
  $("dMeta").textContent = `${j.task === "qa" ? "Вопрос: " + (j.question || "") : "Резюме и ключевые поля"} · модель ${j.model}` +
    ` · ${j.owner} · ${new Date(j.created * 1000).toLocaleString("ru-RU")}`;
  $("dStatus").replaceWith(Object.assign(badge(j.status), { id: "dStatus" }));

  const rr = o.review_reasons || [];
  const rev = $("dReview");
  rev.hidden = !(rr.length || ["approved", "edited", "rejected"].includes(j.review_state));
  rev.className = "banner" + (["approved", "edited"].includes(j.review_state) ? " done" : "");
  rev.replaceChildren(el("b", { text: REVIEW[j.review_state] ? REVIEW[j.review_state][0].toUpperCase() + REVIEW[j.review_state].slice(1) + ". " : "" }),
    rr.length ? "Причины проверки: " + rr.join("; ") + "." : "");
  $("dWarnings").replaceChildren(...(o.warnings || []).map((w) => el("li", { text: w })));
  const errs = o.errors || [];
  $("dErrors").hidden = !errs.length;
  $("dErrors").textContent = errs.length ? "Замечания валидатора:\n• " + errs.join("\n• ") : "";

  const u = o.usage || {}, t = o.timings || {};
  const stats = [];
  if (o.mode) stats.push("режим: " + o.mode);
  if (t.total != null) stats.push(`время: ${t.total.toFixed(2)} с`);
  if (t.llm != null) stats.push(`модель: ${t.llm.toFixed(2)} с`);
  if (u.llm_calls != null) stats.push(`вызовов модели: ${u.llm_calls}`);
  if (o.attempts) stats.push(`попыток: ${o.attempts}`);
  if (u.input_tokens != null) stats.push(`токены: ${u.input_tokens} / ${u.output_tokens}`);
  if (u.cost_usd != null) stats.push(`≈ $${u.cost_usd} по тарифу API`);
  if (o.cache_hit) stats.push("из кэша");
  if (o.doc && o.doc.n_pages) stats.push(`страниц: ${o.doc.n_pages}`);
  $("dStats").replaceChildren(...stats.map((s) => el("span", { class: "stat", text: s })));

  const res = j.final || o.result || (o.draft && !o.draft.parts ? o.draft : null);
  const ev = Object.fromEntries((o.evidence || []).map((e) => [e.item, e]));
  $("answerCard").hidden = !(j.task === "qa" && res);
  $("summaryCard").hidden = !(j.task !== "qa" && res);
  if (res && j.task === "qa") {
    $("answer").replaceChildren(res.answer || "", ...(res.pages || []).map((p) => el("span", { class: "chip", text: "стр. " + p })),
      checkMark(ev["answer"]));
    $("answer").onclick = () => showPage(quotePage(ev["answer"], res), ev["answer"] || res);
  } else if (res) {
    $("summary").replaceChildren(...(res.summary || []).map((s, i) => {
      const e = ev[`summary[${i}]`];
      const li = el("li", {}, s.text || "", ...(s.pages || []).map((p) => el("span", { class: "chip", text: "стр. " + p })), checkMark(e));
      li.addEventListener("click", () => {
        document.querySelectorAll(".summary li").forEach((x) => x.classList.remove("sel")); li.classList.add("sel");
        showPage(quotePage(e, s), e || s);
      });
      return li;
    }));
    const rows = [];
    for (const [k, items] of Object.entries(res.fields || {})) {
      (items || []).forEach((it, idx) => {
        const e = ev[`fields.${k}[${idx}]`];
        const tr = el("tr", {}, el("td", { text: FIELD[k] || k }), el("td", { text: it.value }),
          el("td", { text: (it.pages || []).join(", ") }), el("td", {}, checkMark(e)));
        tr.addEventListener("click", () => showPage(quotePage(e, it), e || it));
        rows.push(tr);
      });
    }
    $("fields").replaceChildren(...rows);
    const unc = (res.uncertain || []).filter((x) => typeof x === "string" && x.trim());
    $("uncertainBox").hidden = !unc.length;
    $("uncertain").replaceChildren(...unc.map((x) => el("li", { text: x })));
  }
  loadSource(j);
  const isRev = me.role === "reviewer";
  $("reviewCard").hidden = !(isRev && ["pending", "not_required"].includes(j.review_state) && j.outcome);
  $("btnApprove").disabled = !(o.status === "ok");
  $("editBox").hidden = true;
  $("editBox").value = JSON.stringify(res || {}, null, 2);
  $("reviewMsg").textContent = "";
  $("history").replaceChildren(...(j.reviews || []).map((r) => el("li", {
    text: `${new Date(r.created * 1000).toLocaleString("ru-RU")}: ${r.reviewer} — ${r.decision}` +
      (r.comment ? ` («${r.comment}»)` : "") + (r.notes && r.notes.length ? ` · замечаний валидатора: ${r.notes.length}` : "") })));
  if (!(j.reviews || []).length) $("history").replaceChildren(el("li", { class: "muted", text: "Решений пока нет" }));
  const blocked = ["pending", "rejected"].includes(j.review_state) || !res || o.status !== "ok" && !j.final;
  $("btnJson").disabled = blocked; $("btnDocx").disabled = blocked;
  $("exportMsg").textContent = blocked && j.outcome ? "Экспорт станет доступен после подтверждения проверяющим." : "";
}

function checkMark(e) {
  if (!e) return null;
  if (!e.quote_verified) return el("span", { class: "chk badc", text: "✗ цитата не найдена" });
  if (e.low_support) return el("span", { class: "chk weak", title: "доля слов предложения, найденных на странице", text: `⚠ опора ${Math.round(e.support * 100)}%` });
  if (e.support == null) return el("span", { class: "chk good", title: "цитата найдена на указанной странице", text: "✓ цитата" });
  return el("span", { class: "chk good", title: "цитата найдена на указанной странице", text: `✓ цитата, опора ${Math.round(e.support * 100)}%` });
}

async function loadSource(j) {
  if (!j.outcome || j.outcome.status === "rejected_input") { $("sourceCard").hidden = true; return; }
  if (loadSource.for === j.id) return;
  try {
    pages = await (await api(`/api/jobs/${j.id}/source`)).json();
    loadSource.for = j.id;
    $("pageSel").replaceChildren(...Object.keys(pages).map((p) => el("option", { value: p, text: "Страница " + p })));
    $("sourceCard").hidden = false;
    showPage(+Object.keys(pages)[0], null);
  } catch (_) { $("sourceCard").hidden = true; }
}

// Страница для показа: та, где валидатор нашёл цитату, иначе первая из указанных моделью.
function quotePage(e, item) {
  return (e && e.quote_page) || ((item && item.pages) || [])[0];
}

// Подсветка цитаты: нормализуем текст страницы и цитату одинаково, сохраняя соответствие позиций.
function normMap(s) {
  const out = [], idx = [];
  let prevSpace = false;
  for (let i = 0; i < s.length; i++) {
    let c = s[i].toLowerCase();
    if ("«»“”„\"'`‘’­".includes(c)) continue;
    if (c === "ё") c = "е";
    if ("–—‑".includes(c)) c = "-";
    if (/\s/.test(c)) { if (prevSpace) continue; c = " "; prevSpace = true; } else prevSpace = false;
    out.push(c); idx.push(i);
  }
  return [out.join(""), idx];
}

function showPage(p, item) {
  if (!p || !pages[String(p)]) { if (item) $("evidence").textContent = "Ссылки на страницу нет"; return; }
  $("pageSel").value = String(p);
  const text = pages[String(p)];
  const pre = $("pageText");
  // цитата с пропуском («…») подсвечивается по первому содержательному фрагменту
  let quote = item && item.quote ? (String(item.quote).split(/\.\.\.|…/).map((x) => x.trim())
    .find((x) => x.length >= 3) || "") : "";
  if (quote) {
    const [nt, map] = normMap(text);
    const [nq] = normMap(quote);
    const pos = nq.length >= 3 ? nt.indexOf(nq.trim()) : -1;
    if (pos >= 0) {
      const a = map[pos], b = map[pos + nq.trim().length - 1] + 1;
      pre.replaceChildren(text.slice(0, a), el("mark", { text: text.slice(a, b) }), text.slice(b));
      pre.querySelector("mark").scrollIntoView({ block: "center", behavior: "smooth" });
      $("evidence").textContent = `Цитата найдена на стр. ${p}` + (item.support != null ? ` · опора на текст ${Math.round(item.support * 100)}%` : "");
      return;
    }
    $("evidence").textContent = `Цитата «${quote.slice(0, 80)}…» на стр. ${p} не найдена`;
  } else {
    $("evidence").textContent = item ? "У пункта нет цитаты" : "";
  }
  pre.replaceChildren(text);
}

// --- проверка и экспорт ----------------------------------------------------------------------
function toggleEdit() {
  const box = $("editBox");
  if (box.hidden) { box.hidden = false; $("btnEdit").textContent = "Сохранить исправления"; return; }
  let edited;
  try { edited = JSON.parse(box.value); } catch (e) { $("reviewMsg").className = "msg err"; $("reviewMsg").textContent = "Неверный JSON: " + e.message; return; }
  decide("edit", edited).then(() => { $("btnEdit").textContent = "Исправить…"; });
}

async function decide(decision, edited) {
  const body = { decision, comment: $("comment").value, edited: edited || null };
  try {
    const r = await (await api(`/api/jobs/${current.id}/review`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
    $("reviewMsg").className = "msg okm";
    $("reviewMsg").textContent = "Решение сохранено" + (r.notes && r.notes.length ? `; замечания валидатора к исправлениям: ${r.notes.join("; ")}` : "");
    $("comment").value = "";
    openJob(current.id);
  } catch (e) { $("reviewMsg").className = "msg err"; $("reviewMsg").textContent = e.message; }
}

async function download(fmt) {
  try {
    const r = await api(`/api/jobs/${current.id}/export?fmt=${fmt}`);
    const blob = await r.blob();
    const a = el("a", { href: URL.createObjectURL(blob), download: `docsum_${current.id}.${fmt}` });
    document.body.append(a); a.click(); a.remove();
  } catch (e) { $("exportMsg").textContent = e.message; }
}

// --- мониторинг ------------------------------------------------------------------------------
async function refreshMetrics() {
  const m = await (await api("/api/metrics")).json();
  const pctf = (v) => (v == null ? "—" : Math.round(v * 100) + "%");
  const sec = (v) => (v == null ? "—" : v.toFixed(1));
  const tiles = [["запросов", m.requests], ["p50, с", sec(m.latency_p50_s)], ["p95, с", sec(m.latency_p95_s)],
    ["ручная проверка", pctf(m.manual_review_rate)], ["отклонено с 1-й попытки", pctf(m.first_attempt_reject_rate)],
    ["ошибки API", pctf(m.error_rate)], ["из кэша", pctf(m.cache_hit_rate)], ["токенов", m.tokens_total]];
  $("metricTiles").replaceChildren(...tiles.map(([k, v]) => el("div", { class: "tile" }, el("div", { class: "v", text: v }), el("div", { class: "k", text: k }))));
  $("alerts").replaceChildren(...(m.alerts.length ? m.alerts.map((a) => el("li", { text: `${a.metric}: ${a.value} > порога ${a.threshold}` }))
    : [el("li", { class: "muted", text: "Показатели в пределах порогов" })]));
  $("metricsRaw").textContent = JSON.stringify(m, null, 2);
}

document.addEventListener("DOMContentLoaded", init);
