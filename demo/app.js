"use strict";

const $ = (id) => document.getElementById(id);
const methodNames = { B2: "DEER", branch_six: "Bộ ước lượng sáu lượt" };
const stageNames = ["Sinh đoạn", "Thăm dò", "Trả lời", "Điều khiển"];
const reasonNames = {
  funded: "Cấp tiếp", policy: "Dừng theo chính sách", budget: "Dừng vì thiếu quỹ", cap: "Chạm giới hạn đoạn",
};
const pointNames = {
  marker: "Mốc chuyển ý", length: "Chạm giới hạn đoạn", eos: "Kết thúc sinh",
  natural_end: "Kết thúc tự nhiên", truncated: "Chạm trần chuỗi",
};
const format = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 2 });
const integer = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 0 });
const pct = (value) => `${format.format(value)}%`;
const seconds = (value) => `${format.format(value)} giây`;
const fmt = (value) => integer.format(value);

let data = globalThis.defaultReplay;
let seedIndex = 0;
let step = 0;
let timer = null;
let openedSegment = new Set();
let selectedQuestion = null;

function el(tag, value = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
}

function metric(label, value) {
  const entry = el("div", "", "metric");
  entry.append(el("span", label), el("strong", value));
  return entry;
}

function table(headers, rows) {
  const wrapper = el("div", "", "decision-table");
  const result = el("table");
  const head = result.createTHead().insertRow();
  headers.forEach((label) => head.append(el("th", label)));
  const body = result.createTBody();
  rows.forEach((values) => {
    const line = body.insertRow();
    values.forEach((value) => line.append(el("td", String(value))));
  });
  wrapper.append(result);
  return wrapper;
}

function selectedSeed() {
  return data.seeds[seedIndex];
}

function length() {
  return Math.max(...selectedSeed().runs.map((run) => run.rounds.length));
}

function shortageRound() {
  const indexes = selectedSeed().runs
    .map((run) => run.rounds.findIndex((frame) => frame.decisions?.some((d) => d.reason === "budget")))
    .filter((index) => index >= 0);
  return indexes.length ? Math.min(...indexes) + 1 : 0;
}

function phaseBars(panel, frame) {
  const stages = el("div", "", "stages");
  const total = frame.seconds.reduce((sum, segment) => sum + segment, 0);
  for (const [index, name] of stageNames.entries()) {
    const phase = el("div", "", "stage");
    const track = el("div", "", "stage-track");
    const bar = el("div", "", "stage-bar");
    bar.style.width = `${total ? (100 * frame.seconds[index]) / total : 0}%`;
    track.append(bar);
    phase.append(el("span", name), track, el("span", format.format(frame.seconds[index])));
    stages.append(phase);
  }
  panel.append(el("h3", "Thời gian của vòng (giây)"), stages);
}

function traceDetails(panel, run, frame, seen) {
  const tokens = frame.costsAfter;
  const metrics = el("div", "", "metrics");
  metrics.append(
    metric("Token đã dùng", fmt(frame.spentAfter)),
    metric("Còn cấp được đầu vòng", fmt(frame.availableBefore)),
    metric("Dự trữ đầu vòng", fmt(frame.reservedBefore)),
    metric("Câu đã trả lời", fmt(seen.reduce((total, item) => total + (item.completed?.length ?? 0), 0))),
    metric("Token suy luận", fmt(tokens.think)),
    metric("Token thăm dò", fmt(tokens.probe_prompt + tokens.probe_output)),
    metric("Token trả lời", fmt(tokens.answer_prompt + tokens.answer_output)),
  );
  panel.append(metrics, table(
    ["Câu", "Xin thêm", "Được cấp", "Điểm ưu tiên", "Quyết định"],
    frame.decisions.map((entry) => [
      entry.qid, fmt(entry.requested), fmt(entry.granted),
      entry.priority === null ? "—" : entry.priority.toExponential(2), reasonNames[entry.reason],
    ]),
  ));
  if (frame.completed.length) {
    panel.append(el("p", frame.completed.map((item) => `${item.qid}: ${item.correct ? "đúng" : "sai"}`).join(" · "), "note"));
  }
  const labels = [...new Set(run.rounds.flatMap((round) => (round.decisions ?? []).map((d) => d.qid)))];
  const picker = el("label", "Theo dõi câu ", "select");
  const select = el("select");
  for (const name of labels) {
    const option = el("option", name);
    option.value = name;
    select.append(option);
  }
  select.value = labels.includes(selectedQuestion) ? selectedQuestion : labels[0];
  select.addEventListener("change", () => {
    selectedQuestion = select.value;
    render();
  });
  picker.append(select);
  panel.append(picker);
  const history = seen.flatMap((round) => (round.segments ?? [])
    .filter((segment) => segment.qid === select.value)
    .map((segment) => segment.text));
  if (history.length) panel.append(el("pre", history.join(""), "history"));
  for (const segment of frame.segments) {
    const key = `${run.method}-${segment.qid}`;
    const item = el("details", "", "segment");
    item.open = openedSegment.has(key);
    item.append(
      el("summary", `${segment.qid} · ${fmt(segment.tokens)} token · ${pointNames[segment.kind] ?? segment.kind}`),
      el("pre", segment.text || "Đoạn này không có văn bản."),
    );
    const facts = [];
    if (numeric(segment.point)) facts.push(`Điểm quyết định tại token ${fmt(segment.point)}`);
    if (segment.marker) facts.push(`Mốc chuyển ý “${segment.marker}”`);
    if (facts.length) item.append(el("p", facts.join(" · "), "note"));
    item.addEventListener("toggle", () => {
      if (item.open) openedSegment.add(key);
      else openedSegment.delete(key);
    });
    panel.append(item);
  }
}

function panelFor(run) {
  const panel = el("article", "", run.method === "branch_six" ? "panel ranker" : "panel");
  const round = Math.min(step, run.rounds.length);
  const done = round === run.rounds.length;
  const frame = round ? run.rounds[round - 1] : null;
  const seen = run.rounds.slice(0, round);
  const spentSeconds = seen.reduce((sum, item) => sum + item.seconds.reduce((part, s) => part + s, 0), 0);
  panel.append(el("h2", methodNames[run.method]));
  panel.append(el("p", done ? `Đã hoàn tất · ${round} vòng` : `Vòng ${round} / ${run.rounds.length}`, "status"));
  const bar = el("progress", "", "progress");
  bar.max = run.rounds.length;
  bar.value = round;
  bar.setAttribute("aria-label", `Tiến độ ${methodNames[run.method]}`);
  panel.append(bar);
  const metrics = el("div", "", "metrics");
  metrics.append(
    metric("Quỹ mỗi lượt", fmt(run.budget)),
    metric("Số câu xử lý trong vòng", frame ? fmt(frame.active) : "—"),
    metric("Thời gian đã ghi", seconds(spentSeconds)),
  );
  if (done) {
    metrics.append(metric("Câu đúng", `${run.correct}/${data.questions}`), metric("Tổng token", fmt(run.spent)));
  }
  panel.append(metrics);
  if (frame) {
    phaseBars(panel, frame);
    if (frame.decisions) traceDetails(panel, run, frame, seen);
  }
  return panel;
}

function render() {
  const seed = selectedSeed();
  const end = length();
  $("round-text").textContent = `Vòng ${step} / ${end}`;
  $("seek").max = end;
  $("seek").value = step;
  $("back").disabled = step === 0;
  $("next").disabled = step === end;
  $("end").disabled = step === end;
  $("play").textContent = timer ? "Tạm dừng" : step === end ? "Phát lại" : "Phát";
  const shortage = shortageRound();
  $("shortage").hidden = !shortage;
  const detailed = seed.runs.every((run) => run.rounds.every((frame) => "decisions" in frame));
  $("coverage").textContent = detailed
    ? "Văn bản, quyết định và số liệu cập nhật theo từng vòng của log GPU."
    : "Bản ghi này có thời gian GPU theo vòng và kết quả cuối. Mở log chi tiết để xem đoạn sinh và quyết định cấp token.";
  $("panels").replaceChildren(...seed.runs.map(panelFor));
}

function stop() {
  clearInterval(timer);
  timer = null;
}

function seek(target) {
  stop();
  step = Math.max(0, Math.min(target, length()));
  render();
}

function play() {
  if (timer) {
    stop();
    render();
    return;
  }
  if (step === length()) step = 0;
  timer = setInterval(() => {
    step += 1;
    if (step === length()) stop();
    render();
  }, Number($("speed").value));
  render();
}

function load(replay) {
  stop();
  data = replay;
  seedIndex = 0;
  step = 0;
  openedSegment = new Set();
  selectedQuestion = null;
  $("gpu").textContent = data.gpu;
  $("subtitle").textContent = `Log GPU · ${fmt(data.questions)} câu · Quỹ ${pct(data.alpha * 100)}`;
  $("source").textContent = data.source;
  $("seed").replaceChildren(...data.seeds.map(({ seed }, index) => {
    const option = el("option", String(seed));
    option.value = index;
    return option;
  }));
  render();
}

function selectPage(name) {
  stop();
  for (const page of ["replay", "results"]) {
    $(page).hidden = name !== page;
    $(`tab-${page}`).setAttribute("aria-pressed", String(name === page));
  }
  if (name === "replay") render();
}

function showBenchmark() {
  const benchmark = globalThis.defaultReplay;
  for (const [index, id] of ["B2", "branch_six"].entries()) {
    const result = el("article", "", index ? "panel ranker" : "panel");
    result.append(el("h2", methodNames[id]));
    const total = benchmark.seeds.reduce((sum, seed) => sum + seed.runs[index].correct, 0);
    result.append(metric("Độ chính xác trung bình", pct((100 * total) / (benchmark.questions * benchmark.seeds.length))));
    $("summary").append(result);
  }
  for (const { seed, runs } of benchmark.seeds) {
    const [deer, ranker] = runs;
    const delta = (100 * (ranker.correct - deer.correct)) / benchmark.questions;
    const row = $("scores").insertRow();
    row.append(
      el("th", String(seed)),
      el("td", `${deer.correct}/${benchmark.questions}`),
      el("td", `${ranker.correct}/${benchmark.questions}`),
      el("td", `${delta > 0 ? "+" : ""}${format.format(delta)} điểm %`, delta > 0 ? "positive" : ""),
    );
  }
}

const numeric = (value) => Number.isFinite(value) && value >= 0;
function validReplay(value) {
  return value?.schema === 1 && typeof value.source === "string" && typeof value.gpu === "string"
    && numeric(value.alpha) && value.alpha > 0 && value.alpha <= 1 && value.questions > 0
    && Array.isArray(value.seeds) && value.seeds.length > 0 && value.seeds.every((seed) =>
      numeric(seed.seed) && Array.isArray(seed.runs) && seed.runs.length === 2
      && seed.runs[0].method === "B2" && seed.runs[1].method === "branch_six"
      && seed.runs[0].budget === seed.runs[1].budget
      && seed.runs.every((run) => numeric(run.budget) && numeric(run.spent) && run.spent <= run.budget
        && numeric(run.correct) && run.correct <= value.questions
        && Array.isArray(run.rounds) && run.rounds.length && run.rounds.every((frame) =>
          numeric(frame.active) && Array.isArray(frame.seconds) && frame.seconds.length === 4
          && frame.seconds.every(numeric) && (!("decisions" in frame) || (
            numeric(frame.availableBefore) && numeric(frame.spentAfter) && numeric(frame.reservedBefore)
            && frame.costsAfter && ["think", "probe_prompt", "probe_output", "answer_prompt", "answer_output"]
              .every((key) => numeric(frame.costsAfter[key]))
            && Array.isArray(frame.decisions) && frame.decisions.every((d) =>
              typeof d.qid === "string" && numeric(d.requested) && numeric(d.granted)
              && Object.hasOwn(reasonNames, d.reason) && (d.priority === null || Number.isFinite(d.priority)))
            && Array.isArray(frame.completed) && frame.completed.every((c) =>
              typeof c.qid === "string" && typeof c.correct === "boolean")
            && Array.isArray(frame.segments) && frame.segments.every((s) =>
              typeof s.qid === "string" && numeric(s.tokens) && typeof s.text === "string")
          )))));
}

$("play").addEventListener("click", play);
$("back").addEventListener("click", () => seek(step - 1));
$("next").addEventListener("click", () => seek(step + 1));
$("end").addEventListener("click", () => seek(length()));
$("shortage").addEventListener("click", () => seek(shortageRound()));
$("seek").addEventListener("input", (event) => seek(Number(event.target.value)));
$("seed").addEventListener("change", (event) => {
  seedIndex = Number(event.target.value);
  openedSegment = new Set();
  selectedQuestion = null;
  seek(0);
});
$("speed").addEventListener("change", () => {
  if (timer) {
    stop();
    play();
  }
});
$("tab-replay").addEventListener("click", () => selectPage("replay"));
$("tab-results").addEventListener("click", () => selectPage("results"));
$("file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    if (file.size > 15 * 1024 * 1024) throw new Error("Tệp quá lớn.");
    const replay = JSON.parse(await file.text());
    if (!validReplay(replay)) throw new Error("Tệp không đúng định dạng log demo.");
    load(replay);
    selectPage("replay");
    $("message").hidden = true;
  } catch (error) {
    $("message").textContent = error instanceof Error ? error.message : "Không đọc được tệp.";
    $("message").hidden = false;
  } finally {
    event.target.value = "";
  }
});
load(data);
showBenchmark();
