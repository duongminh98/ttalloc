"use strict";

const $ = (id) => document.getElementById(id);
const methodNames = { B2: "DEER", branch_six: "Phương pháp thích ứng" };
const stageNames = ["Sinh đoạn", "Thăm dò", "Trả lời", "Điều khiển"];
const reasonNames = {
  funded: "Cấp tiếp", policy: "Dừng theo chính sách", budget: "Dừng vì thiếu quỹ", cap: "Dừng vì hạn mức đoạn",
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
let comparedSeed = null;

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
    values.forEach((value) => {
      const cell = el("td");
      cell.append(value instanceof Node ? value : String(value));
      line.append(cell);
    });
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

function addSegmentText(node, segment) {
  const { text, marker } = segment;
  const offset = marker ? text.lastIndexOf(marker) : -1;
  if (offset < 0) {
    node.append(text);
    return;
  }
  node.append(text.slice(0, offset), el("mark", marker), text.slice(offset + marker.length));
}

function questionIds() {
  const ids = selectedSeed().runs.flatMap((run) => run.rounds
    .flatMap((frame) => (frame.decisions ?? []).map((decision) => decision.qid)));
  return [...new Set(ids)].sort((left, right) => left.localeCompare(right, "vi", { numeric: true }));
}

function questionOutcomes(run) {
  const tokens = new Map();
  const outcomes = new Map();
  for (const [index, frame] of run.rounds.entries()) {
    for (const segment of frame.segments) {
      tokens.set(segment.qid, (tokens.get(segment.qid) ?? 0) + segment.tokens);
    }
    for (const answer of frame.completed) {
      outcomes.set(answer.qid, { correct: answer.correct, round: index + 1, tokens: tokens.get(answer.qid) ?? 0 });
    }
  }
  return outcomes;
}

function renderImpact(seed, ids) {
  const panel = $("impact");
  panel.hidden = !ids.length;
  if (!ids.length || comparedSeed === seed) return;
  comparedSeed = seed;
  panel.open = false;
  const [deer, adaptive] = seed.runs;
  const [left, right] = seed.runs.map(questionOutcomes);
  const paired = ids.filter((id) => left.has(id) && right.has(id));
  const gains = paired.filter((id) => !left.get(id).correct && right.get(id).correct);
  const losses = paired.filter((id) => left.get(id).correct && !right.get(id).correct);
  const notablyChanged = new Set([...gains, ...losses]);
  $("impact-title").textContent = `So sánh lô demo · Câu đúng DEER ${deer.correct}/${data.questions} · Phương pháp thích ứng ${adaptive.correct}/${data.questions}`;
  const metrics = el("div", "", "metrics");
  metrics.append(
    metric("Chỉ DEER đúng", fmt(losses.length)),
    metric("Chỉ Phương pháp thích ứng đúng", fmt(gains.length)),
    metric("Tổng token DEER", fmt(deer.spent)),
    metric("Tổng token Phương pháp thích ứng", fmt(adaptive.spent)),
  );
  function cell(id, result, method) {
    const item = el("div");
    const jump = el("button", `${result.correct ? "Đúng" : "Sai"} · Vòng ${result.round}`, "row-question");
    jump.type = "button";
    jump.setAttribute("aria-label", `Xem ${id}, ${method}, vòng ${result.round}`);
    jump.addEventListener("click", () => {
      selectedQuestion = id;
      seek(result.round);
      $("question-title").scrollIntoView({ block: "start" });
    });
    item.append(jump, el("small", `${fmt(result.tokens)} token suy luận`));
    return item;
  }
  const rows = [...paired].sort((a, b) => Number(notablyChanged.has(b)) - Number(notablyChanged.has(a))).map((id) => {
    const a = left.get(id);
    const b = right.get(id);
    const delta = b.tokens - a.tokens;
    return [id, cell(id, a, methodNames.B2), cell(id, b, methodNames.branch_six),
      `${delta > 0 ? "+" : ""}${fmt(delta)}`];
  });
  $("impact-content").replaceChildren(metrics,
    table(["Câu", "DEER", "Phương pháp thích ứng", "Chênh token suy luận"], rows),
    el("p", "Bấm kết quả để tua đến vòng câu được chấm. Chênh token tính theo Phương pháp thích ứng trừ DEER.", "note"));
}

function focusQuestion(qid) {
  stop();
  selectedQuestion = qid;
  render();
  $("question-round-title").scrollIntoView({ block: "nearest" });
}

function selectedDecision(run) {
  const card = el("article", "", "question-decision");
  card.append(el("h3", methodNames[run.method]));
  const frame = run.rounds[step - 1];
  const decision = frame?.decisions.find((entry) => entry.qid === selectedQuestion);
  if (!decision) {
    const finishedAt = run.rounds.slice(0, step).findIndex((previous) =>
      previous.completed.some((entry) => entry.qid === selectedQuestion));
    if (finishedAt >= 0) {
      const answer = run.rounds[finishedAt].completed.find((entry) => entry.qid === selectedQuestion);
      card.append(el("p", `Đã dừng ở vòng ${finishedAt + 1} · ${answer.correct ? "Đúng" : "Sai"}`));
    } else {
      card.append(el("p", step ? "Câu đang chờ xử lý." : "Chưa bắt đầu."));
    }
    return card;
  }

  card.append(el("strong", reasonNames[decision.reason]));
  const explanation = {
    funded: decision.granted < decision.requested
      ? "Bộ điều phối cấp một phần số token được yêu cầu."
      : "Bộ điều phối cấp đủ số token được yêu cầu để sinh đoạn tiếp theo.",
    policy: "Quy tắc dừng của phương pháp chọn chốt đáp án ở trạng thái hiện tại.",
    budget: "Phần quỹ còn lại khi xét câu này dưới mức cần để sinh tiếp.",
    cap: "Hạn mức đoạn còn lại dưới mức tối thiểu để sinh tiếp.",
  };
  card.append(el("p", explanation[decision.reason]));
  const metrics = el("div", "", "metrics");
  metrics.append(
    metric("Token xin thêm", fmt(decision.requested)),
    metric("Token được cấp", fmt(decision.granted)),
    metric("Quỹ có thể cấp đầu vòng", fmt(frame.availableBefore)),
  );
  if (decision.priority !== null) {
    const ranked = frame.decisions.filter((entry) => entry.priority !== null);
    const rank = 1 + ranked.filter((entry) => entry.priority > decision.priority).length;
    metrics.append(metric("Điểm ưu tiên", decision.priority.toExponential(2)),
      metric("Hạng trong nhóm có điểm", `${rank}/${ranked.length}`));
  }
  card.append(metrics);

  const answer = frame.completed.find((entry) => entry.qid === selectedQuestion);
  const segment = frame.segments.find((entry) => entry.qid === selectedQuestion);
  if (segment) card.append(el("p", `Sinh ${fmt(segment.tokens)} token · ${pointNames[segment.kind] ?? segment.kind}`));
  if (answer) card.append(el("p", `Chấm đáp án · ${answer.correct ? "Đúng" : "Sai"}`));
  return card;
}

function questionMilestones() {
  const milestones = { cut: [], grant: [], stop: [] };
  for (const run of selectedSeed().runs) {
    let started = false;
    for (const [index, frame] of run.rounds.entries()) {
      const round = index + 1;
      if (started && frame.decisions.some((d) => d.qid === selectedQuestion && d.granted > 0)) {
        milestones.grant.push(round);
      }
      const segment = frame.segments.find((item) => item.qid === selectedQuestion);
      if (segment) {
        started = true;
        if (segment.kind === "marker" || segment.kind === "length") milestones.cut.push(round);
      }
      if (frame.completed.some((item) => item.qid === selectedQuestion)) milestones.stop.push(round);
    }
  }
  return milestones;
}

function questionStatus(frame, seen, ids) {
  const previous = new Map(seen.slice(0, -1)
    .flatMap((round) => (round.segments ?? []).map((segment) => [segment.qid, segment])));
  const answeredBefore = new Map(seen.slice(0, -1)
    .flatMap((round) => (round.completed ?? []).map((answer) => [answer.qid, answer])));
  const decisions = new Map((frame?.decisions ?? []).map((item) => [item.qid, item]));
  const segments = new Map((frame?.segments ?? []).map((item) => [item.qid, item]));
  const answers = new Map((frame?.completed ?? []).map((item) => [item.qid, item]));
  const labelCut = (segment) => {
    if (!segment || !numeric(segment.point)) return "—";
    const reason = segment.marker ?? (segment.kind === "length" ? "giới hạn đoạn" : "");
    return reason ? `#${fmt(segment.point)} · ${reason}` : `#${fmt(segment.point)}`;
  };
  return table(["Câu", "Điểm cắt trước", "Quyết định vòng này", "Sau vòng"], ids.map((qid) => {
    const choose = el("button", qid, "row-question");
    choose.type = "button";
    choose.setAttribute("aria-pressed", String(qid === selectedQuestion));
    choose.addEventListener("click", () => focusQuestion(qid));
    const decision = decisions.get(qid);
    const segment = segments.get(qid);
    const answer = answers.get(qid);
    const oldAnswer = answeredBefore.get(qid);
    let action = "—";
    if (decision?.granted) action = `Cấp ${fmt(decision.granted)} / ${fmt(decision.requested)} token`;
    else if (decision) action = reasonNames[decision.reason];
    let status = frame ? "Chờ xử lý" : "Chưa bắt đầu";
    let tone = "";
    if (answer || oldAnswer) {
      const correct = (answer ?? oldAnswer).correct;
      status = `${answer ? "Dừng giải" : "Đã trả lời"} · ${correct ? "đúng" : "sai"}`;
      tone = "done";
    } else if (segment) {
      status = `Cắt đoạn ${labelCut(segment)}`;
      tone = "cut";
    }
    const result = el("span", status, tone ? `state ${tone}` : "");
    return [choose, labelCut(previous.get(qid)), action, result];
  }));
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
  panel.append(metrics);
  const decision = frame.decisions.find((item) => item.qid === selectedQuestion);
  if (decision) {
    panel.append(el("p", `${selectedQuestion} · Xin ${fmt(decision.requested)} token · Cấp ${fmt(decision.granted)} token`
      + (decision.priority === null ? "" : ` · Điểm ưu tiên ${decision.priority.toExponential(2)}`), "note"));
  }
  const history = seen.flatMap((round) => (round.segments ?? [])
    .filter((segment) => segment.qid === selectedQuestion));
  if (history.length) {
    const transcript = el("pre", "", "history");
    history.forEach((segment) => addSegmentText(transcript, segment));
    panel.append(el("h3", `Văn bản đã sinh · ${selectedQuestion}`), transcript);
  }
  for (const segment of frame.segments.filter((item) => item.qid === selectedQuestion)) {
    const key = `${run.method}-${segment.qid}`;
    const item = el("details", "", "segment");
    item.open = openedSegment.has(key);
    const contents = el("pre");
    if (segment.text) addSegmentText(contents, segment);
    else contents.textContent = "Đoạn này không có văn bản.";
    item.append(
      el("summary", `${segment.qid} · ${fmt(segment.tokens)} token · ${pointNames[segment.kind] ?? segment.kind}`),
      contents,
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

function panelFor(run, ids) {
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
  if (ids.length) panel.append(questionStatus(frame, seen, ids));
  if (frame) {
    if (frame.decisions) traceDetails(panel, run, frame, seen);
    phaseBars(panel, frame);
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
  const ids = detailed ? questionIds() : [];
  renderImpact(seed, ids);
  $("question").hidden = !detailed;
  if (detailed) {
    if (!ids.includes(selectedQuestion)) selectedQuestion = ids[0];
    const picker = $("follow-question");
    if (picker.options.length !== ids.length || Array.from(picker.options).some((option, i) => option.value !== ids[i])) {
      picker.replaceChildren(...ids.map((id) => {
        const option = el("option", id);
        option.value = id;
        return option;
      }));
    }
    picker.value = selectedQuestion;
    $("question-text").textContent = data.questionText?.[selectedQuestion] ?? "Log này chưa kèm đề bài.";
    $("question-round-title").textContent = step ? `${selectedQuestion} · Vòng ${step}` : selectedQuestion;
    $("question-decisions").replaceChildren(...seed.runs.map(selectedDecision));
    for (const [name, rounds] of Object.entries(questionMilestones())) {
      const target = Math.min(...rounds.filter((round) => round > step));
      const button = $(`jump-${name}`);
      button.disabled = !rounds.length;
      button.dataset.round = Number.isFinite(target) ? target : Math.min(...rounds);
    }
  }
  const explanation = $("decision-explanation");
  explanation.hidden = !detailed || selectedQuestion !== "Câu 5" || seed.seed !== 0
    || data.source !== "20261211-100654_online-demo_gpu_replay_26ad7797aa9c";
  if (explanation.hidden) explanation.open = false;
  $("coverage").textContent = detailed
    ? "Văn bản, quyết định và số liệu cập nhật theo từng vòng của log GPU."
    : "Bản ghi này có thời gian GPU theo vòng và kết quả cuối. Mở log chi tiết để xem đoạn sinh và quyết định cấp token.";
  $("panels").replaceChildren(...seed.runs.map((run) => panelFor(run, ids)));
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
  selectedQuestion = typeof replay.featuredQuestion === "string" ? replay.featuredQuestion : null;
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
$("follow-question").addEventListener("change", (event) => focusQuestion(event.target.value));
for (const button of document.querySelectorAll("[data-explanation-round]")) {
  button.addEventListener("click", () => seek(Number(button.dataset.explanationRound)));
}
for (const name of ["cut", "grant", "stop"]) {
  $(`jump-${name}`).addEventListener("click", (event) => seek(Number(event.currentTarget.dataset.round)));
}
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
load(validReplay(globalThis.defaultDetailedReplay) ? globalThis.defaultDetailedReplay : data);
showBenchmark();
