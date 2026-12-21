"use strict";

const $ = (id) => document.getElementById(id);
const colors = { bm25: "#147666", e5: "#3d658e", colsmol: "#ac704f" };
const experimentState = { catalog: [], key: "w5", snapshot: "reference", data: null, version: 0, questionVersion: 0 };
const live = { file: null, index: null, pages: new Map(), runs: [], busy: false, searching: false, evaluating: false, version: 0, labelVersion: 0, evaluation: null, capabilities: null };

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function notice(id, message = "") {
  $(id).textContent = message;
  $(id).hidden = !message;
}

async function api(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Không kết nối được với máy chủ. Kiểm tra ứng dụng đang chạy rồi thử lại.");
  }
  if (!response.ok) {
    let message = "Yêu cầu chưa hoàn tất. Hãy thử lại.";
    try {
      const payload = await response.json();
      message = typeof payload.detail === "string" ? payload.detail : "Dữ liệu gửi lên chưa hợp lệ. Kiểm tra các trường đã nhập.";
    } catch {
      if (response.status === 413) message = "Tệp quá lớn. Chọn PDF tối đa 50 MiB.";
    }
    throw new Error(message);
  }
  return response.json();
}

function showPreview(containerId, labelId, page, label = page.page_id) {
  $(labelId).textContent = label;
  const container = $(containerId);
  container.replaceChildren();
  if (!page.image_url) {
    container.append(element("p", "", "Chưa có ảnh trang này trong bộ dữ liệu trên máy."));
    return;
  }
  const image = element("img");
  image.alt = `Nội dung trang ${label}`;
  image.src = page.image_url;
  image.addEventListener("error", () => {
    if (image.parentElement === container) {
      container.replaceChildren(element("p", "", "Không tải được ảnh trang. Kiểm tra PDF gốc còn trong thư mục dữ liệu."));
    }
  }, { once: true });
  container.append(image);
}

function selectReferencePage(page) {
  document.querySelectorAll(".rank-hit").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.page === page.page_id));
  });
  showPreview("reference-preview", "reference-page-label", page);
}

const DEFAULT_EMPTY_QUESTIONS_NOTE = "Chi tiết từng câu sẽ xuất hiện khi các JSON kết quả được bổ sung vào danh mục.";
const OFFICIAL_EMPTY_QUESTIONS_NOTE = "Evaluator ViDoReQA v5.0.0 xuất chỉ số tổng hợp trên 451 truy vấn gộp. Chuyển sang 'Bộ chấm nội bộ (500 câu)' để tra cứu từng câu hỏi và ảnh trang.";

function renderCatalog() {
  const list = $("experiment-list");
  list.replaceChildren();
  for (const entry of experimentState.catalog) {
    const selected = entry.key === experimentState.key;
    const button = element("button", selected ? "selected" : "");
    button.type = "button";
    button.setAttribute("aria-pressed", String(selected));
    const countLabel = selected && entry.key === "w4" && experimentState.snapshot === "official"
      ? `451 query · ${entry.pages} trang`
      : `${entry.questions} câu · ${entry.pages} trang`;
    button.append(element("strong", "", entry.name),
      element("small", "", countLabel));
    button.addEventListener("click", () => loadExperiment(entry.key, "reference"));
    list.append(button);
  }
}

function renderSystemCost(cost) {
  const panel = $("system-cost-panel");
  const highlights = $("cost-highlights");
  const body = $("cost-body");
  highlights.replaceChildren();
  body.replaceChildren();
  if (!cost) {
    panel.hidden = true;
    return;
  }
  const agreement = cost.agreement;
  const cards = [
    ["Runtime GPU", cost.gpu],
    ["Tiền xử lý 41 trang", `Render PDF 144 DPI: ${cost.pdf_render_seconds.toFixed(2)}s · Cold OCR vie: ${cost.ocr_cold_seconds.toFixed(2)}s`],
    ["Gán nhãn chéo 2 người", `Đồng thuận ${agreement.matching_labels}/${agreement.questions} (${(agreement.agreement_rate * 100).toFixed(0)}%) · Cohen's Kappa = ${agreement.cohens_kappa.toFixed(4)}`],
  ];
  for (const [label, value] of cards) {
    const card = element("div", "cost-card");
    card.append(element("span", "cost-card-label", label), element("strong", "cost-card-value", value));
    highlights.append(card);
  }
  for (const item of cost.methods) {
    const row = element("tr");
    const name = element("td");
    const dot = element("span", "method-dot");
    dot.style.setProperty("--method-color", colors[item.method]);
    name.append(dot, document.createTextNode(item.name));
    row.append(
      name,
      element("td", "", item.device),
      element("td", "", `${item.cold_build_s.toFixed(2)} s`),
      element("td", "", `${item.latency_mean_ms.toFixed(2)} / ${item.latency_p95_ms.toFixed(2)} ms`),
      element("td", "", `${item.pytorch_vram_mib.toFixed(1)} / ${item.nvidia_smi_mib} MiB`),
      element("td", "", item.index_per_1000_pages),
    );
    body.append(row);
  }
  panel.hidden = false;
}

function renderChart() {
  const metric = document.querySelector("[data-metric].selected").dataset.metric;
  const chart = $("metric-chart");
  chart.replaceChildren();
  if (!experimentState.data) return;
  for (const summary of experimentState.data.summaries) {
    const row = element("div", "chart-row");
    row.style.setProperty("--method-color", colors[summary.method]);
    const track = element("div", "bar-track");
    const fill = element("div", "bar-fill");
    fill.style.width = `${summary[metric] * 100}%`;
    track.append(fill);
    row.append(element("span", "chart-name", summary.name), track,
      element("span", "chart-value", summary[metric].toFixed(4)));
    chart.append(row);
  }
}

async function loadExperiment(key, snapshot) {
  const version = ++experimentState.version;
  ++experimentState.questionVersion;
  experimentState.key = key;
  experimentState.snapshot = snapshot;
  experimentState.data = null;
  renderCatalog();
  renderSystemCost(null);
  notice("experiment-error");
  $("question-details").hidden = true;
  $("no-questions").hidden = true;
  $("summary-body").replaceChildren();
  $("metric-chart").replaceChildren();
  $("dataset-title").textContent = "Đang tải thực nghiệm…";
  $("dataset-description").textContent = "";
  $("experiment-source").textContent = "";
  $("dataset-context").textContent = "";
  const previousQuestion = $("question-select").value;
  $("question-select").replaceChildren();
  const entry = experimentState.catalog.find((item) => item.key === key);
  $("snapshot").replaceChildren(...entry.snapshots.map((item) => {
    const option = element("option", "", item.name);
    option.value = item.key;
    option.selected = item.key === snapshot;
    return option;
  }));
  $("snapshot").disabled = entry.snapshots.length === 1;
  try {
    const data = await api(`/web/experiments/${key}?snapshot=${snapshot}`);
    if (version !== experimentState.version) return;
    experimentState.data = data;
    $("dataset-title").textContent = data.dataset;
    $("dataset-context").textContent = data.language;
    $("dataset-description").textContent = data.description;
    $("experiment-source").textContent = data.source;
    for (const score of data.summaries) {
      const row = element("tr");
      const name = element("td");
      const dot = element("span", "method-dot");
      dot.style.setProperty("--method-color", colors[score.method]);
      name.append(dot, document.createTextNode(score.name));
      const top5Text = score.correct_top5 == null ? "—" : `${score.correct_top5}/${data.questions}`;
      row.append(name, element("td", "", score.ndcg_at_5.toFixed(4)),
        element("td", "", score.recall_at_5.toFixed(4)),
        element("td", "", top5Text));
      $("summary-body").append(row);
    }
    renderChart();
    renderSystemCost(data.system_cost);
    $("question-select").replaceChildren(...data.question_ids.map((qid) => {
      const option = element("option", "", qid);
      option.value = qid;
      return option;
    }));
    $("question-select").disabled = !data.question_ids.length;
    if (!data.question_ids.length) {
      const emptyNote = document.querySelector("#no-questions p");
      if (emptyNote) {
        emptyNote.textContent = snapshot === "official" ? OFFICIAL_EMPTY_QUESTIONS_NOTE : DEFAULT_EMPTY_QUESTIONS_NOTE;
      }
    }
    $("no-questions").hidden = Boolean(data.question_ids.length);
    if (data.question_ids.length) {
      if (previousQuestion && data.question_ids.includes(previousQuestion)) {
        $("question-select").value = previousQuestion;
      } else {
        $("question-select").value = data.question_ids.includes("Q010") ? "Q010" : data.question_ids[0];
      }
      await loadQuestion();
    }
  } catch (error) {
    if (version === experimentState.version) notice("experiment-error", error.message);
  }
}

async function loadQuestion() {
  const version = ++experimentState.questionVersion;
  const { key, snapshot } = experimentState;
  $("question-details").hidden = true;
  notice("experiment-error");
  try {
    const qid = encodeURIComponent($("question-select").value);
    const data = await api(`/web/experiments/${key}/questions/${qid}?snapshot=${snapshot}`);
    if (version !== experimentState.questionVersion) return;
    $("question-text").textContent = data.query;
    $("question-explanation").textContent = data.explanation;
    $("gold-pages").replaceChildren();
    for (const page of data.relevant_pages) {
      const button = element("button", "gold-chip", page.page_id);
      button.type = "button";
      button.addEventListener("click", () => selectReferencePage(page));
      $("gold-pages").append(button);
    }
    $("rankings").replaceChildren();
    $("rankings").style.gridTemplateColumns = `repeat(${data.methods.length}, minmax(0, 1fr))`;
    for (const method of data.methods) {
      const card = element("section", "method-card");
      card.style.setProperty("--method-color", colors[method.method]);
      card.append(element("h3", "", method.name), element("p", "method-status",
        method.correct_ranks.length ? `Trang đúng ở hạng ${method.correct_ranks.join(", ")}` : "Bỏ sót trang đúng trong top 5"));
      for (const hit of method.hits) {
        const button = element("button", `rank-hit${hit.relevant ? " correct" : ""}`);
        button.type = "button";
        button.dataset.page = hit.page_id;
        button.setAttribute("aria-label", `${method.name}, hạng ${hit.rank}, ${hit.page_id}${hit.relevant ? ", trang đúng" : ""}`);
        button.setAttribute("aria-pressed", "false");
        button.append(element("span", "rank-number", hit.rank), element("span", "", hit.page_id));
        if (hit.relevant) button.append(element("span", "correct-mark", "✓"));
        button.addEventListener("click", () => selectReferencePage(hit));
        card.append(button);
      }
      $("rankings").append(card);
    }
    const initial = data.relevant_pages[0] || data.methods[0]?.hits[0];
    if (initial) selectReferencePage(initial);
    $("question-details").hidden = false;
  } catch (error) {
    if (version === experimentState.questionVersion) notice("experiment-error", error.message);
  }
}

function selectedMethods() {
  const methods = live.capabilities?.methods || [];
  return $("method").value === "compare" ? methods : methods.filter((method) => method.key === $("method").value);
}

function updateControls() {
  const methodsReady = selectedMethods().some((method) => method.enabled);
  const languageOK = live.capabilities?.languages.includes($("language").value);
  $("build-button").disabled = live.busy || !live.file || !methodsReady || !languageOK;
  for (const id of ["pdf-file", "document-id", "language", "method"]) $(id).disabled = live.busy;
  $("query").disabled = !live.index || live.busy || live.evaluating;
  $("search-button").disabled = !live.index || live.busy || live.searching || live.evaluating;
  $("evaluate-button").disabled = !live.index || live.busy || live.evaluating || live.searching || !$("labels-file").files.length;
  $("labels-file").disabled = live.evaluating;
  $("evaluation-panel").hidden = !live.index;
}

function clearEvaluation() {
  live.evaluation = null;
  ++live.labelVersion;
  $("evaluation-result").hidden = true;
  notice("evaluation-error");
}

function invalidateIndex() {
  live.index = null;
  live.runs = [];
  live.pages.clear();
  ++live.version;
  clearEvaluation();
  $("live-results").hidden = true;
  $("live-empty").hidden = false;
  $("ready-label").textContent = "Chưa có chỉ mục";
  $("ready-label").classList.remove("ready");
  $("build-status").classList.remove("ready");
  $("build-status").replaceChildren(element("p", "", live.file ? "Bấm Tạo chỉ mục để dùng tài liệu và cấu hình này." : "Chọn PDF để bắt đầu."));
  $("build-progress").hidden = true;
  notice("search-error");
  notice("live-error");
  updateControls();
}

function acceptFile(file) {
  if (live.busy) return;
  live.file = null;
  invalidateIndex();
  if (!file) {
    $("file-title").textContent = "Chọn hoặc thả PDF vào đây";
    $("file-description").textContent = "Tối đa 50 MiB · Tính cả trang bìa";
    return;
  }
  if (!file.name.toLowerCase().endsWith(".pdf") || file.size > 50 * 1024 * 1024) {
    $("pdf-file").value = "";
    $("file-title").textContent = "Chọn hoặc thả PDF vào đây";
    $("file-description").textContent = "Tối đa 50 MiB · Tính cả trang bìa";
    notice("live-error", "Chọn tệp PDF tối đa 50 MiB.");
    return;
  }
  live.file = file;
  $("file-title").textContent = file.name;
  $("file-description").textContent = `${(file.size / 1024 / 1024).toFixed(2)} MiB · Bấm để đổi tệp`;
  invalidateIndex();
}

async function loadCapabilities() {
  try {
    live.capabilities = await api("/web/capabilities");
    $("method").replaceChildren(...live.capabilities.methods.map((method) => {
      const option = element("option", "", `${method.name}${method.enabled ? "" : " · Chưa sẵn sàng"}`);
      option.value = method.key;
      option.disabled = !method.enabled;
      return option;
    }));
    const available = live.capabilities.methods.filter((method) => method.enabled);
    const comparison = element("option", "", "So sánh các phương pháp");
    comparison.value = "compare";
    comparison.disabled = available.length < 2;
    $("method").prepend(comparison);
    $("method").value = available.length >= 2 ? "compare" : available[0]?.key || "bm25";
    for (const option of $("language").options) {
      option.disabled = !live.capabilities.languages.includes(option.value);
    }
    if (!live.capabilities.languages.includes($("language").value)) {
      $("language").value = live.capabilities.languages[0] || "vie";
    }
    updateMethodNote();
    if (!live.capabilities.languages.length) notice("live-error", "Cần cài Tesseract và gói vie hoặc eng. Xem README để cài đặt.");
    updateControls();
  } catch (error) {
    notice("live-error", error.message);
  }
}

function updateMethodNote() {
  const methods = selectedMethods();
  if ($("method").value !== "compare") {
    $("method-note").textContent = methods[0]?.note || "";
    return;
  }
  const ready = methods.filter((method) => method.enabled).map((method) => method.name);
  const unavailable = methods.filter((method) => !method.enabled).map((method) => `${method.name}: ${method.note}`);
  $("method-note").textContent = `Chạy ${ready.join(", ")} trên cùng tài liệu. ${unavailable.join(" ")}`;
}

async function waitForIndex(jobId, onProgress) {
  let failures = 0;
  while (true) {
    let status;
    try {
      status = await api(`/web/jobs/${jobId}`);
      failures = 0;
    } catch (error) {
      if (++failures >= 3) throw error;
      await new Promise((resolve) => setTimeout(resolve, 1500));
      continue;
    }
    onProgress(status);
    if (status.status === "failed") throw new Error(status.message);
    if (status.status === "complete") return status;
    await new Promise((resolve) => setTimeout(resolve, 700));
  }
}

async function buildIndex(event) {
  event.preventDefault();
  if (!live.file || live.busy) return;
  const requested = selectedMethods();
  const methods = requested.filter((method) => method.enabled);
  if (!methods.length) return;
  live.busy = true;
  invalidateIndex();
  const version = live.version;
  $("build-button").textContent = "Đang xử lý…";
  $("build-progress").hidden = false;
  $("progress-bar").value = 0;
  const outcomes = new Map();
  try {
    for (const [position, method] of methods.entries()) {
      try {
        const form = new FormData();
        form.append("file", live.file);
        form.append("document_id", $("document-id").value.trim());
        form.append("language", $("language").value);
        form.append("method", method.key);
        const job = await api("/web/jobs", { method: "POST", body: form });
        const status = await waitForIndex(job.id, (progress) => {
          $("build-status").replaceChildren(element("p", "", `${method.name} · ${progress.message}`));
          $("progress-bar").value = (position * 100 + progress.progress) / methods.length;
        });
        if (version !== live.version) return;
        if (!live.index) {
          const pages = await api(`/web/indexes/${status.index_id}/pages`);
          live.pages = new Map(pages.map((page) => [page.page_id, page]));
          live.index = status.index_id;
        }
        outcomes.set(method.key, { ...method, index: status.index_id });
      } catch (error) {
        outcomes.set(method.key, { ...method, error: error.message });
      }
    }
    live.runs = requested.map((method) => outcomes.get(method.key) || { ...method, error: method.note });
    const ready = live.runs.filter((run) => run.index);
    if (!ready.length) throw new Error("Chưa tạo được chỉ mục. Kiểm tra thông báo cho từng phương pháp rồi thử lại.");
    $("ready-label").textContent = `${live.pages.size} trang · ${ready.length} phương pháp`;
    $("ready-label").classList.add("ready");
    $("build-status").classList.add("ready");
    $("build-status").replaceChildren(element("p", "", `Sẵn sàng ${ready.map((method) => method.name).join(", ")} trên ${live.pages.size} trang.`));
    const errors = live.runs.filter((run) => run.enabled && run.error);
    if (errors.length) notice("live-error", errors.map((run) => `${run.name} · ${run.error}`).join(" "));
  } catch (error) {
    notice("live-error", error.message);
    $("build-status").replaceChildren(element("p", "", "Chưa tạo được chỉ mục cho tài liệu này."));
  } finally {
    live.busy = false;
    $("build-button").textContent = live.index ? "Tạo lại chỉ mục" : "Tạo chỉ mục";
    $("build-progress").hidden = true;
    updateControls();
    if (live.index) $("query").focus();
  }
}

function selectLivePage(page) {
  document.querySelectorAll(".live-hit").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.page === page.page_id));
  });
  showPreview("live-preview", "live-page-label", page, `Trang ${page.pdf_page} · ${page.page_id}`);
}

async function searchDocument(event) {
  event.preventDefault();
  if (!live.index || live.searching) return;
  const query = $("query").value.trim();
  if (!query) {
    notice("search-error", "Hãy nhập câu hỏi.");
    return;
  }
  const version = live.version;
  live.searching = true;
  updateControls();
  notice("search-error");
  $("search-button").textContent = "Đang tìm…";
  $("live-results").hidden = true;
  $("live-empty").hidden = false;
  try {
    const results = [];
    for (const run of live.runs) {
      if (!run.index) {
        results.push({ ...run, hits: [] });
        continue;
      }
      try {
        const result = await api("/search", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ index_id: run.index, query, k: 5 }) });
        results.push({ ...run, hits: result.hits });
      } catch (error) {
        results.push({ ...run, hits: [], error: error.message });
      }
      if (version !== live.version) return;
    }
    $("live-hits").replaceChildren();
    $("live-results").classList.toggle("comparison", results.length > 1);
    $("live-hits").style.setProperty("--method-count", results.length);
    let firstPage;
    for (const run of results) {
      const column = element("section", "live-method");
      column.style.setProperty("--method-color", colors[run.key]);
      column.append(element("h3", "", run.name));
      if (run.error) column.append(element("p", "method-unavailable", run.error));
      for (const [position, hit] of run.hits.entries()) {
        const page = live.pages.get(hit.page_id);
        if (!page) throw new Error("Trang kết quả không khớp tài liệu. Hãy tạo lại chỉ mục.");
        firstPage ||= page;
        const button = element("button", "live-hit");
        button.type = "button";
        button.dataset.page = page.page_id;
        button.setAttribute("aria-pressed", "false");
        button.setAttribute("aria-label", `${run.name}, hạng ${position + 1}, trang ${page.pdf_page}`);
        const details = element("span");
        details.append(element("strong", "", `Trang ${page.pdf_page}`),
          element("small", "", page.page_id), element("small", "hit-score", `Điểm ${hit.score.toFixed(4)}`));
        button.append(element("span", "hit-rank", position + 1), details);
        button.addEventListener("click", () => selectLivePage(page));
        column.append(button);
      }
      $("live-hits").append(column);
    }
    const successful = results.filter((run) => !run.error);
    $("hit-count").textContent = successful.length > 1 ? `${successful.length} phương pháp · top 5 mỗi phương pháp` : `${successful[0]?.hits.length || 0} trang liên quan`;
    $("searched-query").textContent = query;
    $("live-empty").hidden = true;
    $("live-results").hidden = false;
    if (firstPage) selectLivePage(firstPage);
    else showPreview("live-preview", "live-page-label", { page_id: "", image_url: null });
    $("search-help").textContent = "Điểm truy hồi có thang riêng cho từng phương pháp. Tải CSV nhãn để so sánh nDCG@5 và Recall@5.";
    if (successful.some((run) => run.hits.length && run.hits.every((hit) => hit.score === 0))) {
      $("search-help").textContent += " Có phương pháp trả toàn điểm 0. Hãy kiểm tra từ khóa và ngôn ngữ OCR.";
    }
  } catch (error) {
    if (version === live.version) notice("search-error", error.message);
  } finally {
    live.searching = false;
    $("search-button").textContent = "Tìm trang";
    updateControls();
  }
}

function renderEvaluation() {
  const report = live.evaluation;
  if (!report) return;
  $("evaluation-metrics").replaceChildren();
  const table = element("table", "summary-table");
  const head = element("thead");
  const headings = element("tr");
  for (const label of ["Phương pháp", "nDCG@5", "Recall@5", "Đúng top 5"]) {
    const cell = element("th", "", label);
    cell.scope = "col";
    headings.append(cell);
  }
  head.append(headings);
  table.append(head);
  const body = element("tbody");
  for (const summary of report.comparison) {
    const row = element("tr");
    row.append(element("td", "", summary.name),
      element("td", "", summary.ndcg_at_5.toFixed(4)),
      element("td", "", summary.recall_at_5.toFixed(4)),
      element("td", "", `${summary.correct_top5}/${summary.questions}`));
    body.append(row);
  }
  for (const unavailable of report.unavailable_methods) {
    const method = live.capabilities.methods.find((item) => item.key === unavailable.method);
    const row = element("tr");
    const name = element("td", "", method?.name || unavailable.method);
    name.append(element("small", "evaluation-unavailable", unavailable.message));
    row.append(name, element("td", "", "—"), element("td", "", "—"), element("td", "", "—"));
    body.append(row);
  }
  table.append(body);
  $("evaluation-metrics").append(table);
  $("evaluation-chart").replaceChildren();
  const metric = $("evaluation-chart-metric").value;
  for (const score of report.comparison) {
    const row = element("div", "chart-row");
    row.style.setProperty("--method-color", colors[score.method]);
    const track = element("div", "bar-track");
    const fill = element("div", "bar-fill");
    fill.style.width = `${score[metric] * 100}%`;
    track.append(fill);
    row.append(element("span", "chart-name", score.name), track,
      element("span", "chart-value", score[metric].toFixed(4)));
    $("evaluation-chart").append(row);
  }
}

async function evaluateDocument(event) {
  event.preventDefault();
  if (!live.index || live.evaluating || !$("labels-file").files.length) return;
  clearEvaluation();
  const version = live.version;
  const labelVersion = live.labelVersion;
  const labels = $("labels-file").files[0];
  const dataset = $("document-id").value.trim();
  live.evaluating = true;
  updateControls();
  const runs = [];
  const comparison = [];
  const failures = [];
  try {
    for (const run of live.runs) {
      if (!run.index) {
        failures.push({ method: run.key, message: run.error });
        continue;
      }
      $("evaluate-button").textContent = `Đang chấm ${run.name}…`;
      const form = new FormData();
      form.append("file", labels);
      form.append("dataset", dataset);
      const result = await api(`/evaluate/${run.index}`, { method: "POST", body: form });
      if (version !== live.version || labelVersion !== live.labelVersion) return;
      const correct = result.per_query.filter((row) => row.top5.some((page) => row.relevant_pages.includes(page))).length;
      comparison.push({ method: run.key, name: run.name, ...result.summary, correct_top5: correct });
      runs.push(result);
    }
    live.evaluation = { dataset, comparison, runs, unavailable_methods: failures };
    renderEvaluation();
    $("evaluation-result").hidden = false;
  } catch (error) {
    if (version === live.version) notice("evaluation-error", error.message);
  } finally {
    live.evaluating = false;
    $("evaluate-button").textContent = "Chạy đánh giá";
    updateControls();
  }
}

function navigate() {
  const current = location.hash === "#retrieval" ? "retrieval" : "experiments";
  for (const section of document.querySelectorAll(".view")) section.hidden = section.id !== current;
  for (const link of document.querySelectorAll(".nav-link")) {
    const selected = link.hash === `#${current}`;
    link.classList.toggle("active", selected);
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

$("snapshot").addEventListener("change", () => loadExperiment(experimentState.key, $("snapshot").value));
$("question-select").addEventListener("change", loadQuestion);
for (const button of document.querySelectorAll("[data-metric]")) {
  button.addEventListener("click", () => {
    for (const item of document.querySelectorAll("[data-metric]")) {
      item.classList.toggle("selected", item === button);
      item.setAttribute("aria-pressed", String(item === button));
    }
    renderChart();
  });
}
$("pdf-file").addEventListener("change", () => acceptFile($("pdf-file").files[0]));
for (const id of ["document-id", "language", "method"]) {
  $(id).addEventListener(id === "document-id" ? "input" : "change", () => {
    invalidateIndex();
    updateMethodNote();
  });
}
$("drop-zone").addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!live.busy) $("drop-zone").classList.add("dragging");
});
$("drop-zone").addEventListener("dragleave", () => $("drop-zone").classList.remove("dragging"));
$("drop-zone").addEventListener("drop", (event) => {
  event.preventDefault();
  $("drop-zone").classList.remove("dragging");
  acceptFile(event.dataTransfer.files[0]);
});
$("index-form").addEventListener("submit", buildIndex);
$("search-form").addEventListener("submit", searchDocument);
$("labels-file").addEventListener("change", () => { clearEvaluation(); updateControls(); });
$("evaluation-form").addEventListener("submit", evaluateDocument);
$("evaluation-chart-metric").addEventListener("change", renderEvaluation);
$("download-evaluation").addEventListener("click", () => {
  if (!live.evaluation) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(live.evaluation.runs.length === 1 ? live.evaluation.runs[0] : live.evaluation, null, 2)], { type: "application/json" }));
  const link = element("a");
  link.href = url;
  link.download = "retrieval_results.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
window.addEventListener("hashchange", navigate);
navigate();
loadCapabilities();
(async () => {
  try {
    experimentState.catalog = await api("/web/experiments");
    await loadExperiment("w5", "reference");
  } catch (error) {
    notice("experiment-error", error.message);
  }
})();
