const state = {
  lastQueryResult: null,
  benchmarks: [],
  ablation: [],
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function safeJson(res) {
  const text = await res.text();
  if (!text) {
    throw new Error(`Empty response (HTTP ${res.status})`);
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new Error(`Invalid JSON (HTTP ${res.status}): ${text.slice(0, 120)}`);
  }
}

// Navigation
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".page").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`page-${btn.dataset.page}`).classList.add("active");
  });
});

// Theme toggle
document.getElementById("themeToggle").addEventListener("click", () => {
  const html = document.documentElement;
  html.setAttribute("data-theme", html.getAttribute("data-theme") === "dark" ? "light" : "dark");
});

async function loadOverview() {
  try {
    const [healthRes, readyRes, analyticsRes] = await Promise.all([
      fetch("/health").then(safeJson),
      fetch("/ready").then(safeJson),
      fetch("/analytics").then(safeJson),
    ]);
    document.getElementById("healthBadge").textContent = `Backend ${healthRes.version} (${healthRes.status})`;

    const kpis = [
      ["Total Queries", analyticsRes.total_queries],
      ["Avg Latency", `${analyticsRes.avg_latency_ms} ms`],
      ["Avg Executed K", analyticsRes.avg_k],
      ["Avg Tokens", analyticsRes.avg_tokens],
      ["Cache Hit Rate", `${(analyticsRes.cache_hit_rate * 100).toFixed(1)}%`],
      ["Sufficiency Rate", `${(analyticsRes.sufficiency_rate * 100).toFixed(1)}%`],
      ["Generation Failures", analyticsRes.failure_count],
    ];
    document.getElementById("overviewKpis").innerHTML = kpis
      .map(([l, v]) => `<div class="kpi-card"><div class="kpi-label">${esc(l)}</div><div class="kpi-value">${esc(v)}</div></div>`)
      .join("");

    document.getElementById("overviewDetails").innerHTML = `
      <p><strong>Provider:</strong> ${esc(readyRes.provider?.provider)} (${esc(readyRes.provider?.model)}) — Configured: ${esc(readyRes.provider?.configured)}</p>
      <p><strong>Router Loaded:</strong> ${esc(readyRes.router_loaded)} | <strong>Cache Entries:</strong> ${esc(readyRes.cache_entries)}</p>
      <p><strong>Strategy Distribution:</strong> <code>${esc(JSON.stringify(analyticsRes.strategy_distribution))}</code></p>
    `;
  } catch (err) {
    document.getElementById("healthBadge").textContent = "Backend unreachable";
    document.getElementById("overviewDetails").innerHTML = `<div class="error-box">Failed to load overview: ${esc(err.message)}</div>`;
  }
}

document.getElementById("refreshOverview").addEventListener("click", loadOverview);

// Playground
document.getElementById("pgSubmit").addEventListener("click", async () => {
  const query = document.getElementById("pgQuery").value.trim();
  if (!query) return;
  const out = document.getElementById("pgResult");
  out.innerHTML = "Running adaptive pipeline...";

  const payload = {
    query,
    use_cache: document.getElementById("pgCache").checked,
    mode: document.getElementById("pgMode").value,
  };
  const strat = document.getElementById("pgStrategy").value;
  const kVal = document.getElementById("pgK").value;
  if (strat) payload.strategy = strat;
  if (kVal !== "") payload.k_override = Number(kVal);

  try {
    const res = await fetch("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await safeJson(res);
    state.lastQueryResult = data;

    if (data.status === "error") {
      out.innerHTML = `<div class="error-box"><strong>Provider Error:</strong> ${esc(data.error?.error_type)} — ${esc(data.error?.message)}</div>`;
    } else {
      out.innerHTML = `
        <p><strong>Answer:</strong> ${esc(data.answer)}</p>
        <p class="muted">Intent: <code>${esc(data.intent)}</code> | K: ${esc(data.predicted_k)} → ${esc(data.executed_k)} | Tokens: ${esc(data.total_tokens)} | Latency: ${esc(data.total_latency_ms)} ms | Cached: ${esc(data.cached)}</p>
      `;
    }
    renderRoutingTrace(data);
    renderInspector(data);
    loadOverview();
  } catch (err) {
    out.innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
  }
});

document.getElementById("clearChat").addEventListener("click", () => {
  document.getElementById("pgQuery").value = "";
  document.getElementById("pgResult").innerHTML = "Cleared.";
});

function renderRoutingTrace(d) {
  document.getElementById("routingTraceBody").innerHTML = `
    <table>
      <tr><th>Intent</th><td>${esc(d.intent)}</td><th>Requirement</th><td>${esc(d.retrieval_requirement)}</td></tr>
      <tr><th>Predicted K</th><td>${esc(d.predicted_k)}</td><th>Confidence</th><td>${esc(d.confidence)}</td></tr>
      <tr><th>Adjusted K</th><td>${esc(d.confidence_adjusted_k)}</td><th>Executed K</th><td>${esc(d.executed_k)}</td></tr>
      <tr><th>Retrieval Rounds</th><td>${esc(d.retrieval_rounds)}</td><th>Stopping Reason</th><td>${esc(d.stopping_reason)}</td></tr>
      <tr><th>Reason Codes</th><td colspan="3"><code>${esc((d.reason_codes || []).join(", "))}</code></td></tr>
      <tr><th>Evidence Score</th><td>${esc(d.evidence_quality?.sufficiency_score)}</td><th>Verified Grounded</th><td>${esc(d.verification?.is_grounded)}</td></tr>
    </table>
  `;
}

function renderInspector(d) {
  const passages = d.passages || [];
  if (!passages.length) {
    document.getElementById("inspectorBody").innerHTML = "<p class='muted'>No passages retrieved (K=0).</p>";
    return;
  }
  const rows = passages.map((p, i) => `
    <tr>
      <td>${i + 1}</td>
      <td><code>${esc(p.id)}</code></td>
      <td>${esc(p.title)}</td>
      <td>${esc(p.dense_score ?? "-")}</td>
      <td>${esc(p.bm25_score ?? "-")}</td>
      <td>${esc(p.score ?? "-")}</td>
      <td>${esc((p.text || "").slice(0, 160))}...</td>
    </tr>
  `).join("");
  document.getElementById("inspectorBody").innerHTML = `
    <table>
      <thead><tr><th>#</th><th>ID</th><th>Title</th><th>Dense</th><th>BM25</th><th>Score</th><th>Preview</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

// Comparison Lab
document.getElementById("cmpRun").addEventListener("click", async () => {
  const query = document.getElementById("cmpQuery").value.trim();
  if (!query) return;
  const wrap = document.getElementById("cmpResults");
  wrap.innerHTML = "Running 5 policies...";
  try {
    const res = await fetch("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, use_cache: true, mode: "benchmark" }),
    });
    const data = await safeJson(res);
    const rows = Object.entries(data.results).map(([policy, r]) => `
      <tr>
        <td><strong>${esc(policy)}</strong></td>
        <td>${esc(r.executed_k)}</td>
        <td>${esc(r.status === "error" ? `ERROR: ${r.error?.error_type}` : r.answer)}</td>
        <td>${esc(r.total_tokens)}</td>
        <td>${esc(r.total_latency_ms)} ms</td>
        <td>${esc(r.retrieval_rounds)}</td>
      </tr>
    `).join("");
    wrap.innerHTML = `<table><thead><tr><th>Policy</th><th>K</th><th>Answer</th><th>Tokens</th><th>Latency</th><th>Rounds</th></tr></thead><tbody>${rows}</tbody></table>`;
  } catch (err) {
    wrap.innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
  }
});

// Benchmarks
async function loadBenchmarks() {
  try {
    const [bench, abl] = await Promise.all([
      fetch("/api/benchmark").then((r) => (r.ok ? r.json() : [])),
      fetch("/api/ablation").then((r) => (r.ok ? r.json() : [])),
    ]);
    state.benchmarks = bench;
    state.ablation = abl;

    document.getElementById("benchTableWrap").innerHTML = bench.length
      ? `<table><thead><tr><th>System</th><th>Avg K</th><th>EM</th><th>F1</th><th>Tokens</th><th>p50 ms</th><th>p95 ms</th></tr></thead><tbody>${bench.map((r) => `<tr><td>${esc(r.system)}</td><td>${esc(r.avg_executed_k)}</td><td>${esc(r.exact_match)}</td><td>${esc(r.token_f1)}</td><td>${esc(r.avg_total_tokens)}</td><td>${esc(r.p50_total_latency_ms)}</td><td>${esc(r.p95_total_latency_ms)}</td></tr>`).join("")}</tbody></table>`
      : "No benchmark results found.";

    document.getElementById("ablationTableWrap").innerHTML = abl.length
      ? `<table><thead><tr><th>Experiment</th><th>Model</th><th>Features</th><th>Accuracy</th><th>Macro F1</th><th>Weighted F1</th></tr></thead><tbody>${abl.map((r) => `<tr><td>${esc(r.experiment_id)}</td><td>${esc(r.model_name)}</td><td>${esc(r.feature_type)}</td><td>${esc(r.accuracy)}</td><td>${esc(r.macro_f1)}</td><td>${esc(r.weighted_f1)}</td></tr>`).join("")}</tbody></table>`
      : "No ablation results found.";
  } catch (err) {
    document.getElementById("benchTableWrap").innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
  }
}

document.getElementById("exportBenchJson").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(state.benchmarks, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "benchmark_results.json";
  a.click();
});

// Knowledge Base
async function loadDocuments() {
  try {
    const res = await fetch("/documents").then((r) => r.json());
    const docs = res.documents || [];
    if (!docs.length) {
      document.getElementById("kbList").innerHTML = "<p class='muted'>No user documents uploaded yet.</p>";
      return;
    }
    document.getElementById("kbList").innerHTML = `
      <table>
        <thead><tr><th>ID</th><th>Filename</th><th>Collection</th><th>Chunks</th><th>Action</th></tr></thead>
        <tbody>${docs.map((d) => `<tr><td><code>${esc(d.doc_id)}</code></td><td>${esc(d.filename)}</td><td>${esc(d.collection)}</td><td>${esc(d.chunk_count)}</td><td><button class="btn-secondary btn-sm" onclick="deleteDoc('${esc(d.doc_id)}')">Delete</button></td></tr>`).join("")}</tbody>
      </table>
    `;
  } catch (err) {
    document.getElementById("kbList").innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
  }
}

window.deleteDoc = async (docId) => {
  await fetch(`/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
  loadDocuments();
};

document.getElementById("kbUploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("kbFile");
  if (!fileInput.files.length) return;
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("collection", document.getElementById("kbCollection").value || "default");
  document.getElementById("kbStatus").textContent = "Uploading and indexing...";
  const res = await fetch("/documents/upload", { method: "POST", body: fd });
  const data = await res.json();
  document.getElementById("kbStatus").textContent = res.ok ? `Indexed ${data.filename} (${data.chunk_count} chunks)` : `Error: ${data.detail}`;
  loadDocuments();
});

// Settings
async function loadSettings() {
  try {
    const [cfg, models] = await Promise.all([
      fetch("/config").then((r) => r.json()),
      fetch("/models").then((r) => r.json()),
    ]);
    document.getElementById("settingsBody").innerHTML = `
      <p><strong>Active Provider:</strong> ${esc(models.active_provider)} | <strong>Model:</strong> ${esc(models.active_model)} | <strong>Embedding:</strong> ${esc(models.embedding_model)}</p>
      <pre>${esc(JSON.stringify(cfg, null, 2))}</pre>
    `;
  } catch (err) {
    document.getElementById("settingsBody").innerHTML = `<div class="error-box">${esc(err.message)}</div>`;
  }
}

loadOverview();
loadBenchmarks();
loadDocuments();
loadSettings();
