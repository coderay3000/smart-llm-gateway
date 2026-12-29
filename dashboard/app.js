(() => {
  "use strict";

  const ROUTE_COLORS = {
    chat: "#3b82f6",
    code: "#0f766e",
    math: "#8b5cf6",
    reasoning: "#d97706",
    summary: "#06b6d4",
    creative: "#ec4899",
  };

  const PROVIDER_COLORS = {
    groq: "#0f766e",
    gemini: "#2563eb",
    cache: "#6366f1",
    none: "#94a3b8",
  };

  const SAMPLE_PROMPTS = {
    chat: "Explain what HTTP status code 429 means in two simple sentences.",
    code: "My PostgreSQL query using JOIN is returning duplicate rows. How do I debug and fix it?",
    math: "Calculate the compound interest on 5000 at 8% per year for 2 years.",
    reasoning: "Compare Redis and Memcached for LLM response caching - key trade-offs?",
    summary: "Summarize these notes into 3 crisp bullet points: API latency jumped Monday morning after deploy v2.4. Connection pool max was cut from 20 to 5. Rolling back config restored p95 from 1400ms to 180ms.",
    creative: "Draft a crisp 4-line cold message to a startup founder asking about a GenAI internship.",
  };

  const VIEW_LABELS = {
    overview: "Overview",
    traces: "Traces",
    playground: "Playground",
    system: "System & Health",
  };

  const DEFAULT_API_BASE =
    window.location.protocol === "file:"
      ? "http://127.0.0.1:8001"
      : window.location.origin;

  const state = {
    view: "overview",
    apiBase: (localStorage.getItem("gw_api_base") || DEFAULT_API_BASE).replace(/\/+$/, ""),
    apiKey:
      localStorage.getItem("gw_api_key") ||
      sessionStorage.getItem("gw_api_key") ||
      "",
    health: null,
    stats: null,
    logs: [],
    filteredLogs: [],
    models: [],
    rawMetrics: "",
    activeLog: null,
    lastPlaygroundJson: null,
    refreshTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg) {
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 2600);
  }

  function formatUsd(val) {
    const num = Number(val || 0);
    if (num === 0) return "$0.0000";
    if (num < 0.0001) return "$" + num.toFixed(6);
    return "$" + num.toFixed(4);
  }

  function formatMs(val) {
    const num = Number(val || 0);
    if (num >= 1000) return (num / 1000).toFixed(2) + " s";
    return num.toFixed(1) + " ms";
  }

  function formatTime(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function formatFullTime(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleString();
  }

  function csvSafe(val) {
    let s = String(val ?? "");
    if (/^[=+\-@\t\r]/.test(s)) {
      s = "'" + s;
    }
    return '"' + s.replace(/"/g, '""') + '"';
  }

  async function copyText(text, label = "Copied") {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label);
    } catch (_err) {
      showToast("Clipboard permission denied");
    }
  }

  function authHeaders() {
    const headers = { "Content-Type": "application/json" };
    if (state.apiKey) {
      headers["Authorization"] = "Bearer " + state.apiKey;
    }
    return headers;
  }

  async function apiFetch(path, options = {}) {
    const url = state.apiBase + path;
    const res = await fetch(url, {
      ...options,
      headers: {
        ...(options.headers || {}),
      },
    });
    return res;
  }

  /* Theme */
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("gw_theme", theme);
    $("themeText").textContent = theme === "dark" ? "Light mode" : "Dark mode";
  }

  function initTheme() {
    const saved = localStorage.getItem("gw_theme") || "light";
    applyTheme(saved);
  }

  /* Key UI status */
  function updateAuthUi() {
    const hasKey = Boolean(state.apiKey);
    $("sidebarKeyDot").className = "status-dot " + (hasKey ? "dot-ok" : "dot-muted");
    $("sidebarKeyLabel").textContent = hasKey ? "API key active" : "API key not set";
    $("authBanner").classList.toggle("hidden", hasKey);
  }

  /* Navigation */
  function switchView(viewName) {
    state.view = viewName;
    $("breadcrumbCurrent").textContent = VIEW_LABELS[viewName] || viewName;
    document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === "view-" + viewName);
    });
    if (viewName === "system") {
      loadMetrics();
    }
  }

  /* Data loaders */
  async function loadHealth() {
    try {
      const res = await apiFetch("/health/ready");
      const data = await res.json();
      state.health = data;
      const ready = res.status === 200 && data.status === "ready";
      $("healthDot").className = "status-dot " + (ready ? "dot-ok" : "dot-warn");
      $("healthText").textContent = ready ? "Ready" : "Degraded";
      $("sidebarEnv").textContent = data.env || "local";
    } catch (_err) {
      state.health = null;
      $("healthDot").className = "status-dot dot-err";
      $("healthText").textContent = "Offline";
    }
    renderSystemCards();
  }

  async function loadProtectedData() {
    if (!state.apiKey) {
      state.stats = null;
      state.logs = [];
      state.models = [];
      renderOverview();
      renderTraces();
      renderSystemCards();
      return;
    }

    const limit = Number($("filterLimit").value || 50);
    try {
      const [statsRes, logsRes, modelsRes] = await Promise.all([
        apiFetch("/v1/stats", { headers: authHeaders() }),
        apiFetch("/v1/logs?limit=" + encodeURIComponent(limit), { headers: authHeaders() }),
        apiFetch("/v1/models", { headers: authHeaders() }),
      ]);

      if (statsRes.status === 401 || logsRes.status === 401) {
        showToast("Invalid API key (401). Check Settings.");
        return;
      }

      if (statsRes.ok) state.stats = await statsRes.json();
      if (logsRes.ok) {
        const logData = await logsRes.json();
        state.logs = Array.isArray(logData.logs) ? logData.logs : [];
      }
      if (modelsRes.ok) {
        const mData = await modelsRes.json();
        state.models = Array.isArray(mData.data) ? mData.data : [];
      }
    } catch (_err) {
      showToast("Could not reach gateway API");
    }

    renderOverview();
    renderTraces();
    renderSystemCards();
  }

  async function loadMetrics() {
    try {
      const res = await apiFetch("/metrics");
      if (!res.ok) {
        $("metricsPre").textContent = "Failed to load /metrics (" + res.status + ")";
        return;
      }
      state.rawMetrics = await res.text();
      renderMetrics();
    } catch (_err) {
      $("metricsPre").textContent = "Gateway unreachable for /metrics.";
    }
  }

  function renderMetrics() {
    const q = ($("metricsFilter").value || "").trim().toLowerCase();
    if (!q) {
      $("metricsPre").textContent = state.rawMetrics || "No metrics output.";
      return;
    }
    const lines = (state.rawMetrics || "").split("\n").filter((ln) => ln.toLowerCase().includes(q));
    $("metricsPre").textContent = lines.length ? lines.join("\n") : "No matching metrics.";
  }

  async function refreshAll() {
    await loadHealth();
    await loadProtectedData();
    if (state.view === "system") {
      await loadMetrics();
    }
  }

  /* Rendering helpers */
  function statusDotClass(status) {
    if (status === "success") return "dot-ok";
    if (status === "rate_limited") return "dot-warn";
    return "dot-err";
  }

  function routeBadge(route) {
    const color = ROUTE_COLORS[route] || "#64748b";
    return (
      '<span class="badge mono" style="background:' +
      color +
      '1a;color:' +
      color +
      ';">' +
      escapeHtml(route || "-") +
      "</span>"
    );
  }

  function renderOverview() {
    const s = state.stats;
    const totalReq = s ? Number(s.total_requests || 0) : 0;
    const totalTok = s ? Number(s.total_tokens || 0) : 0;
    const cacheRate = s ? Number(s.cache_hit_rate_pct || 0) : 0;
    const cacheHits = s ? Number(s.cache_hits || 0) : 0;
    const savedUsd = s ? Number(s.total_estimated_saved_usd || 0) : 0;
    const savedPct = s ? Number(s.estimated_savings_pct || 0) : 0;
    const avgLat = s ? Number(s.avg_latency_ms || 0) : 0;
    const fallbacks = s ? Number(s.fallbacks || 0) : 0;
    const errors = s ? Number(s.errors || 0) : 0;
    const rateLimited = s ? Number(s.rate_limited || 0) : 0;

    $("kpiTotalReq").textContent = totalReq.toLocaleString();
    $("kpiTotalSub").textContent = totalTok.toLocaleString() + " tokens total";
    $("kpiCacheRate").textContent = cacheRate.toFixed(1) + "%";
    $("kpiCacheSub").textContent = cacheHits.toLocaleString() + " Redis hits";
    $("kpiSaved").textContent = formatUsd(savedUsd);
    $("kpiSavedSub").textContent = savedPct.toFixed(1) + "% vs baseline";
    $("kpiLatency").textContent = formatMs(avgLat);
    $("kpiLatencySub").textContent = s && s.db_connected ? "PostgreSQL live" : "Waiting for DB/key";
    $("kpiFallbacks").textContent = fallbacks.toLocaleString();
    $("kpiFallbacksSub").textContent = "Cross-provider rescues";
    $("kpiErrors").textContent = (errors + rateLimited).toLocaleString();
    $("kpiErrorsSub").textContent = rateLimited + " rate limited / " + errors + " errors";

    renderRouteBars(s && s.by_route ? s.by_route : {});
    renderProviderDonut(s && s.by_provider ? s.by_provider : {});
    renderLatencySpark(state.logs);

    const recent = state.logs.slice(0, 10);
    const body = $("overviewRecentBody");
    if (!recent.length) {
      body.innerHTML = '<tr><td colspan="9" class="empty-cell">No runs logged yet. Send a prompt in Playground to generate traces.</td></tr>';
      return;
    }

    body.innerHTML = recent
      .map((row) => {
        const cachePill = row.cache_hit
          ? '<span class="badge badge-info">HIT</span>'
          : '<span class="badge badge-neutral">MISS</span>';
        return (
          '<tr class="clickable" data-log-id="' +
          escapeHtml(row.id) +
          '">' +
          '<td><span class="status-dot ' + statusDotClass(row.status) + '"></span></td>' +
          '<td><div class="prompt-cell">' + escapeHtml(row.prompt_preview || "-") + '</div><span class="sub-mono">' + escapeHtml(row.request_id) + "</span></td>" +
          "<td>" + routeBadge(row.route) + "</td>" +
          '<td><span class="badge badge-neutral mono">' + escapeHtml(row.provider || "-") + "</span></td>" +
          "<td>" + cachePill + "</td>" +
          '<td class="num mono">' + formatMs(row.latency_ms) + "</td>" +
          '<td class="num mono">' + Number(row.total_tokens || 0).toLocaleString() + "</td>" +
          '<td class="num mono">' + formatUsd(row.estimated_saved_usd) + "</td>" +
          '<td class="mono muted">' + escapeHtml(formatTime(row.created_at)) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function renderRouteBars(byRoute) {
    const order = ["chat", "code", "math", "reasoning", "summary", "creative"];
    const entries = order.map((r) => [r, Number(byRoute[r] || 0)]);
    const total = entries.reduce((acc, [, v]) => acc + v, 0);

    if (!total) {
      $("routeBars").innerHTML = '<div class="empty-inline">No route traffic recorded yet.</div>';
      return;
    }

    const maxVal = Math.max(...entries.map(([, v]) => v), 1);
    $("routeBars").innerHTML = entries
      .map(([route, count]) => {
        const widthPct = Math.round((count / maxVal) * 100);
        const sharePct = ((count / total) * 100).toFixed(0);
        const color = ROUTE_COLORS[route] || "#64748b";
        return (
          '<div class="bar-row">' +
          '<span class="mono">' + escapeHtml(route) + "</span>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + widthPct + '%;background:' + color + ';"></div></div>' +
          '<span class="bar-count mono">' + count + " (" + sharePct + "%)</span>" +
          "</div>"
        );
      })
      .join("");
  }

  function renderProviderDonut(byProvider) {
    const svg = $("providerDonut");
    const legend = $("providerLegend");
    const entries = Object.entries(byProvider)
      .map(([k, v]) => [k, Number(v || 0)])
      .filter(([, v]) => v > 0)
      .sort((a, b) => b[1] - a[1]);

    const total = entries.reduce((acc, [, v]) => acc + v, 0);
    if (!total) {
      svg.innerHTML =
        '<circle cx="60" cy="60" r="44" fill="none" stroke="var(--border)" stroke-width="14"></circle>' +
        '<text x="60" y="64" text-anchor="middle" fill="var(--text-muted)" font-size="12" font-family="ui-monospace, monospace">0</text>';
      legend.innerHTML = '<div class="empty-inline">No provider calls yet.</div>';
      return;
    }

    const r = 44;
    const circ = 2 * Math.PI * r;
    let offset = 0;
    const slices = entries.map(([name, count]) => {
      const frac = count / total;
      const len = frac * circ;
      const color = PROVIDER_COLORS[name] || "#64748b";
      const circle =
        '<circle cx="60" cy="60" r="' + r + '" fill="none" stroke="' + color + '" stroke-width="14" ' +
        'stroke-dasharray="' + len.toFixed(2) + " " + circ.toFixed(2) + '" ' +
        'stroke-dashoffset="' + (-offset).toFixed(2) + '" ' +
        'transform="rotate(-90 60 60)"></circle>';
      offset += len;
      return circle;
    });

    svg.innerHTML =
      slices.join("") +
      '<text x="60" y="58" text-anchor="middle" fill="var(--text)" font-size="17" font-weight="600" font-family="ui-monospace, monospace">' + total + "</text>" +
      '<text x="60" y="73" text-anchor="middle" fill="var(--text-muted)" font-size="10">runs</text>';

    legend.innerHTML = entries
      .map(([name, count]) => {
        const pct = ((count / total) * 100).toFixed(1);
        const color = PROVIDER_COLORS[name] || "#64748b";
        return (
          '<div class="legend-item">' +
          '<span class="legend-left"><span class="swatch" style="background:' + color + ';"></span><span class="mono">' + escapeHtml(name) + "</span></span>" +
          '<span class="mono muted">' + count + " (" + pct + "%)</span>" +
          "</div>"
        );
      })
      .join("");
  }

  function renderLatencySpark(logs) {
    const el = $("latencyChart");
    if (!logs || !logs.length) {
      el.innerHTML = '<div class="empty-inline">Send prompts in Playground to see live latency bars.</div>';
      return;
    }

    const recent = logs.slice(0, 40).reverse();
    const maxLat = Math.max(...recent.map((r) => Number(r.latency_ms || 0)), 10);
    const w = 800;
    const h = 112;
    const padB = 18;
    const usableH = h - padB - 10;
    const step = w / recent.length;
    const barW = Math.max(4, step - 4);

    const bars = recent
      .map((r, i) => {
        const lat = Number(r.latency_ms || 0);
        const bh = Math.max(3, (lat / maxLat) * usableH);
        const x = i * step + 2;
        const y = h - padB - bh;
        let fill = "var(--accent)";
        if (r.status !== "success") fill = "var(--danger)";
        else if (r.cache_hit) fill = "var(--info)";
        const title = escapeHtml((r.request_id || "") + " | " + r.route + " | " + formatMs(lat) + (r.cache_hit ? " (CACHE HIT)" : ""));
        return '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + barW.toFixed(1) + '" height="' + bh.toFixed(1) + '" rx="2" fill="' + fill + '"><title>' + title + "</title></rect>";
      })
      .join("");

    el.innerHTML =
      '<svg viewBox="0 0 ' + w + " " + h + '" preserveAspectRatio="none">' +
      '<line x1="0" y1="' + (h - padB) + '" x2="' + w + '" y2="' + (h - padB) + '" stroke="var(--border)" stroke-width="1"></line>' +
      bars +
      '<text x="2" y="' + (h - 4) + '" fill="var(--text-muted)" font-size="10" font-family="ui-monospace, monospace">older</text>' +
      '<text x="' + (w - 4) + '" y="' + (h - 4) + '" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="ui-monospace, monospace">max ' + formatMs(maxLat) + "</text>" +
      "</svg>";
  }

  /* Traces View */
  function applyTraceFilters() {
    const q = ($("traceSearch").value || "").trim().toLowerCase();
    const route = $("filterRoute").value;
    const provider = $("filterProvider").value;
    const status = $("filterStatus").value;
    const cacheVal = $("filterCache").value;

    state.filteredLogs = state.logs.filter((row) => {
      if (route && row.route !== route) return false;
      if (provider && row.provider !== provider) return false;
      if (status && row.status !== status) return false;
      if (cacheVal === "true" && !row.cache_hit) return false;
      if (cacheVal === "false" && row.cache_hit) return false;
      if (q) {
        const hay = [
          row.request_id,
          row.prompt_preview,
          row.model,
          row.client_id,
          row.route_layer,
          row.fallback_reason,
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderTraces() {
    applyTraceFilters();
    $("tracesCount").textContent = state.filteredLogs.length + " of " + state.logs.length + " traces";
    const body = $("tracesTableBody");

    if (!state.filteredLogs.length) {
      body.innerHTML = '<tr><td colspan="11" class="empty-cell">No traces match the current filters.</td></tr>';
      return;
    }

    body.innerHTML = state.filteredLogs
      .map((row) => {
        const flags = [];
        if (row.cache_hit) flags.push('<span class="badge badge-info">CACHE</span>');
        if (row.fallback_used) flags.push('<span class="badge badge-warn">FALLBACK</span>');
        if (row.status === "rate_limited") flags.push('<span class="badge badge-danger">429</span>');
        if (row.status === "error") flags.push('<span class="badge badge-danger">ERR</span>');

        return (
          '<tr class="clickable" data-log-id="' + escapeHtml(row.id) + '">' +
          '<td><span class="status-dot ' + statusDotClass(row.status) + '"></span></td>' +
          '<td class="mono">' + escapeHtml(row.request_id) + '<span class="sub-mono">' + escapeHtml(row.client_id) + "</span></td>" +
          '<td><div class="prompt-cell">' + escapeHtml(row.prompt_preview || "-") + "</div></td>" +
          "<td>" + routeBadge(row.route) + '<span class="sub-mono">' + escapeHtml(row.route_layer || "-") + "</span></td>" +
          '<td><span class="badge badge-neutral mono">' + escapeHtml(row.provider || "-") + '</span><span class="sub-mono">' + escapeHtml(row.model || "-") + "</span></td>" +
          '<td><div class="flags-cell">' + (flags.length ? flags.join("") : '<span class="muted">-</span>') + "</div></td>" +
          '<td class="num mono">' + formatMs(row.latency_ms) + "</td>" +
          '<td class="num mono">' + Number(row.total_tokens || 0).toLocaleString() + "</td>" +
          '<td class="num mono">' + formatUsd(row.estimated_cost_usd) + "</td>" +
          '<td class="num mono">' + formatUsd(row.estimated_saved_usd) + "</td>" +
          '<td class="mono muted">' + escapeHtml(formatTime(row.created_at)) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function exportCsv() {
    if (!state.filteredLogs.length) {
      showToast("No rows to export");
      return;
    }
    const cols = [
      "request_id",
      "client_id",
      "status",
      "status_code",
      "route",
      "route_layer",
      "route_confidence",
      "provider",
      "model",
      "cache_hit",
      "fallback_used",
      "fallback_reason",
      "prompt_tokens",
      "completion_tokens",
      "total_tokens",
      "latency_ms",
      "estimated_cost_usd",
      "estimated_saved_usd",
      "prompt_preview",
      "created_at",
    ];
    const lines = [cols.join(",")];
    state.filteredLogs.forEach((row) => {
      lines.push(cols.map((c) => csvSafe(row[c])).join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "smart-llm-gateway-traces.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("CSV exported");
  }

  /* Trace Inspector Drawer */
  function openDrawer(logId) {
    const row = state.logs.find((r) => String(r.id) === String(logId));
    if (!row) return;
    state.activeLog = row;

    $("drawerStatusDot").className = "status-dot " + statusDotClass(row.status);
    $("drawerHttpBadge").textContent = String(row.status_code || 200);
    $("drawerHttpBadge").className =
      "badge mono " + (row.status === "success" ? "badge-success" : row.status === "rate_limited" ? "badge-warn" : "badge-danger");
    $("drawerReqId").textContent = row.request_id || "-";

    const confPct = Math.round(Number(row.route_confidence || 0) * 100);
    const flags = [];
    if (row.cache_hit) flags.push('<span class="badge badge-info">Redis Cache Hit</span>');
    if (row.fallback_used) flags.push('<span class="badge badge-warn">Fallback: ' + escapeHtml(row.fallback_reason || "yes") + "</span>");

    $("drawer-tab-overview").innerHTML =
      '<div class="meta-strip">' +
        '<div class="meta-kv"><div class="meta-k">Total Latency</div><div class="meta-v mono">' + formatMs(row.latency_ms) + "</div></div>" +
        '<div class="meta-kv"><div class="meta-k">Tokens (P / C)</div><div class="meta-v mono">' + Number(row.prompt_tokens || 0) + " / " + Number(row.completion_tokens || 0) + "</div></div>" +
        '<div class="meta-kv"><div class="meta-k">Saved vs Base</div><div class="meta-v mono">' + formatUsd(row.estimated_saved_usd) + "</div></div>" +
      "</div>" +
      (flags.length ? '<div class="flags-cell" style="margin-bottom:12px;">' + flags.join("") + "</div>" : "") +
      '<div class="sub-label">Gateway Execution Stages</div>' +
      '<div class="pipeline-list">' +
        '<div class="pipeline-step"><span class="mono muted">1. Auth &amp; Limit</span><span class="mono">' + escapeHtml(row.client_id) + '</span><span class="badge ' + (row.status === "rate_limited" ? "badge-danger" : "badge-success") + '">' + (row.status === "rate_limited" ? "429" : "PASS") + "</span></div>" +
        '<div class="pipeline-step"><span class="mono muted">2. Tiered Router</span><span>' + routeBadge(row.route) + ' <span class="muted mono">' + escapeHtml(row.route_layer || "-") + '</span></span><span class="mono">' + confPct + "%</span></div>" +
        '<div class="pipeline-step"><span class="mono muted">3. Prompt Cache</span><span class="mono">' + (row.cache_hit ? "Served from Redis" : "Missed cache") + '</span><span class="badge ' + (row.cache_hit ? "badge-info" : "badge-neutral") + '">' + (row.cache_hit ? "HIT" : "MISS") + "</span></div>" +
        '<div class="pipeline-step"><span class="mono muted">4. Provider Call</span><span class="mono">' + escapeHtml(row.provider || "none") + " / " + escapeHtml(row.model || "-") + '</span><span class="badge ' + (row.status === "success" ? "badge-success" : "badge-danger") + '">' + escapeHtml(row.status) + "</span></div>" +
      "</div>" +
      '<div class="sub-label">Prompt Preview</div>' +
      '<pre class="output-pre">' + escapeHtml(row.prompt_preview || "(empty)") + "</pre>" +
      (row.error_message ? '<div class="sub-label">Error Detail</div><div class="error-box mono">' + escapeHtml(row.error_message) + "</div>" : "");

    const metaPairs = [
      ["request_id", row.request_id],
      ["created_at", formatFullTime(row.created_at)],
      ["client_id", row.client_id],
      ["status", row.status + " (" + row.status_code + ")"],
      ["route", row.route],
      ["route_layer", row.route_layer],
      ["route_confidence", row.route_confidence],
      ["provider", row.provider],
      ["model", row.model],
      ["cache_hit", String(row.cache_hit)],
      ["fallback_used", String(row.fallback_used)],
      ["fallback_reason", row.fallback_reason || "-"],
      ["prompt_tokens", row.prompt_tokens],
      ["completion_tokens", row.completion_tokens],
      ["total_tokens", row.total_tokens],
      ["latency_ms", row.latency_ms],
      ["estimated_cost_usd", formatUsd(row.estimated_cost_usd)],
      ["estimated_saved_usd", formatUsd(row.estimated_saved_usd)],
    ];
    $("drawer-tab-metadata").innerHTML =
      '<table class="kv-table"><tbody>' +
      metaPairs
        .map(([k, v]) => "<tr><td>" + escapeHtml(k) + '</td><td class="mono">' + escapeHtml(v) + "</td></tr>")
        .join("") +
      "</tbody></table>";

    $("drawerRawJson").textContent = JSON.stringify(row, null, 2);

    $("drawerBackdrop").classList.remove("hidden");
    $("traceDrawer").classList.add("open");
    $("traceDrawer").setAttribute("aria-hidden", "false");
  }

  function closeDrawer() {
    $("drawerBackdrop").classList.add("hidden");
    $("traceDrawer").classList.remove("open");
    $("traceDrawer").setAttribute("aria-hidden", "true");
  }

  /* System View */
  function renderSystemCards() {
    const h = state.health;
    const isReady = h && h.status === "ready";
    const cards = [
      { label: "Gateway Status", value: h ? h.status.toUpperCase() : "OFFLINE", sub: h ? "env: " + h.env : "Check Docker / port 8001" },
      { label: "Redis Cache & Limiter", value: h && h.redis_connected ? "CONNECTED" : "DOWN", sub: "Fail-open policy enabled" },
      { label: "PostgreSQL Audit DB", value: h && h.postgres_connected ? "CONNECTED" : "DOWN", sub: "Async SQLAlchemy pool" },
      { label: "Configured Upstreams", value: h && h.providers_configured ? Object.values(h.providers_configured).filter(Boolean).length + " / " + Object.keys(h.providers_configured).length : "0 / 0", sub: "Groq & Gemini adapters" },
    ];
    $("sysCards").innerHTML = cards
      .map(
        (c) =>
          '<div class="kpi-card"><div class="kpi-label">' + escapeHtml(c.label) + '</div><div class="kpi-value mono" style="font-size:16px;">' + escapeHtml(c.value) + '</div><div class="kpi-sub">' + escapeHtml(c.sub) + "</div></div>"
      )
      .join("");

    const breakers = (h && h.circuit_breakers) || (state.stats && state.stats.circuit_breakers) || {};
    const bKeys = Object.keys(breakers);
    if (!bKeys.length) {
      $("breakerCards").innerHTML = '<div class="empty-inline">No circuit breaker telemetry yet.</div>';
    } else {
      $("breakerCards").innerHTML = bKeys
        .map((name) => {
          const b = breakers[name];
          const badgeCls = b.state === "closed" ? "badge-success" : b.state === "half_open" ? "badge-warn" : "badge-danger";
          return (
            '<div class="sys-item">' +
            '<div><strong class="mono">' + escapeHtml(name) + '</strong><span class="sub-mono">failures: ' + Number(b.failure_count || 0) + "</span></div>" +
            '<span class="badge ' + badgeCls + ' mono">' + escapeHtml(String(b.state || "unknown").toUpperCase()) + "</span>" +
            "</div>"
          );
        })
        .join("");
    }

    if (!state.models.length) {
      $("providerList").innerHTML = '<div class="empty-inline">' + (state.apiKey ? "No models returned." : "Configure API key to inspect /v1/models.") + "</div>";
    } else {
      $("providerList").innerHTML = state.models
        .map(
          (m) =>
            '<div class="sys-item">' +
            '<div><strong class="mono">' + escapeHtml(m.id) + '</strong><span class="sub-mono">' + escapeHtml(m.upstream_model || "Smart routing alias") + "</span></div>" +
            '<span class="badge badge-neutral mono">' + escapeHtml(m.owned_by || "gateway") + "</span>" +
            "</div>"
        )
        .join("");
    }
    if (isReady) {
      $("healthText").textContent = "Ready";
    }
  }

  /* Playground */
  async function runPlayground() {
    if (!state.apiKey) {
      openSettings();
      showToast("Set your gateway API key first");
      return;
    }
    const prompt = ($("pgPrompt").value || "").trim();
    if (!prompt) {
      showToast("Enter a user prompt");
      return;
    }

    const messages = [];
    const sysText = ($("pgSystem").value || "").trim();
    if (sysText) messages.push({ role: "system", content: sysText });
    messages.push({ role: "user", content: prompt });

    const payload = {
      model: $("pgModel").value,
      messages,
      temperature: Number($("pgTemp").value),
    };
    const maxTokVal = ($("pgMaxTokens").value || "").trim();
    if (maxTokVal) payload.max_tokens = Number(maxTokVal);

    const btn = $("pgSendBtn");
    btn.disabled = true;
    btn.textContent = "Running...";
    $("pgStatusBadge").className = "badge badge-warn";
    $("pgStatusBadge").textContent = "Running";

    try {
      const res = await apiFetch("/v1/chat/completions", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify(payload),
      });

      const rem = res.headers.get("X-RateLimit-Remaining");
      const lim = res.headers.get("X-RateLimit-Limit");
      if (rem !== null && lim !== null) {
        $("pgRateLimit").textContent = "Quota " + rem + "/" + lim;
        $("pgRateLimit").classList.remove("hidden");
      }

      const data = await res.json();
      state.lastPlaygroundJson = data;
      $("pgEmpty").classList.add("hidden");
      $("pgResult").classList.remove("hidden");
      $("pgRawJson").textContent = JSON.stringify(data, null, 2);

      if (!res.ok) {
        $("pgStatusBadge").className = "badge badge-danger";
        $("pgStatusBadge").textContent = "HTTP " + res.status;
        $("pgMetaGrid").innerHTML = "";
        $("pgContent").textContent = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data, null, 2);
        return;
      }

      const meta = data.gateway_meta || {};
      const usage = data.usage || {};
      const content = data.choices && data.choices[0] && data.choices[0].message ? data.choices[0].message.content : "";

      $("pgStatusBadge").className = "badge badge-success";
      $("pgStatusBadge").textContent = meta.cache_hit ? "200 CACHE HIT" : "200 OK";
      $("pgContent").textContent = content;

      const metaItems = [
        ["Route", meta.route + " (" + meta.route_layer + ")"],
        ["Provider", meta.provider + " / " + (data.model || "-")],
        ["Cache", meta.cache_hit ? "HIT (Redis)" : "MISS (Live)"],
        ["Fallback", meta.fallback_used ? "YES" : "NO"],
        ["Latency", formatMs(meta.latency_ms)],
        ["Tokens", Number(usage.prompt_tokens || 0) + " in / " + Number(usage.completion_tokens || 0) + " out"],
        ["Est. Cost", formatUsd(meta.estimated_cost_usd)],
        ["Est. Saved", formatUsd(meta.estimated_saved_usd)],
        ["Request ID", meta.request_id || "-"],
      ];
      $("pgMetaGrid").innerHTML = metaItems
        .map(([k, v]) => '<div class="meta-kv"><div class="meta-k">' + escapeHtml(k) + '</div><div class="meta-v mono">' + escapeHtml(v) + "</div></div>")
        .join("");

      loadProtectedData();
    } catch (err) {
      $("pgStatusBadge").className = "badge badge-danger";
      $("pgStatusBadge").textContent = "Network Error";
      showToast("Request failed: " + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Request";
    }
  }

  /* Settings Modal */
  function openSettings() {
    $("cfgApiBase").value = state.apiBase;
    $("cfgApiKey").value = state.apiKey;
    $("settingsStatus").textContent = "";
    $("settingsModal").classList.remove("hidden");
  }

  function closeSettings() {
    $("settingsModal").classList.add("hidden");
  }

  async function testConnection() {
    const base = ($("cfgApiBase").value || DEFAULT_API_BASE).trim().replace(/\/+$/, "");
    const key = ($("cfgApiKey").value || "").trim();
    $("settingsStatus").textContent = "Testing...";
    try {
      const hRes = await fetch(base + "/health/ready");
      if (!key) {
        $("settingsStatus").textContent = "Health HTTP " + hRes.status + " (enter API key to verify auth)";
        return;
      }
      const mRes = await fetch(base + "/v1/models", {
        headers: { Authorization: "Bearer " + key },
      });
      if (mRes.ok) {
        $("settingsStatus").textContent = "Connected! Health " + hRes.status + ", Auth OK.";
      } else {
        $("settingsStatus").textContent = "Health " + hRes.status + ", Auth failed (HTTP " + mRes.status + ").";
      }
    } catch (_err) {
      $("settingsStatus").textContent = "Could not reach " + base;
    }
  }

  function saveSettings() {
    const base = ($("cfgApiBase").value || DEFAULT_API_BASE).trim().replace(/\/+$/, "");
    const key = ($("cfgApiKey").value || "").trim();
    const remember = $("cfgRemember").checked;

    state.apiBase = base;
    state.apiKey = key;
    localStorage.setItem("gw_api_base", base);
    localStorage.removeItem("gw_api_key");
    sessionStorage.removeItem("gw_api_key");

    if (key) {
      if (remember) localStorage.setItem("gw_api_key", key);
      else sessionStorage.setItem("gw_api_key", key);
    }

    updateAuthUi();
    closeSettings();
    refreshAll();
    showToast("Connection settings saved");
  }

  function clearKey() {
    state.apiKey = "";
    localStorage.removeItem("gw_api_key");
    sessionStorage.removeItem("gw_api_key");
    $("cfgApiKey").value = "";
    updateAuthUi();
    refreshAll();
    showToast("API key cleared");
  }

  function setAutoRefresh(ms) {
    if (state.refreshTimer) {
      clearInterval(state.refreshTimer);
      state.refreshTimer = null;
    }
    if (ms > 0) {
      state.refreshTimer = setInterval(refreshAll, ms);
    }
  }

  /* Bind Events */
  function bindEvents() {
    document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    $("goToTracesBtn").addEventListener("click", () => switchView("traces"));
    $("themeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
    });

    $("refreshBtn").addEventListener("click", refreshAll);
    $("autoRefreshSelect").addEventListener("change", (e) => setAutoRefresh(Number(e.target.value)));

    $("openSettingsBtn").addEventListener("click", openSettings);
    $("sidebarKeyBtn").addEventListener("click", openSettings);
    $("authBannerBtn").addEventListener("click", openSettings);
    $("closeSettingsBtn").addEventListener("click", closeSettings);
    $("settingsBackdrop").addEventListener("click", closeSettings);
    $("saveSettingsBtn").addEventListener("click", saveSettings);
    $("testConnBtn").addEventListener("click", testConnection);
    $("clearKeyBtn").addEventListener("click", clearKey);

    ["traceSearch", "filterRoute", "filterProvider", "filterStatus", "filterCache"].forEach((id) => {
      $(id).addEventListener("input", renderTraces);
      $(id).addEventListener("change", renderTraces);
    });
    $("filterLimit").addEventListener("change", loadProtectedData);
    $("clearFiltersBtn").addEventListener("click", () => {
      $("traceSearch").value = "";
      $("filterRoute").value = "";
      $("filterProvider").value = "";
      $("filterStatus").value = "";
      $("filterCache").value = "";
      renderTraces();
    });
    $("exportCsvBtn").addEventListener("click", exportCsv);

    // Delegate row clicks for drawer
    ["overviewRecentBody", "tracesTableBody"].forEach((tbodyId) => {
      $(tbodyId).addEventListener("click", (e) => {
        const tr = e.target.closest("tr[data-log-id]");
        if (tr) openDrawer(tr.dataset.logId);
      });
    });

    $("drawerBackdrop").addEventListener("click", closeDrawer);
    $("drawerCloseBtn").addEventListener("click", closeDrawer);
    $("drawerCopyIdBtn").addEventListener("click", () => {
      if (state.activeLog) copyText(state.activeLog.request_id, "Request ID copied");
    });
    $("drawerCopyJsonBtn").addEventListener("click", () => {
      if (state.activeLog) copyText(JSON.stringify(state.activeLog, null, 2), "Trace JSON copied");
    });
    document.querySelectorAll(".drawer-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const name = tab.dataset.tab;
        document.querySelectorAll(".drawer-tab").forEach((t) => t.classList.toggle("active", t === tab));
        document.querySelectorAll(".drawer-panel").forEach((p) => p.classList.toggle("active", p.id === "drawer-tab-" + name));
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDrawer();
        closeSettings();
      }
    });

    // Playground
    $("pgTemp").addEventListener("input", (e) => {
      $("pgTempVal").textContent = Number(e.target.value).toFixed(1);
    });
    document.querySelectorAll(".sample-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("pgPrompt").value = SAMPLE_PROMPTS[chip.dataset.sample] || "";
        $("pgPrompt").focus();
      });
    });
    $("pgSendBtn").addEventListener("click", runPlayground);
    $("pgPrompt").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        runPlayground();
      }
    });
    $("pgCopyJsonBtn").addEventListener("click", () => {
      if (state.lastPlaygroundJson) copyText(JSON.stringify(state.lastPlaygroundJson, null, 2), "Response JSON copied");
    });

    // System metrics
    $("metricsFilter").addEventListener("input", renderMetrics);
    $("metricsRefreshBtn").addEventListener("click", loadMetrics);
    $("metricsCopyBtn").addEventListener("click", () => copyText(state.rawMetrics, "Prometheus metrics copied"));
  }

  initTheme();
  updateAuthUi();
  bindEvents();
  refreshAll();
})();
